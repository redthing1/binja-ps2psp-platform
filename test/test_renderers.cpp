#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "analysis/ps2_ee_analysis.hpp"
#include "analysis/vu_analysis.hpp"
#include "binaryninjaapi.h"
#include "mips/mips_types.hpp"
#include "test_harness.hpp"
#include "test_helpers.hpp"

using namespace BinaryNinja;
using namespace ps2psp::mips;
using namespace ps2psp::test;

namespace {

std::string render_data_text(BinaryView* bv, uint64_t addr, Type* struct_ty, const char* type_name) {
  std::vector<InstructionTextToken> prefix;
  QualifiedName qn(type_name);
  if (!bv->GetTypeByName(qn)) {
    bv->DefineType(Type::GenerateAutoTypeId("ps2psp", qn), qn, struct_ty);
  }
  Ref<Type> ntr = Type::NamedType(bv, qn);
  std::vector<std::pair<Type*, size_t>> ctx = {{ntr.GetPtr(), 0}};
  auto lines = DataRendererContainer::RenderLinesForData(bv, addr, struct_ty, prefix, 120, ctx);
  std::string out;
  for (const auto& l : lines) {
    for (const auto& tk : l.tokens) out += tk.text;
    out += "\n";
  }
  return out;
}

}  // namespace

TEST_CASE("PSP HLIL ConstantRenderers: SceResult (exact + facility fallback) and PspGeCmd") {
  // Function returning SceResult (testing SCE_KERNEL_ERROR_WAIT_TIMEOUT = 0x800201A8 and SCE_ERROR(AUDIO, 0x0001) = 0x80260001)
  // if ($a0 != 0) return 0x800201A8; else return 0x80260001;
  //   0x00: bne  $a0, $zero, +0x0C (target 0x10)
  //   0x04: lui  $v0, 0x8026
  //   0x08: jr   $ra
  //   0x0C: ori  $v0, $v0, 0x0001
  //   0x10: lui  $v0, 0x8002
  //   0x14: jr   $ra
  //   0x18: ori  $v0, $v0, 0x01A8
  const std::vector<uint32_t> words = {
      (0x05u << 26) | (REG_A0 << 21) | (REG_ZERO << 16) | 3u,     // bne $a0, $zero, +3 -> 0x10
      (0x0Fu << 26) | (REG_V0 << 16) | 0x8026u,                   // lui $v0, 0x8026
      (REG_RA << 21) | 0x08u,                                     // jr $ra
      (0x0Du << 26) | (REG_V0 << 21) | (REG_V0 << 16) | 0x0001u,  // ori $v0, $v0, 0x0001
      (0x0Fu << 26) | (REG_V0 << 16) | 0x8002u,                   // lui $v0, 0x8002
      (REG_RA << 21) | 0x08u,                                     // jr $ra
      (0x0Du << 26) | (REG_V0 << 21) | (REG_V0 << 16) | 0x01A8u,  // ori $v0, $v0, 0x01A8
  };

  auto plat = Platform::GetByName("psp-allegrex");
  REQUIRE(plat != nullptr);
  auto bv = make_code_view(plat, 0x08804000, words);
  auto fn = bv->GetAnalysisFunction(plat, 0x08804000);
  REQUIRE(fn != nullptr);

  auto libs = plat->GetTypeLibrariesByName("psp-sdk");
  REQUIRE(!libs.empty());
  Ref<Type> sce_res = Type::NamedType(QualifiedName("SceResult"), libs[0]->GetNamedType(QualifiedName("SceResult")));
  auto cc = plat->GetDefaultCallingConvention();
  std::vector<FunctionParameter> params = {{"flag", Type::IntegerType(4, true)}};
  fn->SetUserType(Type::FunctionType(sce_res, cc, params));
  bv->UpdateAnalysisAndWait();

  const std::string hlil = dump_hlil(fn);
  CHECK_MSG(hlil.find("SCE_KERNEL_ERROR_WAIT_TIMEOUT") != std::string::npos,
            "expected SCE_KERNEL_ERROR_WAIT_TIMEOUT in HLIL:\n" << hlil);
  CHECK_MSG(hlil.find("SCE_ERROR(AUDIO, 0x0001)") != std::string::npos,
            "expected SCE_ERROR(AUDIO, 0x0001) in HLIL:\n" << hlil);

  // PspGeCmd: return GE_CMD(PRIM, 0x30004) vs GE_CMD(FINISH)
  const std::vector<uint32_t> ge_words = {
      (0x05u << 26) | (REG_A0 << 21) | (REG_ZERO << 16) | 3u,     // bne $a0, $zero, +3 -> 0x10
      (0x0Fu << 26) | (REG_V0 << 16) | 0x0F00u,                   // lui $v0, 0x0F00 (FINISH)
      (REG_RA << 21) | 0x08u,                                     // jr $ra
      0u,                                                         // nop
      (0x0Fu << 26) | (REG_V0 << 16) | 0x0403u,                   // lui $v0, 0x0403
      (REG_RA << 21) | 0x08u,                                     // jr $ra
      (0x0Du << 26) | (REG_V0 << 21) | (REG_V0 << 16) | 0x0004u,  // ori $v0, $v0, 0x0004 (PRIM, 0x30004)
  };
  auto bv_ge = make_code_view(plat, 0x08805000, ge_words);
  auto fn_ge = bv_ge->GetAnalysisFunction(plat, 0x08805000);
  REQUIRE(fn_ge != nullptr);
  Ref<Type> ge_ty = Type::NamedType(QualifiedName("PspGeCmd"), libs[0]->GetNamedType(QualifiedName("PspGeCmd")));
  fn_ge->SetUserType(Type::FunctionType(ge_ty, cc, params));
  bv_ge->UpdateAnalysisAndWait();

  const std::string ge_hlil = dump_hlil(fn_ge);
  CHECK_MSG(ge_hlil.find("GE_CMD(FINISH)") != std::string::npos, "expected GE_CMD(FINISH) in HLIL:\n" << ge_hlil);
  CHECK_MSG(ge_hlil.find("GE_CMD(PRIM, 0x30004)") != std::string::npos,
            "expected GE_CMD(PRIM, 0x30004) in HLIL:\n" << ge_hlil);
}

TEST_CASE("PS2 HLIL ConstantRenderer: Ps2VifCode decodes UNPACK and MSCAL+IRQ") {
  // if ($a0 != 0) return 0x6C048010 (UNPACK V4_32, num=4, addr=0x10, FLG)
  // else          return 0x94000020 (MSCAL, imm=0x20, IRQ)
  const std::vector<uint32_t> words = {
      (0x05u << 26) | (REG_A0 << 21) | (REG_ZERO << 16) | 3u,
      (0x0Fu << 26) | (REG_V0 << 16) | 0x9400u,
      (REG_RA << 21) | 0x08u,
      (0x0Du << 26) | (REG_V0 << 21) | (REG_V0 << 16) | 0x0020u,
      (0x0Fu << 26) | (REG_V0 << 16) | 0x6C04u,
      (REG_RA << 21) | 0x08u,
      (0x0Du << 26) | (REG_V0 << 21) | (REG_V0 << 16) | 0x8010u,
  };
  auto plat = Platform::GetByName("ps2-ee");
  REQUIRE(plat != nullptr);
  auto bv = make_code_view(plat, 0x00100000, words);
  auto fn = bv->GetAnalysisFunction(plat, 0x00100000);
  REQUIRE(fn != nullptr);

  auto libs = plat->GetTypeLibrariesByName("SYSCALLS");
  REQUIRE(!libs.empty());
  Ref<Type> vif_ty = Type::NamedType(QualifiedName("Ps2VifCode"), libs[0]->GetNamedType(QualifiedName("Ps2VifCode")));
  auto cc = plat->GetDefaultCallingConvention();
  std::vector<FunctionParameter> params = {{"flag", Type::IntegerType(4, true)}};
  fn->SetUserType(Type::FunctionType(vif_ty, cc, params));
  bv->UpdateAnalysisAndWait();

  const std::string hlil = dump_hlil(fn);
  CHECK_MSG(hlil.find("VIF_UNPACK(V4_32, 4, 0x10, FLG)") != std::string::npos,
            "expected VIF_UNPACK in HLIL:\n" << hlil);
  CHECK_MSG(hlil.find("VIF_CMD(MSCAL, 0x20, IRQ)") != std::string::npos, "expected VIF_CMD(MSCAL) in HLIL:\n" << hlil);
}

TEST_CASE("DataRenderers decode Ps2DmaTag, Ps2GifTag, SceModuleInfo, and IopModHeader") {
  // Pack all 4 structures sequentially in a simple data view.
  std::vector<uint8_t> data(256, 0);
  auto wr32 = [&](size_t off, uint32_t v) {
    for (int i = 0; i < 4; ++i) data[off + i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
  };

  // [0x00..0x0F] Ps2DmaTag: CNT (id=1), qwc=8, irq=1, addr=0x00120000
  wr32(0x00, 0x90000008u);  // qwc=8, id=1(CNT)<<28 | irq<<31 -> 0x90000008
  wr32(0x04, 0x00120000u);
  wr32(0x08, 0x00000000u);
  wr32(0x0C, 0x14000000u);

  // [0x10..0x1F] Ps2GifTag: PACKED (flg=0), nloop=4, eop=1, nreg=2, regs=[RGBAQ(1), XYZ2(5)]
  wr32(0x10, 0x00008004u);  // nloop=4, eop=1
  wr32(0x14, 0x20000000u);  // flg=0 (PACKED), nreg=2 (bits 60..63 -> bit 28..31 of word 1)
  wr32(0x18, 0x00000051u);  // reg0=1(RGBAQ), reg1=5(XYZ2)
  wr32(0x1C, 0x00000000u);

  // [0x20..0x53] SceModuleInfo: user, v1.2, "my_game", gp=0x08810000
  data[0x22] = 2; data[0x23] = 1;
  std::memcpy(data.data() + 0x24, "my_game", 8);
  wr32(0x40, 0x08810000u);

  // [0x60..0x99] IopModHeader: entry=0x100, gp=0x8000, text=0x400, ver=1.3, "mydrv"
  wr32(0x64, 0x100u);
  wr32(0x68, 0x8000u);
  wr32(0x6C, 0x400u);
  data[0x78] = 3; data[0x79] = 1;
  std::memcpy(data.data() + 0x7A, "mydrv", 6);

  Ref<BinaryView> raw = new BinaryData(new FileMetadata(), data.data(), data.size());

  auto ee_libs = Platform::GetByName("ps2-ee")->GetTypeLibrariesByName("SYSCALLS");
  auto iop_libs = Platform::GetByName("ps2-iop")->GetTypeLibrariesByName("ps2-iop-sdk");
  auto psp_libs = Platform::GetByName("psp-allegrex")->GetTypeLibrariesByName("psp-sdk");
  REQUIRE(!ee_libs.empty() && !iop_libs.empty() && !psp_libs.empty());

  const std::string dma_s =
      render_data_text(raw, 0x00, ee_libs[0]->GetNamedType(QualifiedName("Ps2DmaTag")), "Ps2DmaTag");
  CHECK_MSG(dma_s.find("DMATAG(CNT, qwc=8, addr=0x00120000, IRQ") != std::string::npos, "dma=" << dma_s);

  const std::string gif_s =
      render_data_text(raw, 0x10, ee_libs[0]->GetNamedType(QualifiedName("Ps2GifTag")), "Ps2GifTag");
  CHECK_MSG(gif_s.find("GIFTAG(PACKED, nloop=4, eop=1, nreg=2, regs=[RGBAQ,XYZ2])") != std::string::npos,
            "gif=" << gif_s);

  const std::string mi_s =
      render_data_text(raw, 0x20, psp_libs[0]->GetNamedType(QualifiedName("SceModuleInfo")), "SceModuleInfo");
  CHECK_MSG(mi_s.find("SceModuleInfo \"my_game\" v1.2 [user] gp=0x08810000") != std::string::npos, "mi=" << mi_s);

  const std::string im_s =
      render_data_text(raw, 0x60, iop_libs[0]->GetNamedType(QualifiedName("IopModHeader")), "IopModHeader");
  CHECK_MSG(im_s.find("IopModHeader \"mydrv\" v1.3 entry=0x100") != std::string::npos, "im=" << im_s);
}

TEST_CASE("PS2 EE analysis workflow recognizes positive, negative ISR, noreturn, and USE_KMODE syscall stubs") {
  // Base 0x00100000:
  //   +0x00: SignalSema stub   : addiu $v1, $zero, 0x42; syscall 0; jr $ra; nop
  //   +0x10: iSignalSema stub  : addiu $v1, $zero, -0x43; syscall 0; jr $ra; nop
  //   +0x20: ExitThread stub   : addiu $v1, $zero, 0x23; syscall 0; jr $ra; nop
  //   +0x30: __syscall thunk   : syscall 0; jr $ra; nop; nop
  //   +0x40: CreateSema USE_KM : j 0x00100030; addiu $v1, $zero, 0x40
  const std::vector<uint32_t> words = {
      // +0x00: SignalSema (0x42)
      0x24030042u, 0x0000000Cu, 0x03E00008u, 0x00000000u,
      // +0x10: iSignalSema (-0x43 = 0xFFBD)
      0x2403FFBDu, 0x0000000Cu, 0x03E00008u, 0x00000000u,
      // +0x20: ExitThread (0x23, noreturn!)
      0x24030023u, 0x0000000Cu, 0x03E00008u, 0x00000000u,
      // +0x30: __syscall thunk
      0x0000000Cu, 0x03E00008u, 0x00000000u, 0x00000000u,
      // +0x40: USE_KMODE CreateSema (0x40)
      (0x02u << 26) | (0x00100030u >> 2), 0x24030040u, 0x00000000u, 0x00000000u,
  };

  auto plat = Platform::GetByName("ps2-ee");
  auto bv = make_code_view(plat, 0x00100000, words);
  ps2psp::analysis::run_ps2_ee_analysis(bv);
  bv->UpdateAnalysisAndWait();

  auto sig = bv->GetSymbolByRawName("SignalSema");
  REQUIRE(sig != nullptr);
  CHECK(sig->GetAddress() == 0x00100000u);

  auto isig = bv->GetSymbolByRawName("iSignalSema");
  REQUIRE(isig != nullptr);
  CHECK(isig->GetAddress() == 0x00100010u);

  auto ex = bv->GetSymbolByRawName("ExitThread");
  REQUIRE(ex != nullptr);
  CHECK(ex->GetAddress() == 0x00100020u);
  auto ex_fn = bv->GetAnalysisFunction(plat, 0x00100020u);
  REQUIRE(ex_fn != nullptr);
  CHECK_MSG(!ex_fn->CanReturn().GetValue(), "ExitThread must be marked noreturn");

  auto csema = bv->GetSymbolByRawName("CreateSema");
  REQUIRE(csema != nullptr);
  CHECK(csema->GetAddress() == 0x00100040u);
}

TEST_CASE("PS2 VU entry discovery workflow finds secondary microprogram after [E]-bit halt + delay slot") {
  // Microprogram 1 @ 0x0000: [E] nop|nop ; nop|nop (delay slot)
  // Microprogram 2 @ 0x0010: [E] add.x vf01, vf02, vf03 | nop ; nop|nop (delay slot)
  const std::vector<uint32_t> words = {
      0x8000033Cu, 0x400002FFu,  // 0x0000: [E] nop | nop
      0x8000033Cu, 0x000002FFu,  // 0x0008: nop | nop (delay)
      // 0x0010: [E] add.x vf01, vf02, vf03 | nop
      0x8000033Cu, 0x40000028u | (0x8u << 21) | (3u << 16) | (2u << 11) | (1u << 6),
      0x8000033Cu, 0x000002FFu,  // 0x0018: nop | nop (delay)
  };
  auto plat = Platform::GetByName("ps2-vu1");
  auto bv = make_code_view(plat, 0x0000, words);
  ps2psp::analysis::run_vu_entry_discovery(bv);
  bv->UpdateAnalysisAndWait();

  CHECK(bv->GetAnalysisFunction(plat, 0x0000) != nullptr);
  CHECK(bv->GetAnalysisFunction(plat, 0x0010) != nullptr);
}
