#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "analysis/workflows.hpp"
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
  // Function returning SceResult (testing SCE_KERNEL_ERROR_WAIT_TIMEOUT = 0x800201A8 and SCE_ERROR(AUDIO, 0x0001) =
  // 0x80260001) if ($a0 != 0) return 0x800201A8; else return 0x80260001;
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
            "expected SCE_KERNEL_ERROR_WAIT_TIMEOUT in HLIL:\n"
                << hlil);
  CHECK_MSG(hlil.find("SCE_ERROR(AUDIO, 0x0001)") != std::string::npos, "expected SCE_ERROR(AUDIO, 0x0001) in HLIL:\n"
                                                                            << hlil);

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
  CHECK_MSG(ge_hlil.find("GE_CMD(PRIM, 0x30004)") != std::string::npos, "expected GE_CMD(PRIM, 0x30004) in HLIL:\n"
                                                                            << ge_hlil);

  // Bit-30 set (0xC0020001) is NOT a valid SCE error code (only 0x8xxxxxxx is).
  const std::vector<uint32_t> bad_err_words = {
      (0x0Fu << 26) | (REG_V0 << 16) | 0xC002u,
      (REG_RA << 21) | 0x08u,
      (0x0Du << 26) | (REG_V0 << 21) | (REG_V0 << 16) | 0x0001u,
  };
  auto bv_bad = make_code_view(plat, 0x08806000, bad_err_words);
  auto fn_bad = bv_bad->GetAnalysisFunction(plat, 0x08806000);
  REQUIRE(fn_bad != nullptr);
  fn_bad->SetUserType(Type::FunctionType(sce_res, cc, {}));
  bv_bad->UpdateAnalysisAndWait();
  const std::string bad_hlil = dump_hlil(fn_bad);
  CHECK_MSG(bad_hlil.find("SCE_ERROR") == std::string::npos, "0xC0020001 must not render as SCE_ERROR:\n" << bad_hlil);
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
  CHECK_MSG(hlil.find("VIF_UNPACK(V4_32, 4, 0x10, FLG)") != std::string::npos, "expected VIF_UNPACK in HLIL:\n"
                                                                                   << hlil);
  CHECK_MSG(hlil.find("VIF_CMD(MSCAL, 0x20, IRQ)") != std::string::npos, "expected VIF_CMD(MSCAL) in HLIL:\n" << hlil);

  // Verify MPG with num=0, imm=0 (0x4A000000) renders num=256, 0x0 (not bare VIF_CMD(MPG)).
  const std::vector<uint32_t> mpg_words = {
      (0x0Fu << 26) | (REG_V0 << 16) | 0x4A00u,
      (REG_RA << 21) | 0x08u,
      0u,
  };
  auto bv_mpg = make_code_view(plat, 0x00100100, mpg_words);
  auto fn_mpg = bv_mpg->GetAnalysisFunction(plat, 0x00100100);
  REQUIRE(fn_mpg != nullptr);
  fn_mpg->SetUserType(Type::FunctionType(vif_ty, cc, {}));
  bv_mpg->UpdateAnalysisAndWait();
  const std::string mpg_hlil = dump_hlil(fn_mpg);
  CHECK_MSG(mpg_hlil.find("VIF_CMD(MPG, num=256, 0x0)") != std::string::npos,
            "expected VIF_CMD(MPG, num=256, 0x0) in HLIL:\n"
                << mpg_hlil);

  // Non-zero upper 32 bits in a 64-bit constant compared against a Ps2VifCode must not render as VIF_CMD(NOP).
  const std::vector<uint32_t> wide_words = {
      (0x0Fu << 26) | (REG_T0 << 16) | 0x1234u,                   // lui $t0, 0x1234
      (0x0Du << 26) | (REG_T0 << 21) | (REG_T0 << 16) | 0x5678u,  // ori $t0, $t0, 0x5678
      (REG_T0 << 16) | (REG_T0 << 11) | 0x3Cu,                    // dsll32 $t0, $t0, 0
      (0x04u << 26) | (REG_A0 << 21) | (REG_T0 << 16) | 2u,       // beq $a0, $t0, +2
      0u,
      (REG_RA << 21) | 0x08u,
      (0x09u << 26) | (REG_ZERO << 21) | (REG_V0 << 16) | 1u,
      (REG_RA << 21) | 0x08u,
      (0x09u << 26) | (REG_ZERO << 21) | (REG_V0 << 16) | 2u,
  };
  auto bv_wide = make_code_view(plat, 0x00100200, wide_words);
  auto fn_wide = bv_wide->GetAnalysisFunction(plat, 0x00100200);
  REQUIRE(fn_wide != nullptr);
  std::vector<FunctionParameter> vif_params = {{"code", vif_ty}};
  fn_wide->SetUserType(Type::FunctionType(Type::IntegerType(4, true), cc, vif_params));
  bv_wide->UpdateAnalysisAndWait();
  const std::string wide_hlil = dump_hlil(fn_wide);
  CHECK_MSG(wide_hlil.find("VIF_CMD") == std::string::npos,
            "64-bit value with non-zero upper 32 bits must not render as VIF_CMD:\n"
                << wide_hlil);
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
  data[0x22] = 2;
  data[0x23] = 1;
  std::memcpy(data.data() + 0x24, "my_game", 8);
  wr32(0x40, 0x08810000u);

  // [0x60..0x99] IopModHeader: entry=0x100, gp=0x8000, text=0x400, ver=1.3, "mydrv"
  wr32(0x64, 0x100u);
  wr32(0x68, 0x8000u);
  wr32(0x6C, 0x400u);
  data[0x78] = 3;
  data[0x79] = 1;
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
      0x24030042u,
      0x0000000Cu,
      0x03E00008u,
      0x00000000u,
      // +0x10: iSignalSema (-0x43 = 0xFFBD)
      0x2403FFBDu,
      0x0000000Cu,
      0x03E00008u,
      0x00000000u,
      // +0x20: ExitThread (0x23, noreturn!)
      0x24030023u,
      0x0000000Cu,
      0x03E00008u,
      0x00000000u,
      // +0x30: __syscall thunk
      0x0000000Cu,
      0x03E00008u,
      0x00000000u,
      0x00000000u,
      // +0x40: USE_KMODE CreateSema (0x40)
      (0x02u << 26) | (0x00100030u >> 2),
      0x24030040u,
      0x00000000u,
      0x00000000u,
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
      0x8000033Cu, 0x40000028u | (0x8u << 21) | (3u << 16) | (2u << 11) | (1u << 6), 0x8000033Cu,
      0x000002FFu,  // 0x0018: nop | nop (delay)
  };
  auto plat = Platform::GetByName("ps2-vu1");
  auto bv = make_code_view(plat, 0x0000, words);
  ps2psp::analysis::run_vu_entry_discovery(bv);
  bv->UpdateAnalysisAndWait();

  CHECK(bv->GetAnalysisFunction(plat, 0x0000) != nullptr);
  CHECK(bv->GetAnalysisFunction(plat, 0x0010) != nullptr);
}

TEST_CASE("renderers and workflows: SceResult SSA propagation, ordered zero guard, EE syscall 0 & VU LOI entry") {
  // 1) Caller of SceResult-returning stub compares local var `< 0` AND `== 0x80260001` (AUDIO):
  //    - `< 0` MUST NOT render as `SCE_ERROR_OK`!
  //    - `== 0x80260001` MUST render `SCE_ERROR(AUDIO, 0x0001)` via 1-hop SSA def -> callee return type!
  //    0x08804000: stub `sceAudioWait` (typed `SceResult sceAudioWait(void)`): jr $ra; syscall 0x2001
  //    0x08804008: caller (auto-typed int32_t!):
  //      0x08: addiu $sp, $sp, -16
  //      0x0C: sw    $ra, 0($sp)
  //      0x10: jal   0x08804000
  //      0x14: nop
  //      0x18: bgez  $v0, +5 (-> 0x30)   // `if (v0 < 0)`
  //      0x1C: nop
  //      0x20: lui   $a0, 0x8026
  //      0x24: ori   $a0, $a0, 0x0001
  //      0x28: beq   $v0, $a0, +2 (-> 0x34)
  //      0x2C: nop
  //      0x30: addiu $v0, $zero, 1
  //      0x34: lw    $ra, 0($sp)
  //      0x38: jr    $ra
  //      0x3C: addiu $sp, $sp, 16
  const std::vector<uint32_t> psp_words = {
      (REG_RA << 21) | 0x08u,                                     // 0x00: jr $ra
      (0x2001u << 6) | 0x0Cu,                                     // 0x04: syscall 0x2001
      (0x09u << 26) | (REG_SP << 21) | (REG_SP << 16) | 0xFFF0u,  // 0x08: addiu $sp, $sp, -16
      (0x2Bu << 26) | (REG_SP << 21) | (REG_RA << 16) | 0u,       // 0x0C: sw $ra, 0($sp)
      (0x03u << 26) | (0x08804000u >> 2),                         // 0x10: jal 0x08804000
      0u,                                                         // 0x14: nop
      (0x01u << 26) | (REG_V0 << 21) | (0x01u << 16) | 5u,        // 0x18: bgez $v0, +5 -> 0x30
      0u,                                                         // 0x1C: nop
      (0x0Fu << 26) | (REG_A0 << 16) | 0x8026u,                   // 0x20: lui $a0, 0x8026
      (0x0Du << 26) | (REG_A0 << 21) | (REG_A0 << 16) | 0x0001u,  // 0x24: ori $a0, $a0, 1
      (0x04u << 26) | (REG_V0 << 21) | (REG_A0 << 16) | 2u,       // 0x28: beq $v0, $a0, +2 -> 0x34
      0u,                                                         // 0x2C: nop
      (0x09u << 26) | (REG_ZERO << 21) | (REG_V0 << 16) | 1u,     // 0x30: addiu $v0, $zero, 1
      (0x23u << 26) | (REG_SP << 21) | (REG_RA << 16) | 0u,       // 0x34: lw $ra, 0($sp)
      (REG_RA << 21) | 0x08u,                                     // 0x38: jr $ra
      (0x09u << 26) | (REG_SP << 21) | (REG_SP << 16) | 16u,      // 0x3C: addiu $sp, $sp, 16
  };
  auto psp_plat = Platform::GetByName("psp-allegrex");
  auto bv = make_code_view(psp_plat, 0x08804000, psp_words);
  auto psp_libs = psp_plat->GetTypeLibrariesByName("psp-sdk");
  REQUIRE(!psp_libs.empty());
  Ref<Type> sce_res =
      Type::NamedType(QualifiedName("SceResult"), psp_libs[0]->GetNamedType(QualifiedName("SceResult")));
  auto stub = bv->GetAnalysisFunction(psp_plat, 0x08804000);
  REQUIRE(stub != nullptr);
  TypeBuilder tb = TypeBuilder::FunctionType(sce_res, psp_plat->GetDefaultCallingConvention(), {});
  tb.SetPure(Confidence<bool>(false, BN_FULL_CONFIDENCE));
  stub->SetUserType(tb.Finalize());
  auto caller = bv->AddFunctionForAnalysis(psp_plat, 0x08804008);
  REQUIRE(caller != nullptr);
  bv->UpdateAnalysisAndWait();

  const std::string hlil = dump_hlil(caller);
  CHECK_MSG(hlil.find("SCE_ERROR(AUDIO, 0x0001)") != std::string::npos,
            "expected SSA-propagated SCE_ERROR(AUDIO, 0x0001) in caller HLIL:\n"
                << hlil);
  CHECK_MSG(hlil.find("SCE_ERROR_OK") == std::string::npos,
            "ordered `< 0` / `>= 0` comparison must NOT render SCE_ERROR_OK:\n"
                << hlil);

  // 1b) Multi-statement caller where SSA def_idx > instructionCount (tests GetExpr() vs old GetInstruction() bug!):
  //     Adds a dummy loop/stores before calling sceAudioWait so HLIL exprIndex >> instructionCount!
  const std::vector<uint32_t> psp_multi = {
      (REG_RA << 21) | 0x08u,                                     // 0x00: stub jr $ra
      (0x2001u << 6) | 0x0Cu,                                     // 0x04: syscall 0x2001
      (0x09u << 26) | (REG_SP << 21) | (REG_SP << 16) | 0xFFE0u,  // 0x08: addiu $sp, $sp, -32
      (0x2Bu << 26) | (REG_SP << 21) | (REG_RA << 16) | 28u,      // 0x0C: sw $ra, 28($sp)
      (0x2Bu << 26) | (REG_SP << 21) | (REG_S0 << 16) | 24u,      // 0x10: sw $s0, 24($sp)
      (0x2Bu << 26) | (REG_A0 << 21) | (REG_A1 << 16) | 0u,       // 0x14: sw $a1, 0($a0) (adds extra HLIL exprs!)
      (0x2Bu << 26) | (REG_A0 << 21) | (REG_A2 << 16) | 4u,       // 0x18: sw $a2, 4($a0)
      (0x03u << 26) | (0x08804000u >> 2),                         // 0x1C: jal stub
      0u,                                                         // 0x20: nop
      (0x00u << 26) | (REG_V0 << 21) | (REG_ZERO << 16) | (REG_S0 << 11) | 0x21u,  // 0x24: addu $s0, $v0, $zero
      (0x2Bu << 26) | (REG_A0 << 21) | (REG_A1 << 16) | 8u,                        // 0x28: sw $a1, 8($a0)
      (0x0Fu << 26) | (REG_T0 << 16) | 0x8026u,                                    // 0x2C: lui $t0, 0x8026
      (0x0Du << 26) | (REG_T0 << 21) | (REG_T0 << 16) | 0x0002u,                   // 0x30: ori $t0, $t0, 2
      (0x04u << 26) | (REG_S0 << 21) | (REG_T0 << 16) | 2u,                        // 0x34: beq $s0, $t0, +2 -> 0x40
      0u,                                                                          // 0x38: nop
      (0x09u << 26) | (REG_ZERO << 21) | (REG_V0 << 16) | 1u,                      // 0x3C: addiu $v0, $zero, 1
      (0x23u << 26) | (REG_SP << 21) | (REG_S0 << 16) | 24u,                       // 0x40: lw $s0, 24($sp)
      (0x23u << 26) | (REG_SP << 21) | (REG_RA << 16) | 28u,                       // 0x44: lw $ra, 28($sp)
      (REG_RA << 21) | 0x08u,                                                      // 0x48: jr $ra
      (0x09u << 26) | (REG_SP << 21) | (REG_SP << 16) | 32u,                       // 0x4C: addiu $sp, $sp, 32
  };
  auto bv_m = make_code_view(psp_plat, 0x08804000, psp_multi);
  auto stub_m = bv_m->GetAnalysisFunction(psp_plat, 0x08804000);
  REQUIRE(stub_m != nullptr);
  stub_m->SetUserType(tb.Finalize());
  auto caller_m = bv_m->AddFunctionForAnalysis(psp_plat, 0x08804008);
  REQUIRE(caller_m != nullptr);
  bv_m->UpdateAnalysisAndWait();
  const std::string hlil_m = dump_hlil(caller_m);
  CHECK_MSG(hlil_m.find("SCE_ERROR(AUDIO, 0x0002)") != std::string::npos,
            "multi-statement SSA exprIndex definition must propagate SceResult:\n"
                << hlil_m);

  // 2) Truncated 28-byte IopModHeader must render cleanly without reading uninitialized stack bytes (ASan check).
  std::vector<uint8_t> short_mod(28, 0);
  short_mod[26] = 'o';
  short_mod[27] = 'k';
  Ref<BinaryView> raw_short = new BinaryData(new FileMetadata(), short_mod.data(), short_mod.size());
  auto iop_libs = Platform::GetByName("ps2-iop")->GetTypeLibrariesByName("ps2-iop-sdk");
  REQUIRE(!iop_libs.empty());
  const std::string sim =
      render_data_text(raw_short, 0, iop_libs[0]->GetNamedType(QualifiedName("IopModHeader")), "IopModHeader");
  CHECK_MSG(sim.find("\"ok\"") != std::string::npos, "short IopModHeader=" << sim);

  // 3) EE syscall 0x00 (RFU000_FullReset, noreturn, non-pure) + delay-slot `jr $ra; syscall` thunk recognition.
  const std::vector<uint32_t> ee_words = {
      0x24030000u,
      0x0000000Cu,
      0x03E00008u,
      0x00000000u,  // +0x00: RFU000_FullReset (sys 0)
      0x03E00008u,
      0x0000000Cu,
      0x00000000u,
      0x00000000u,  // +0x10: delay-slot syscall thunk (`jr $ra; syscall`)
      (0x02u << 26) | (0x00100010u >> 2),
      0x24030042u,
      0u,
      0u,  // +0x20: j thunk; addiu $v1, $zero, 0x42 (SignalSema)
  };
  auto ee_plat = Platform::GetByName("ps2-ee");
  auto ebv = make_code_view(ee_plat, 0x00100000, ee_words);
  ps2psp::analysis::run_ps2_ee_analysis(ebv);
  ebv->UpdateAnalysisAndWait();
  auto rfu0 = ebv->GetSymbolByRawName("RFU000_FullReset");
  REQUIRE(rfu0 != nullptr);
  CHECK(rfu0->GetAddress() == 0x00100000u);
  auto rfu0_fn = ebv->GetAnalysisFunction(ee_plat, 0x00100000u);
  REQUIRE(rfu0_fn != nullptr);
  CHECK(!rfu0_fn->CanReturn().GetValue());
  CHECK(!rfu0_fn->IsPure().GetValue());
  auto sig_ds = ebv->GetSymbolByRawName("SignalSema");
  REQUIRE(sig_ds != nullptr);
  CHECK(sig_ds->GetAddress() == 0x00100020u);

  // 4) VU entry discovery must NOT skip `nop | loi 0.0` (hi=0x800002FF, lo=0) as NOP padding!
  const std::vector<uint32_t> vu_words = {
      0x8000033Cu, 0x400002FFu,  // 0x0000: [E] nop | nop
      0x8000033Cu, 0x000002FFu,  // 0x0008: nop | nop (delay)
      0x00000000u, 0x800002FFu,  // 0x0010: [I] nop | loi 0.0f  <-- real entry point!
      0x8000033Cu, 0x400002FFu,  // 0x0018: [E] nop | nop
      0x8000033Cu, 0x000002FFu,  // 0x0020: nop | nop (delay)
  };
  auto vu_plat = Platform::GetByName("ps2-vu1");
  auto vbv = make_code_view(vu_plat, 0x0000, vu_words);
  ps2psp::analysis::run_vu_entry_discovery(vbv);
  vbv->UpdateAnalysisAndWait();
  CHECK_MSG(vbv->GetAnalysisFunction(vu_plat, 0x0010) != nullptr,
            "VU entry discovery must not skip [I] nop | loi 0.0 as NOP padding");
}

TEST_CASE("MIPS switch workflow recovers bounded jump table in writable .data into native HLIL switch") {
  // Simulate a PSP ELF where psp-prxgen merged .rodata into writable .data (SegmentWritable):
  //   0x08804000: sltiu $v0, $a0, 4         // 4 cases
  //   0x08804004: beq   $v0, $zero, +18     // -> default @ 0x08804050
  //   0x08804008: nop
  //   0x0880400C: sll   $v0, $a0, 2
  //   0x08804010: lui   $v1, 0x0881
  //   0x08804014: addu  $v0, $v0, $v1
  //   0x08804018: lw    $v0, 0($v0)         // loads from writable 0x08810000[idx]
  //   0x0880401C: jr    $v0
  //   0x08804020: nop
  //   0x08804024: case 0 -> return 10 (jr $ra; addiu $v0, $zero, 10)
  //   0x0880402C: case 1 -> return 20
  //   0x08804034: case 2 -> return 30
  //   0x0880403C: case 3 -> return 40
  //   0x08804044: nop; nop; nop
  //   0x08804050: default -> return -1
  const std::vector<uint32_t> code_words = {
      (0x0Bu << 26) | (REG_A0 << 21) | (REG_V0 << 16) | 4u,      // 0x00: sltiu $v0, $a0, 4
      (0x04u << 26) | (REG_V0 << 21) | (REG_ZERO << 16) | 18u,   // 0x04: beq $v0, $zero, +18 (0x50)
      0u,                                                        // 0x08: nop
      (REG_A0 << 16) | (REG_V0 << 11) | (2u << 6),               // 0x0C: sll $v0, $a0, 2
      (0x0Fu << 26) | (REG_V1 << 16) | 0x0881u,                  // 0x10: lui $v1, 0x0881
      (REG_V0 << 21) | (REG_V1 << 16) | (REG_V0 << 11) | 0x21u,  // 0x14: addu $v0, $v0, $v1
      (0x23u << 26) | (REG_V0 << 21) | (REG_V0 << 16) | 0u,      // 0x18: lw $v0, 0($v0)
      (REG_V0 << 21) | 0x08u,                                    // 0x1C: jr $v0
      0u,                                                        // 0x20: nop
      (REG_RA << 21) | 0x08u,
      (0x09u << 26) | (REG_ZERO << 21) | (REG_V0 << 16) | 10u,  // 0x24: case 0
      (REG_RA << 21) | 0x08u,
      (0x09u << 26) | (REG_ZERO << 21) | (REG_V0 << 16) | 20u,  // 0x2C: case 1
      (REG_RA << 21) | 0x08u,
      (0x09u << 26) | (REG_ZERO << 21) | (REG_V0 << 16) | 30u,  // 0x34: case 2
      (REG_RA << 21) | 0x08u,
      (0x09u << 26) | (REG_ZERO << 21) | (REG_V0 << 16) | 40u,  // 0x3C: case 3
      0u,
      0u,
      0u,  // 0x44..0x4C
      (REG_RA << 21) | 0x08u,
      (0x09u << 26) | (REG_ZERO << 21) | (REG_V0 << 16) | 0xFFFFu,  // 0x50: default
  };
  const std::vector<uint32_t> tbl_words = {0x08804024u, 0x0880402Cu, 0x08804034u, 0x0880403Cu};
  auto code_bytes = pack_words(code_words);
  auto tbl_bytes = pack_words(tbl_words);
  std::vector<uint8_t> backing = code_bytes;
  backing.insert(backing.end(), tbl_bytes.begin(), tbl_bytes.end());

  class WritableSwitchView : public BinaryView {
    Ref<Platform> m_plat;
    size_t m_code_sz;
    size_t m_tbl_sz;

   public:
    WritableSwitchView(BinaryView* parent, Ref<Platform> plat, size_t code_sz, size_t tbl_sz)
        : BinaryView("Ps2PspWritableSwitchTest", parent->GetFile(), parent),
          m_plat(std::move(plat)),
          m_code_sz(code_sz),
          m_tbl_sz(tbl_sz) {}
    bool Init() override {
      SetDefaultArchitecture(m_plat->GetArchitecture());
      SetDefaultPlatform(m_plat);
      AddAutoSegment(0x08804000, m_code_sz, 0, m_code_sz, SegmentReadable | SegmentExecutable);
      AddAutoSection(".text", 0x08804000, m_code_sz, ReadOnlyCodeSectionSemantics);
      // Intentionally writable .data jump table (mirrors psp-prxgen merged .rodata/.data).
      AddAutoSegment(0x08810000, m_tbl_sz, m_code_sz, m_tbl_sz, SegmentReadable | SegmentWritable);
      AddAutoSection(".data", 0x08810000, m_tbl_sz, ReadWriteDataSectionSemantics);
      m_plat->BinaryViewInit(this);
      return true;
    }
  };

  auto psp_plat = Platform::GetByName("psp-allegrex");
  REQUIRE(psp_plat != nullptr);
  Ref<BinaryView> raw = new BinaryData(new FileMetadata(), backing.data(), backing.size());
  Ref<BinaryView> bv = new WritableSwitchView(raw, psp_plat, code_bytes.size(), tbl_bytes.size());
  REQUIRE(bv->Init());
  Settings::Instance()->Set("analysis.linearSweep.autorun", false, bv);
  Settings::Instance()->Set("analysis.pointerSweep.autorun", false, bv);
  bv->AddFunctionForAnalysis(psp_plat, 0x08804000);
  bv->UpdateAnalysisAndWait();

  auto fn = bv->GetAnalysisFunction(psp_plat, 0x08804000);
  REQUIRE(fn != nullptr);
  size_t indirect_edges = 0;
  for (const auto& bb : fn->GetBasicBlocks()) {
    if (bb->GetEnd() == 0x08804024) {
      for (const auto& e : bb->GetOutgoingEdges()) {
        if (e.type == IndirectBranch) ++indirect_edges;
      }
    }
  }
  CHECK_MSG(indirect_edges == 4, "expected 4 recovered writable-section switch targets, got " << indirect_edges);
  const std::string hlil = dump_hlil(fn);
  CHECK_MSG(hlil.find("switch (") != std::string::npos, "expected native HLIL switch statement:\n" << hlil);
  CHECK_MSG(hlil.find("0x14") != std::string::npos || hlil.find("20") != std::string::npos,
            "expected switch case body constants in HLIL:\n"
                << hlil);
  // Verify reanalysis preserves the recovered switch identically.
  fn->Reanalyze(FullAutoFunctionUpdate);
  bv->UpdateAnalysisAndWait();
  const std::string hlil2 = dump_hlil(fn);
  CHECK_MSG(hlil2.find("switch (") != std::string::npos, "switch must survive FullAutoFunctionUpdate:\n" << hlil2);
}
