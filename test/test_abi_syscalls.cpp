#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "binaryninjaapi.h"
#include "data/ps2_ee_syscalls.hpp"
#include "data/ps2_iop_ordinals.hpp"
#include "data/psp_nids.hpp"
#include "highlevelilinstruction.h"
#include "mips/mips_types.hpp"
#include "test_harness.hpp"
#include "test_helpers.hpp"

using namespace BinaryNinja;
using namespace ps2psp::mips;
using ps2psp::test::dump_hlil;
using ps2psp::test::make_code_view;

namespace {

constexpr uint32_t r_op(uint32_t rs, uint32_t rt, uint32_t rd, uint32_t sa, uint32_t fn) {
  return (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | fn;
}
constexpr uint32_t i_op(uint32_t op, uint32_t rs, uint32_t rt, int16_t imm) {
  return (op << 26) | (rs << 21) | (rt << 16) | (static_cast<uint16_t>(imm));
}

}  // namespace

TEST_CASE("all 5 PS2/PSP platforms and 7 calling conventions register cleanly") {
  auto ee = Platform::GetByName("ps2-ee");
  auto iop = Platform::GetByName("ps2-iop");
  auto vu0 = Platform::GetByName("ps2-vu0");
  auto vu1 = Platform::GetByName("ps2-vu1");
  auto psp = Platform::GetByName("psp-allegrex");
  REQUIRE(ee && iop && vu0 && vu1 && psp);

  CHECK(ee->GetDefaultCallingConvention()->GetName() == "ps2-eabi64");
  CHECK(ee->GetSystemCallConvention()->GetName() == "ps2-ee-syscall");
  CHECK(ee->GetArchitecture()->GetCallingConventionByName("ps2-n32") != nullptr);
  CHECK(iop->GetDefaultCallingConvention()->GetName() == "ps2-iop-o32");
  CHECK(vu0->GetDefaultCallingConvention()->GetName() == "ps2-vu-call");
  CHECK(vu1->GetDefaultCallingConvention()->GetName() == "ps2-vu-call");
  CHECK(psp->GetDefaultCallingConvention()->GetName() == "psp-eabi32");
  CHECK(psp->GetSystemCallConvention()->GetName() == "psp-syscall");
}

TEST_CASE("commercial ABI rules: all-12 $f20..$f31 saved, soft-float double in GPR, 128b & 64b split locations") {
  auto ee_arch = Architecture::GetByName("ps2-r5900");
  auto psp_arch = Architecture::GetByName("psp-allegrex");
  REQUIRE(ee_arch && psp_arch);

  auto eabi64 = ee_arch->GetCallingConventionByName("ps2-eabi64");
  auto n32 = ee_arch->GetCallingConventionByName("ps2-n32");
  auto eabi32 = psp_arch->GetCallingConventionByName("psp-eabi32");
  REQUIRE(eabi64 && n32 && eabi32);

  // Commercial PS2 EABI64 and PSP EABI32 save ALL 12 FPRs $f20..$f31; N32 saves even-only!
  auto has_reg = [](const std::vector<uint32_t>& v, uint32_t r) {
    return std::find(v.begin(), v.end(), r) != v.end();
  };
  const auto ee_saved = eabi64->GetCalleeSavedRegisters();
  const auto n32_saved = n32->GetCalleeSavedRegisters();
  const auto psp_saved = eabi32->GetCalleeSavedRegisters();
  for (uint32_t f = 20; f <= 31; ++f) {
    CHECK(has_reg(ee_saved, fpr_reg(f)));
    CHECK(has_reg(psp_saved, fpr_reg(f)));
    CHECK(has_reg(n32_saved, fpr_reg(f)) == ((f & 1u) == 0));
  }

  // PS2 EABI64 parameter locations: (float, double, u_long128) -> ($f12, $a0, {$a1, $a1_hi})
  std::vector<FunctionParameter> ee_params = {
      {"f", Type::FloatType(4)},
      {"d", Type::FloatType(8)},
      {"q", Type::IntegerType(16, false)},
  };
  auto ee_locs = eabi64->GetParameterLocations(nullptr, std::nullopt, ee_params);
  REQUIRE(ee_locs.size() == 3);
  CHECK(ee_locs[0].components.size() == 1);
  CHECK(ee_locs[0].components[0].variable == Variable::Register(fpr_reg(12)));
  CHECK(ee_locs[1].components.size() == 1);
  CHECK(ee_locs[1].components[0].variable == Variable::Register(REG_A0));
  REQUIRE(ee_locs[2].components.size() == 2);
  CHECK(ee_locs[2].components[0].variable == Variable::Register(REG_A1));
  CHECK(ee_locs[2].components[1].variable == Variable::Register(gpr_hi(REG_A1)));

  // PSP EABI32 parameter locations: (int32, int64, float) -> ($a0, ($a2,$a3) aligned even-odd!, $f12)
  std::vector<FunctionParameter> psp_params = {
      {"fd", Type::IntegerType(4, true)},
      {"offset", Type::IntegerType(8, true)},
      {"scale", Type::FloatType(4)},
  };
  auto psp_locs = eabi32->GetParameterLocations(nullptr, std::nullopt, psp_params);
  REQUIRE(psp_locs.size() == 3);
  CHECK(psp_locs[0].components[0].variable == Variable::Register(REG_A0));
  REQUIRE(psp_locs[1].components.size() == 2);
  CHECK(psp_locs[1].components[0].variable == Variable::Register(REG_A2));
  CHECK(psp_locs[1].components[1].variable == Variable::Register(REG_A3));
  CHECK(psp_locs[2].components[0].variable == Variable::Register(fpr_reg(12)));
}

TEST_CASE("PS2 EE positive (0x42 SignalSema) and negative (-0x43 iSignalSema) syscalls resolve in HLIL") {
  auto ee_plat = Platform::GetByName("ps2-ee");
  REQUIRE(ee_plat != nullptr);

  // Positive syscall: addiu $v1, $zero, 0x42; syscall; jr $ra; nop
  auto bv_pos = make_code_view(ee_plat, 0x00100000, {
      i_op(0x09, REG_ZERO, REG_V1, 0x42),
      0x0000000Cu,
      r_op(REG_RA, 0, 0, 0, 0x08),
      0u,
  });
  auto funcs_pos = bv_pos->GetAnalysisFunctionList();
  REQUIRE(funcs_pos.size() == 1);
  const std::string hlil_pos = dump_hlil(funcs_pos[0]);
  CHECK_MSG(hlil_pos.find("SignalSema") != std::string::npos, "expected SignalSema in HLIL, got:\n" << hlil_pos);

  // Negative ISR syscall: addiu $v1, $zero, -0x43 (0xFFBD); syscall; jr $ra; nop
  auto bv_neg = make_code_view(ee_plat, 0x00100000, {
      i_op(0x09, REG_ZERO, REG_V1, -0x43),
      0x0000000Cu,
      r_op(REG_RA, 0, 0, 0, 0x08),
      0u,
  });
  auto funcs_neg = bv_neg->GetAnalysisFunctionList();
  REQUIRE(funcs_neg.size() == 1);
  const std::string hlil_neg = dump_hlil(funcs_neg[0]);
  CHECK_MSG(hlil_neg.find("iSignalSema") != std::string::npos, "expected iSignalSema in HLIL, got:\n" << hlil_neg);
}

TEST_CASE("$gp metadata seeds ConstantPointerValue in CallingConvention::GetIncomingRegisterValue") {
  auto psp_plat = Platform::GetByName("psp-allegrex");
  REQUIRE(psp_plat != nullptr);

  // lw $v0, -0x7F00($gp); jr $ra; nop
  auto bv = make_code_view(psp_plat, 0x08804000, {
      i_op(0x23, REG_GP, REG_V0, static_cast<int16_t>(-0x7F00)),
      r_op(REG_RA, 0, 0, 0, 0x08),
      0u,
  });
  bv->StoreMetadata("ps2psp.gp", new Metadata(uint64_t{0x08908000}));
  bv->Reanalyze();
  bv->UpdateAnalysisAndWait();

  auto funcs = bv->GetAnalysisFunctionList();
  REQUIRE(funcs.size() == 1);
  const std::string hlil = dump_hlil(funcs[0]);
  // 0x08908000 - 0x7F00 = 0x08900100
  CHECK_MSG(hlil.find("0x8900100") != std::string::npos, "expected $gp-folded address 0x8900100 in HLIL, got:\n" << hlil);
}

TEST_CASE("embedded OS databases (EE syscalls, IOP ordinals, zlib PSP NIDs) and TypeLibraries load cleanly") {
  // PS2 EE
  CHECK(ps2psp::data::ps2_ee_syscalls_count() >= 145);
  auto* sig = ps2psp::data::lookup_ps2_ee_syscall(0x42);
  REQUIRE(sig != nullptr);
  CHECK(std::string(sig->name) == "SignalSema");
  auto* isig = ps2psp::data::lookup_ps2_ee_syscall(-0x43);
  REQUIRE(isig != nullptr);
  CHECK(std::string(isig->name) == "iSignalSema");
  auto* ex = ps2psp::data::lookup_ps2_ee_syscall(0x23);
  REQUIRE(ex != nullptr);
  CHECK(ex->noreturn);

  // PS2 IOP
  CHECK(ps2psp::data::ps2_iop_ordinals_count() >= 1000);
  auto* sd = ps2psp::data::lookup_ps2_iop_ordinal("libsd", 5);
  REQUIRE(sd != nullptr);
  CHECK(std::string(sd->name) == "sceSdSetParam");
  auto* slp = ps2psp::data::lookup_ps2_iop_ordinal("thbase", 24);
  REQUIRE(slp != nullptr);
  CHECK(std::string(slp->name) == "SleepThread");

  // PSP zlib-compressed NID DB + curated prototypes
  CHECK(ps2psp::data::psp_nid_total_count() >= 20000);
  CHECK(ps2psp::data::lookup_psp_nid("ThreadManForUser", 0x446D8DE6u) == "sceKernelCreateThread");
  CHECK(ps2psp::data::lookup_psp_nid("syslib", 0xD632ACDBu) == "module_start");
  auto* p_exit = ps2psp::data::lookup_psp_proto("sceKernelExitThread");
  REQUIRE(p_exit != nullptr);
  CHECK(p_exit->noreturn);

  // Verify TypeLibraries registered on platforms
  auto psp_plat = Platform::GetByName("psp-allegrex");
  auto libs = psp_plat->GetTypeLibrariesByName("psp-sdk");
  REQUIRE(!libs.empty());
  auto create_fn = libs[0]->GetNamedObject(QualifiedName("sceKernelCreateThread"));
  REQUIRE(create_fn != nullptr);
  CHECK(create_fn->GetClass() == FunctionTypeClass);
  auto exit_fn = libs[0]->GetNamedObject(QualifiedName("sceKernelExitThread"));
  REQUIRE(exit_fn != nullptr);
  CHECK(!exit_fn->CanReturn().GetValue());
}
