#include <algorithm>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#include "binaryninjaapi.h"
#include "lowlevelilinstruction.h"
#include "mips/mips_types.hpp"
#include "test_harness.hpp"
#include "test_helpers.hpp"

using namespace BinaryNinja;
using namespace ps2psp::mips;
using ps2psp::test::make_arch_code_view;
using ps2psp::test::pack_words;

namespace {

std::string disasm_one(Architecture* arch, uint32_t word, uint64_t addr = 0x100000) {
  auto bytes = pack_words({word});
  size_t len = bytes.size();
  std::vector<InstructionTextToken> toks;
  if (!arch->GetInstructionText(bytes.data(), addr, len, toks)) return "<invalid>";
  std::string s;
  for (const auto& t : toks) s += t.text;
  return s;
}

constexpr uint32_t r_op(uint32_t rs, uint32_t rt, uint32_t rd, uint32_t sa, uint32_t fn) {
  return (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | fn;
}
constexpr uint32_t i_op(uint32_t op, uint32_t rs, uint32_t rt, int16_t imm) {
  return (op << 26) | (rs << 21) | (rt << 16) | (static_cast<uint16_t>(imm));
}

}  // namespace

TEST_CASE("strict ISA profile boundaries: R3000A vs R5900 vs Allegrex") {
  auto iop = Architecture::GetByName("ps2-iop");
  auto ee = Architecture::GetByName("ps2-r5900");
  auto psp = Architecture::GetByName("psp-allegrex");
  REQUIRE(iop && ee && psp);

  // rfe (0x42000010): valid ONLY on R3000A
  CHECK(disasm_one(iop, 0x42000010u) == "rfe");
  CHECK(disasm_one(ee, 0x42000010u) == "<invalid>");
  CHECK(disasm_one(psp, 0x42000010u) == "<invalid>");

  // beql $a0, $zero, +4 (0x50800001): invalid on R3000A, valid on R5900 and Allegrex
  CHECK(disasm_one(iop, i_op(0x14, 4, 0, 1)) == "<invalid>");
  CHECK(disasm_one(ee, i_op(0x14, 4, 0, 1)).find("beql") == 0);
  CHECK(disasm_one(psp, i_op(0x14, 4, 0, 1)).find("beql") == 0);

  // lwc1 $f2, 4($sp) (0xC7A20004): invalid on R3000A, valid with operands on R5900 and Allegrex!
  CHECK(disasm_one(iop, i_op(0x31, 29, 2, 4)) == "<invalid>");
  CHECK(disasm_one(ee, i_op(0x31, 29, 2, 4)).find("$f2, 0x4($sp)") != std::string::npos);
  CHECK(disasm_one(psp, i_op(0x31, 29, 2, 4)).find("$f2, 0x4($sp)") != std::string::npos);

  // R5900-only: daddu, dsrlv, lq, sq, mfsa, ei/di (0x42000038/39), rsqrt.s, madd.s, msub.s
  CHECK(disasm_one(ee, r_op(4, 5, 2, 0, 0x2D)).find("daddu") == 0);
  CHECK(disasm_one(ee, r_op(4, 5, 2, 0, 0x16)).find("dsrlv") == 0);
  CHECK(disasm_one(ee, i_op(0x1E, 29, 4, 0x10)).find("lq") == 0);
  CHECK(disasm_one(ee, r_op(0, 0, 2, 0, 0x28)).find("mfsa") == 0);
  CHECK(disasm_one(ee, 0x42000038u) == "ei");
  CHECK(disasm_one(ee, 0x42000039u) == "di");
  CHECK(disasm_one(ee, 0x0000000Fu) == "sync.l");
  CHECK(disasm_one(ee, 0x0000040Fu) == "sync.p");
  // R5900 rejects LL/SC, dmult, ldc1
  CHECK(disasm_one(ee, i_op(0x30, 4, 2, 0)) == "<invalid>");
  CHECK(disasm_one(ee, r_op(4, 5, 0, 0, 0x1C)) == "<invalid>");
  CHECK(disasm_one(ee, i_op(0x35, 4, 2, 0)) == "<invalid>");

  // R5900 sqrt.s reads ft (bits 20..16), whereas Allegrex sqrt.s reads fs (bits 15..11)!
  // op=17, fmt=16, ft=5, fs=6, fd=2, fn=4 => 0x46053084
  CHECK(disasm_one(ee, 0x46053084u).find("$f2, $f5") != std::string::npos);
  CHECK(disasm_one(psp, 0x46053084u).find("$f2, $f6") != std::string::npos);

  // Allegrex-only scalar ops: clz, clo, madd, msub, max, min, rotr, ext, ins, wsbw, bitrev, mfic, mtic, halt, SPECIAL3
  // 0x18=nop
  CHECK(disasm_one(psp, r_op(4, 0, 2, 0, 0x16)).find("clz") == 0);
  CHECK(disasm_one(psp, r_op(4, 0, 2, 0, 0x17)).find("clo") == 0);
  CHECK(disasm_one(psp, r_op(4, 5, 0, 0, 0x1C)).find("madd") == 0);
  CHECK(disasm_one(psp, r_op(4, 5, 0, 0, 0x2E)).find("msub") == 0);
  CHECK(disasm_one(psp, r_op(4, 5, 2, 0, 0x2C)).find("max") == 0);
  CHECK(disasm_one(psp, r_op(4, 5, 2, 0, 0x2D)).find("min") == 0);
  CHECK(disasm_one(psp, r_op(1, 4, 2, 7, 0x02)).find("rotr") == 0);
  CHECK(disasm_one(psp, (31u << 26) | (4u << 21) | (2u << 16) | (7u << 11) | (3u << 6) | 0x00u).find("ext") == 0);
  CHECK(disasm_one(psp, (31u << 26) | (4u << 21) | (2u << 16) | (10u << 11) | (3u << 6) | 0x04u).find("ins") == 0);
  CHECK(disasm_one(psp, (31u << 26) | (4u << 16) | (2u << 11) | (3u << 6) | 0x20u).find("wsbw") == 0);
  CHECK(disasm_one(psp, (31u << 26) | (4u << 16) | (2u << 11) | (20u << 6) | 0x20u).find("bitrev") == 0);
  CHECK(disasm_one(psp, (31u << 26) | 0x18u) == "nop");
  CHECK(disasm_one(psp, 0x70000000u) == "halt");
  CHECK(disasm_one(psp, (28u << 26) | (2u << 16) | 0x24u).find("mfic") == 0);
  CHECK(disasm_one(psp, (28u << 26) | (2u << 16) | 0x26u).find("mtic") == 0);
  // Allegrex rejects MIPS32 3-op mul (SPECIAL2 fn=2)
  CHECK(disasm_one(psp, (28u << 26) | (4u << 21) | (5u << 16) | (2u << 11) | 2u) == "<invalid>");
}

TEST_CASE("PSP syscall stub executes delay-slot syscall BEFORE return") {
  auto psp = Architecture::GetByName("psp-allegrex");
  REQUIRE(psp);
  // jr $ra; syscall 0x2001
  const uint32_t jr_ra = r_op(REG_RA, 0, 0, 0, 0x08);
  const uint32_t syscall_2001 = (0x2001u << 6) | 0x0Cu;
  auto bv = make_arch_code_view(psp, 0x08804000, {jr_ra, syscall_2001});
  auto funcs = bv->GetAnalysisFunctionList();
  REQUIRE(funcs.size() == 1);
  auto llil = funcs[0]->GetLowLevelIL();
  REQUIRE(llil != nullptr);

  int syscall_idx = -1;
  int ret_idx = -1;
  for (size_t i = 0; i < llil->GetInstructionCount(); ++i) {
    auto ins = llil->GetInstruction(i);
    if (ins.operation == LLIL_SYSCALL) syscall_idx = static_cast<int>(i);
    if (ins.operation == LLIL_RET) ret_idx = static_cast<int>(i);
  }
  CHECK_MSG(syscall_idx >= 0, "expected LLIL_SYSCALL from delay slot");
  CHECK_MSG(ret_idx > syscall_idx, "expected LLIL_RET after LLIL_SYSCALL");
}

TEST_CASE("delay-slot hazard: jr $t0; lw $t0, 0($sp) snapshots old $t0 before delay load") {
  auto iop = Architecture::GetByName("ps2-iop");
  REQUIRE(iop);
  // jr $t0; lw $t0, 0($sp)
  auto bv = make_arch_code_view(iop, 0x10000, {r_op(REG_T0, 0, 0, 0, 0x08), i_op(0x23, REG_SP, REG_T0, 0)});
  auto funcs = bv->GetAnalysisFunctionList();
  REQUIRE(funcs.size() == 1);
  auto lifted = funcs[0]->GetLiftedIL();
  REQUIRE(lifted != nullptr);

  int snap_idx = -1;
  int load_idx = -1;
  int jump_idx = -1;
  for (size_t i = 0; i < lifted->GetInstructionCount(); ++i) {
    auto ins = lifted->GetInstruction(i);
    if (ins.operation == LLIL_SET_REG && LLIL_REG_IS_TEMP(ins.GetDestRegister<LLIL_SET_REG>())) {
      snap_idx = static_cast<int>(i);
    } else if (ins.operation == LLIL_SET_REG && ins.GetDestRegister<LLIL_SET_REG>() == REG_T0) {
      load_idx = static_cast<int>(i);
    } else if (ins.operation == LLIL_JUMP) {
      jump_idx = static_cast<int>(i);
    }
  }
  CHECK(snap_idx >= 0);
  CHECK(load_idx > snap_idx);
  CHECK(jump_idx > load_idx);
}

TEST_CASE("R5900 non-adjacent unaligned sdl/sdr pair fuses into single 8-byte store") {
  auto ee = Architecture::GetByName("ps2-r5900");
  REQUIRE(ee);
  // sdl $a0, 7($a1); addiu $v0, $zero, 1; sdr $a0, 0($a1); jr $ra; nop
  auto bv = make_arch_code_view(ee, 0x100000,
                                {
                                    i_op(0x2C, REG_A1, REG_A0, 7),
                                    i_op(0x09, REG_ZERO, REG_V0, 1),
                                    i_op(0x2D, REG_A1, REG_A0, 0),
                                    r_op(REG_RA, 0, 0, 0, 0x08),
                                    0x00000000u,
                                });
  auto funcs = bv->GetAnalysisFunctionList();
  REQUIRE(funcs.size() == 1);
  auto llil = funcs[0]->GetLowLevelIL();
  REQUIRE(llil != nullptr);

  int store8_count = 0;
  int load_count = 0;
  for (size_t i = 0; i < llil->GetInstructionCount(); ++i) {
    auto ins = llil->GetInstruction(i);
    if (ins.operation == LLIL_STORE && ins.size == 8) ++store8_count;
    ins.VisitExprs([&](const LowLevelILInstruction& e) {
      if (e.operation == LLIL_LOAD) ++load_count;
      return true;
    });
  }
  CHECK_MSG(store8_count == 1, "expected 1 fused 8-byte store, got " << store8_count);
  CHECK_MSG(load_count == 0, "expected 0 read-modify-write loads after fusion, got " << load_count);
}

TEST_CASE("R5900 branch-likely switch table resolves all 4 targets cleanly") {
  auto ee = Architecture::GetByName("ps2-r5900");
  REQUIRE(ee);
  // Jump table at 0x200000 with 4 case targets inside 0x100000..0x100060:
  //   0x100000: sltiu $a0, $v0, 4          (0x2c440004)
  //   0x100004: beql  $a0, $zero, +11      (-> 0x100034 default)
  //   0x100008:   lui $v0, 0x002f          (DELAY SLOT: MUST NOT clobber $v0 on fallthrough!)
  //   0x10000c: sll   $v0, $v0, 2
  //   0x100010: lui   $v1, 0x0020
  //   0x100014: addu  $v1, $v1, $v0
  //   0x100018: lw    $v1, 0($v1)
  //   0x10001c: jr    $v1
  //   0x100020:   nop
  //   0x100024: addiu $v0, $zero, 10; jr $ra; nop   (case 0)
  //   0x100030? wait let's space cases cleanly:
  //   case0 @ 0x100024 (2 insns: jr $ra; li $v0, 10)
  //   case1 @ 0x10002c (2 insns: jr $ra; li $v0, 20)
  //   case2 @ 0x100034 (2 insns: jr $ra; li $v0, 30)
  //   case3 @ 0x10003c (2 insns: jr $ra; li $v0, 40)
  //   default @ 0x100044 (2 insns: jr $ra; addiu $v0, $v0, 1) -> offset from 0x100008 = 0x3C = 15 words!
  auto ro = pack_words({0x100024u, 0x10002Cu, 0x100034u, 0x10003Cu});
  auto bv = make_arch_code_view(ee, 0x100000,
                                {
                                    i_op(0x0B, REG_V0, REG_A0, 4),          // 0x100000: sltiu $a0, $v0, 4
                                    i_op(0x14, REG_A0, REG_ZERO, 15),       // 0x100004: beql $a0, $zero, 0x100044
                                    i_op(0x0F, 0, REG_V0, 0x002F),          // 0x100008: lui $v0, 0x2f (delay slot!)
                                    r_op(0, REG_V0, REG_V0, 2, 0x00),       // 0x10000c: sll $v0, $v0, 2
                                    i_op(0x0F, 0, REG_V1, 0x0020),          // 0x100010: lui $v1, 0x20
                                    r_op(REG_V1, REG_V0, REG_V1, 0, 0x21),  // 0x100014: addu $v1, $v1, $v0
                                    i_op(0x23, REG_V1, REG_V1, 0),          // 0x100018: lw $v1, 0($v1)
                                    r_op(REG_V1, 0, 0, 0, 0x08),            // 0x10001c: jr $v1
                                    0x00000000u,                            // 0x100020: nop
                                    r_op(REG_RA, 0, 0, 0, 0x08),            // 0x100024: case 0
                                    i_op(0x09, REG_ZERO, REG_V0, 10),
                                    r_op(REG_RA, 0, 0, 0, 0x08),  // 0x10002c: case 1
                                    i_op(0x09, REG_ZERO, REG_V0, 20),
                                    r_op(REG_RA, 0, 0, 0, 0x08),  // 0x100034: case 2
                                    i_op(0x09, REG_ZERO, REG_V0, 30),
                                    r_op(REG_RA, 0, 0, 0, 0x08),  // 0x10003c: case 3
                                    i_op(0x09, REG_ZERO, REG_V0, 40),
                                    r_op(REG_RA, 0, 0, 0, 0x08),  // 0x100044: default
                                    i_op(0x09, REG_V0, REG_V0, 1),
                                },
                                ro, 0x200000);

  auto funcs = bv->GetAnalysisFunctionList();
  REQUIRE(funcs.size() == 1);
  auto targets = funcs[0]->GetIndirectBranchesAt(ee, 0x10001C);
  CHECK_MSG(targets.size() == 4, "expected 4 resolved switch targets, got " << targets.size());
}

TEST_CASE("R5900 COP1 uses dedicated facc and lifts msub.s as FloatSub (not FloatAdd)") {
  auto ee = Architecture::GetByName("ps2-r5900");
  REQUIRE(ee);
  // mula.s $f0, $f1 (0x4601001A); msub.s $f2, $f3, $f4 (0x4604189D); jr $ra; nop
  auto bv = make_arch_code_view(ee, 0x100000,
                                {
                                    (17u << 26) | (16u << 21) | (1u << 16) | (0u << 11) | 0x1Au,
                                    (17u << 26) | (16u << 21) | (4u << 16) | (3u << 11) | (2u << 6) | 0x1Du,
                                    r_op(REG_RA, 0, 0, 0, 0x08),
                                    0u,
                                });
  auto funcs = bv->GetAnalysisFunctionList();
  REQUIRE(funcs.size() == 1);
  auto lifted = funcs[0]->GetLiftedIL();
  REQUIRE(lifted != nullptr);

  bool wrote_facc = false;
  bool saw_fsub = false;
  bool touched_vacc = false;
  for (size_t i = 0; i < lifted->GetInstructionCount(); ++i) {
    auto ins = lifted->GetInstruction(i);
    if (ins.operation == LLIL_SET_REG) {
      uint32_t reg = ins.GetDestRegister<LLIL_SET_REG>();
      if (reg == REG_FACC) wrote_facc = true;
      if (reg >= REG_VACC_BASE && reg <= REG_VACC_LAST) touched_vacc = true;
    }
    ins.VisitExprs([&](const LowLevelILInstruction& e) {
      if (e.operation == LLIL_FSUB) saw_fsub = true;
      return true;
    });
  }
  CHECK(wrote_facc);
  CHECK(saw_fsub);
  CHECK(!touched_vacc);
}

TEST_CASE("R5900 MMI decodes and lifts 128-bit logic, HI1/LO1, and packed SIMD with zero Unimplemented") {
  auto ee = Architecture::GetByName("ps2-r5900");
  REQUIRE(ee);
  auto mmi = [](uint32_t rs, uint32_t rt, uint32_t rd, uint32_t sa, uint32_t fn) {
    return (0x1Cu << 26) | (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | fn;
  };
  // por $v0, $a0, $a1 (MMI3 sa=0x12, fn=0x29)
  // pcpyld $v1, $a0, $a1 (MMI2 sa=0x0E, fn=0x09)
  // paddw $t0, $a0, $a1 (MMI0 sa=0x00, fn=0x08)
  // mult1 $t1, $a0, $a1 (direct fn=0x18)
  // pmflo $t2 (MMI2 sa=0x09, fn=0x09)
  // jr $ra; nop
  const uint32_t por_w = mmi(REG_A0, REG_A1, REG_V0, 0x12, 0x29);
  const uint32_t pcpyld_w = mmi(REG_A0, REG_A1, REG_V1, 0x0E, 0x09);
  const uint32_t paddw_w = mmi(REG_A0, REG_A1, REG_T0, 0x00, 0x08);
  const uint32_t mult1_w = mmi(REG_A0, REG_A1, REG_T1, 0x00, 0x18);
  const uint32_t pmflo_w = mmi(0, 0, REG_T2, 0x09, 0x09);

  CHECK(disasm_one(ee, por_w).find("por") == 0);
  CHECK(disasm_one(ee, pcpyld_w).find("pcpyld") == 0);
  CHECK(disasm_one(ee, paddw_w).find("paddw") == 0);
  CHECK(disasm_one(ee, mult1_w).find("mult1") == 0);
  CHECK(disasm_one(ee, pmflo_w).find("pmflo") == 0);

  auto bv =
      make_arch_code_view(ee, 0x100000, {por_w, pcpyld_w, paddw_w, mult1_w, pmflo_w, r_op(REG_RA, 0, 0, 0, 0x08), 0u});
  auto funcs = bv->GetAnalysisFunctionList();
  REQUIRE(funcs.size() == 1);
  auto lifted = funcs[0]->GetLiftedIL();
  REQUIRE(lifted != nullptr);

  bool saw_unimpl = false;
  bool wrote_v0_hi = false;
  bool wrote_lo1 = false;
  bool saw_paddw = false;
  for (size_t i = 0; i < lifted->GetInstructionCount(); ++i) {
    auto ins = lifted->GetInstruction(i);
    if (ins.operation == LLIL_UNIMPL) saw_unimpl = true;
    if (ins.operation == LLIL_SET_REG) {
      if (ins.GetDestRegister<LLIL_SET_REG>() == gpr_hi(REG_V0)) wrote_v0_hi = true;
      if (ins.GetDestRegister<LLIL_SET_REG>() == REG_LO1) wrote_lo1 = true;
    }
    if (ins.operation == LLIL_INTRINSIC && ins.GetIntrinsic<LLIL_INTRINSIC>() == INTRIN_MMI_PADDW) saw_paddw = true;
  }
  CHECK(!saw_unimpl);
  CHECK_MSG(wrote_v0_hi, "por must update upper 64-bit half $v0_hi natively");
  CHECK_MSG(wrote_lo1, "mult1 must write dedicated $lo1");
  CHECK(saw_paddw);
}

TEST_CASE("R5900 VU0 COP2 Macro decodes and lifts lqc2/sqc2, qmfc2, vf0 const, vadd, vopmula/vopmsub, vclipw") {
  auto ee = Architecture::GetByName("ps2-r5900");
  REQUIRE(ee);
  // lqc2 $vf1, 0x10($a0) (op=0x36, rs=a0, rt=1, imm=0x10)
  // vadd.xyzw $vf2, $vf1, $vf0 (op=0x12, bit25=1, dest=0xF, ft=0, fs=1, fd=2, fn=0x28)
  // vopmula.xyz $acc, $vf1, $vf2 (op=0x12, bit25=1, dest=0xE, ft=2, fs=1, fd=0xB, fn=0x3E -> code=0x2E)
  // vopmsub.xyz $vf3, $vf1, $vf2 (op=0x12, bit25=1, dest=0xE, ft=2, fs=1, fd=3, fn=0x2E)
  // vclipw.xyz $vf3, $vf2.w (op=0x12, bit25=1, dest=0xE, ft=2, fs=3, fd=7, fn=0x3F -> code=0x1F)
  // sqc2 $vf3, 0x20($a0) (op=0x3E, rs=a0, rt=3, imm=0x20)
  // jr $ra; nop
  const uint32_t lqc2 = i_op(0x36, REG_A0, 1, 0x10);
  const uint32_t vadd = (0x12u << 26) | (1u << 25) | (0xFu << 21) | (0u << 16) | (1u << 11) | (2u << 6) | 0x28u;
  const uint32_t vopmula = (0x12u << 26) | (1u << 25) | (0xEu << 21) | (2u << 16) | (1u << 11) | (0xBu << 6) | 0x3Eu;
  const uint32_t vopmsub = (0x12u << 26) | (1u << 25) | (0xEu << 21) | (2u << 16) | (1u << 11) | (3u << 6) | 0x2Eu;
  const uint32_t vclipw = (0x12u << 26) | (1u << 25) | (0xEu << 21) | (2u << 16) | (3u << 11) | (7u << 6) | 0x3Fu;
  const uint32_t sqc2 = i_op(0x3E, REG_A0, 3, 0x20);

  CHECK(disasm_one(ee, lqc2).find("lqc2") == 0);
  CHECK(disasm_one(ee, vadd).find("vadd.xyzw") == 0);
  CHECK(disasm_one(ee, vopmula).find("vopmula") == 0);
  CHECK(disasm_one(ee, vopmsub).find("vopmsub") == 0);
  CHECK(disasm_one(ee, vclipw).find("vclipw") == 0);
  CHECK(disasm_one(ee, sqc2).find("sqc2") == 0);

  auto bv =
      make_arch_code_view(ee, 0x100000, {lqc2, vadd, vopmula, vopmsub, vclipw, sqc2, r_op(REG_RA, 0, 0, 0, 0x08), 0u});
  auto funcs = bv->GetAnalysisFunctionList();
  REQUIRE(funcs.size() == 1);
  auto lifted = funcs[0]->GetLiftedIL();
  REQUIRE(lifted != nullptr);

  bool saw_unimpl = false;
  bool wrote_vf2_w = false;
  bool wrote_vacc_x = false;
  bool saw_clipw = false;
  int store_count = 0;
  for (size_t i = 0; i < lifted->GetInstructionCount(); ++i) {
    auto ins = lifted->GetInstruction(i);
    if (ins.operation == LLIL_UNIMPL) saw_unimpl = true;
    if (ins.operation == LLIL_SET_REG) {
      if (ins.GetDestRegister<LLIL_SET_REG>() == vf_lane(2, 3)) wrote_vf2_w = true;
      if (ins.GetDestRegister<LLIL_SET_REG>() == vacc_lane(0)) wrote_vacc_x = true;
    }
    if (ins.operation == LLIL_INTRINSIC && ins.GetIntrinsic<LLIL_INTRINSIC>() == INTRIN_VU0_CLIPW) saw_clipw = true;
    if (ins.operation == LLIL_STORE) ++store_count;
  }
  CHECK(!saw_unimpl);
  CHECK(wrote_vf2_w);
  CHECK(wrote_vacc_x);
  CHECK(saw_clipw);
  CHECK(store_count == 4);
}

TEST_CASE("standalone GetInstructionLowLevelIL tolerates functionless LowLevelILFunction (linear sweep guard)") {
  auto ee = Architecture::GetByName("ps2-r5900");
  auto vu = Architecture::GetByName("ps2-vu");
  REQUIRE(ee && vu);

  // j 0x00100020 (triggers emit_jump_to_target)
  const uint32_t j_word = (0x02u << 26) | (0x00100020u >> 2);
  const uint8_t j_bytes[4] = {
      static_cast<uint8_t>(j_word & 0xFFu),
      static_cast<uint8_t>((j_word >> 8) & 0xFFu),
      static_cast<uint8_t>((j_word >> 16) & 0xFFu),
      static_cast<uint8_t>((j_word >> 24) & 0xFFu),
  };
  Ref<LowLevelILFunction> bare_il = new LowLevelILFunction(ee, nullptr);
  size_t len = sizeof(j_bytes);
  CHECK(ee->GetInstructionLowLevelIL(j_bytes, 0x00100000, len, *bare_il));

  // R5900 COP2 branch-likely `bc2fl` standalone GetInstructionLowLevelIL must succeed (not fall into lift_r5900_cop2).
  const uint8_t bc2fl_bytes[4] = {0x02, 0x00, 0x02, 0x49};
  Ref<LowLevelILFunction> bare_bc2_il = new LowLevelILFunction(ee, nullptr);
  size_t blen = sizeof(bc2fl_bytes);
  CHECK(ee->GetInstructionLowLevelIL(bc2fl_bytes, 0x00100000, blen, *bare_bc2_il));

  // VU unconditional branch `b +4 | nop`
  const uint8_t vu_b[8] = {0x04, 0x00, 0x00, 0x40, 0xFF, 0x02, 0x00, 0x00};
  Ref<LowLevelILFunction> bare_vu_il = new LowLevelILFunction(vu, nullptr);
  size_t vlen = sizeof(vu_b);
  CHECK(vu->GetInstructionLowLevelIL(vu_b, 0x0000, vlen, *bare_vu_il));
}

TEST_CASE("MIPS core: jr $ra + lq delay slot isolation, bltzal mid-block, jalr CFG & $zero, patcher guards") {
  auto ee = Architecture::GetByName("ps2-r5900");
  auto psp = Architecture::GetByName("psp-allegrex");
  REQUIRE(ee && psp);

  // 1) `jr $ra; lq $ra, 0($sp)` — return target MUST snapshot $ra BEFORE delay-slot `lq` overwrites $ra,
  //    and `lq`'s internal temp must NOT collide with kBranchTemp (temp 60)!
  //    lq $ra, 0($sp): op=0x1E (30), rs=$sp(29), rt=$ra(31), imm=0
  const uint32_t jr_ra = (REG_RA << 21) | 0x08u;
  const uint32_t lq_ra_sp = (0x1Eu << 26) | (REG_SP << 21) | (REG_RA << 16);
  auto bv1 = make_arch_code_view(ee, 0x00100000, {jr_ra, lq_ra_sp});
  auto funcs1 = bv1->GetAnalysisFunctionList();
  REQUIRE(funcs1.size() == 1);
  auto f1 = funcs1[0];
  auto il1 = f1->GetLiftedIL();
  REQUIRE(il1 != nullptr);
  int snap_idx = -1, lq_ra_idx = -1, ret_idx = -1;
  bool ret_uses_branch_temp = false;
  for (size_t i = 0; i < il1->GetInstructionCount(); ++i) {
    auto ins = il1->GetInstruction(i);
    if (ins.operation == LLIL_SET_REG) {
      const uint32_t dst = ins.GetDestRegister<LLIL_SET_REG>();
      if (dst == LLIL_TEMP(60)) snap_idx = static_cast<int>(i);
      if (dst == REG_RA) lq_ra_idx = static_cast<int>(i);
    } else if (ins.operation == LLIL_RET) {
      ret_idx = static_cast<int>(i);
      ins.VisitExprs([&](const LowLevelILInstruction& e) {
        if (e.operation == LLIL_REG && e.GetSourceRegister<LLIL_REG>() == LLIL_TEMP(60)) ret_uses_branch_temp = true;
        return true;
      });
    }
  }
  CHECK(snap_idx >= 0);
  CHECK(lq_ra_idx > snap_idx);
  CHECK(ret_idx > lq_ra_idx);
  CHECK(ret_uses_branch_temp);

  // 2) `bltzal $zero, .+4; nop; jr $ra; nop` — always-false link branch sets $ra = fallthrough and continues cleanly.
  const uint32_t bltzal_zero = (0x01u << 26) | (REG_ZERO << 21) | (0x10u << 16) | 1u;
  const uint32_t jalr_t9 = (REG_T9 << 21) | (REG_RA << 11) | 0x09u;
  const uint32_t jalr_zero_ra = (REG_RA << 21) | (REG_ZERO << 11) | 0x09u;  // jalr $zero, $ra -> return!
  auto bv2 = make_arch_code_view(ee, 0x00100100, {bltzal_zero, 0u, jalr_t9, 0u, jalr_zero_ra, 0u});
  auto funcs2 = bv2->GetAnalysisFunctionList();
  REQUIRE(funcs2.size() == 1);
  auto f2 = funcs2[0];
  // Function must reach the trailing jalr $zero, $ra at 0x00100110 (CFG did NOT truncate after bltzal or jalr!)
  bool reached_end = false;
  for (const auto& bb : f2->GetBasicBlocks()) {
    if (bb->GetStart() <= 0x00100110 && bb->GetEnd() > 0x00100110) reached_end = true;
  }
  CHECK_MSG(reached_end, "expected CFG to reach 0x00100110 past bltzal and jalr $t9");
  auto il2 = f2->GetLiftedIL();
  REQUIRE(il2 != nullptr);
  bool saw_ret = false;
  for (size_t i = 0; i < il2->GetInstructionCount(); ++i) {
    if (il2->GetInstruction(i).operation == LLIL_RET) saw_ret = true;
  }
  CHECK_MSG(saw_ret, "expected jalr $zero, $ra to lift as LLIL_RET");

  // 3) R5900 `pmaddw` reads LO/HI and `cfc2` sign-extends 16-bit VI register.
  //    pmaddw $v0, $a0, $a1: MMI(0x1C), rs=$a0(4), rt=$a1(5), rd=$v0(2), sa=0x00, fn=0x09 (MMI2)
  //    cfc2 $v1, $vi01: COP2(0x12), rs=0x02(CFC2), rt=$v1(3), rd=1(vi01)
  const uint32_t pmaddw = (0x1Cu << 26) | (REG_A0 << 21) | (REG_A1 << 16) | (REG_V0 << 11) | (0x00u << 6) | 0x09u;
  const uint32_t cfc2_vi1 = (0x12u << 26) | (0x02u << 21) | (REG_V1 << 16) | (1u << 11);
  auto bv3 = make_arch_code_view(ee, 0x00100200, {pmaddw, cfc2_vi1, jr_ra, 0u});
  auto funcs3 = bv3->GetAnalysisFunctionList();
  REQUIRE(funcs3.size() == 1);
  auto f3 = funcs3[0];
  auto il3 = f3->GetLiftedIL();
  REQUIRE(il3 != nullptr);
  bool pmaddw_reads_lo = false, cfc2_sx = false;
  for (size_t i = 0; i < il3->GetInstructionCount(); ++i) {
    auto ins = il3->GetInstruction(i);
    if (ins.address == 0x00100200) {
      ins.VisitExprs([&](const LowLevelILInstruction& e) {
        if ((e.operation == LLIL_REG && e.GetSourceRegister<LLIL_REG>() == REG_LO) ||
            (e.operation == LLIL_REG_SPLIT && e.GetLowRegister<LLIL_REG_SPLIT>() == REG_LO)) {
          pmaddw_reads_lo = true;
        }
        return true;
      });
    } else if (ins.address == 0x00100204) {
      ins.VisitExprs([&](const LowLevelILInstruction& e) {
        if (e.operation == LLIL_SX) cfc2_sx = true;
        return true;
      });
    }
  }
  CHECK_MSG(pmaddw_reads_lo, "pmaddw must read LO/HI accumulator registers");
  CHECK_MSG(cfc2_sx, "cfc2 reading 16-bit VI register must sign-extend");

  // 4) Patcher guards: reject branch-likely in IsNeverBranchPatchAvailable, accept VFPU bvt in InvertBranch.
  auto to_bytes = [](uint32_t w) -> std::vector<uint8_t> {
    return {static_cast<uint8_t>(w), static_cast<uint8_t>(w >> 8), static_cast<uint8_t>(w >> 16),
            static_cast<uint8_t>(w >> 24)};
  };
  const auto beql_b = to_bytes((0x14u << 26) | (REG_A0 << 21) | (REG_A1 << 16) | 2u);
  CHECK(!ee->IsNeverBranchPatchAvailable(beql_b.data(), 0x00100000, 4));
  CHECK(ee->IsInvertBranchPatchAvailable(beql_b.data(), 0x00100000, 4));

  auto bvt_b = to_bytes((0x12u << 26) | (0x08u << 21) | (1u << 16) | 2u);  // bvt 0, +2
  CHECK(psp->IsInvertBranchPatchAvailable(bvt_b.data(), 0x08804000, 4));
  CHECK(psp->InvertBranch(bvt_b.data(), 0x08804000, 4));
  CHECK((bvt_b[2] & 1u) == 0u);  // flipped to bvf (tf bit cleared)
  CHECK(!ee->IsSkipAndReturnValuePatchAvailable(beql_b.data(), 0x00100000, 4));
}

TEST_CASE("MIPS lifting: clean branch temps, no-op block safety, sp lq/sq frame folding, bltzal noreturn") {
  auto ee = Architecture::GetByName("ps2-r5900");
  auto iop = Architecture::GetByName("ps2-iop");
  REQUIRE(ee != nullptr && iop != nullptr);

  // 1) Non-clobbering delay slots (nop) emit ZERO kBranchTemp (LLIL_TEMP(60)) on beq & jr $ra,
  //    and non-zero no-op `sll $zero, $zero, 1` never yields LLIL_UNDEF!
  //    0x00: beq  $a0, $a1, +2 (-> 0x0C)
  //    0x04: nop
  //    0x08: sll  $zero, $zero, 1    (writes $zero -> explicit Nop, NOT empty block / LLIL_UNDEF!)
  //    0x0C: jr   $ra
  //    0x10: nop
  const uint32_t beq_p2 = (0x04u << 26) | (REG_A0 << 21) | (REG_A1 << 16) | 2u;
  const uint32_t sll_zero = (1u << 6);  // sll $zero, $zero, 1
  const uint32_t jr_ra = (REG_RA << 21) | 0x08u;
  auto bv1 = make_arch_code_view(iop, 0x00010000, {beq_p2, 0u, sll_zero, jr_ra, 0u});
  auto funcs1 = bv1->GetAnalysisFunctionList();
  REQUIRE(funcs1.size() == 1);
  auto il1 = funcs1[0]->GetLiftedIL();
  REQUIRE(il1 != nullptr);
  bool saw_branch_temp = false;
  bool saw_undef = false;
  for (size_t i = 0; i < il1->GetInstructionCount(); ++i) {
    auto ins = il1->GetInstruction(i);
    if (ins.operation == LLIL_UNDEF) saw_undef = true;
    if (ins.operation == LLIL_SET_REG && ins.GetDestRegister<LLIL_SET_REG>() == LLIL_TEMP(60)) saw_branch_temp = true;
  }
  CHECK_MSG(!saw_branch_temp, "non-clobbering delay slot must not emit kBranchTemp");
  CHECK_MSG(!saw_undef, "non-zero no-op instruction must not produce LLIL_UNDEF");

  // 2) R5900 `sq $ra, 0x10($sp)` + `lq $ra, 0x10($sp)` uses clean 8-byte $sp offsets without LLIL_TEMP(0),
  //    and KSEG0 `lw $v0, 0($t0)` narrows base pointer to 4-byte LowPart(4, ...).
  const uint32_t sq_ra = (0x1Fu << 26) | (REG_SP << 21) | (REG_RA << 16) | 0x0010u;
  const uint32_t lq_ra = (0x1Eu << 26) | (REG_SP << 21) | (REG_RA << 16) | 0x0010u;
  const uint32_t lui_kseg = (0x0Fu << 26) | (REG_T0 << 16) | 0x8001u;
  const uint32_t lw_kseg = (0x23u << 26) | (REG_T0 << 21) | (REG_V0 << 16) | 0u;
  auto bv2 = make_arch_code_view(ee, 0x00100000, {sq_ra, lw_kseg, lui_kseg, lq_ra, jr_ra, 0u});
  auto funcs2 = bv2->GetAnalysisFunctionList();
  REQUIRE(funcs2.size() == 1);
  auto il2 = funcs2[0]->GetLiftedIL();
  REQUIRE(il2 != nullptr);
  bool sp_used_temp0 = false;
  bool kseg_narrowed_4b = false;
  for (size_t i = 0; i < il2->GetInstructionCount(); ++i) {
    auto ins = il2->GetInstruction(i);
    if (ins.address == 0x00100000 || ins.address == 0x0010000C) {
      if (ins.operation == LLIL_SET_REG && ins.GetDestRegister<LLIL_SET_REG>() == LLIL_TEMP(0)) sp_used_temp0 = true;
    } else if (ins.address == 0x00100004) {
      ins.VisitExprs([&](const LowLevelILInstruction& e) {
        if (e.operation == LLIL_LOAD && e.GetSourceExpr<LLIL_LOAD>().size == 4) kseg_narrowed_4b = true;
        return true;
      });
    }
  }
  CHECK_MSG(!sp_used_temp0, "sq/lq with $sp base must preserve stack frame offsets without LLIL_TEMP(0)");
  CHECK_MSG(kseg_narrowed_4b, "non-$sp R5900 load address must be 4-byte to prevent KSEG sign-extension");

  // 3) ConditionalCall (`bltzal $a0, noreturn_fn`) preserves fallthrough block even when callee is noreturn!
  //    0x00: bltzal $a0, +3 (-> 0x10 noreturn_fn)
  //    0x04: nop
  //    0x08: jr $ra
  //    0x0C: addiu $v0, $zero, 7
  //    0x10: noreturn_fn (marked CanReturn=false): b . (self-loop); nop
  const uint32_t bltzal_a0 = (0x01u << 26) | (REG_A0 << 21) | (0x10u << 16) | 3u;
  const uint32_t addiu_v0_7 = (0x09u << 26) | (REG_ZERO << 21) | (REG_V0 << 16) | 7u;
  const uint32_t b_self = (0x04u << 26) | 0xFFFFu;  // beq $zero, $zero, -1 -> self
  auto ee_plat = Platform::GetByName("ps2-ee");
  auto bv3 = ps2psp::test::make_code_view(ee_plat, 0x00100200, {bltzal_a0, 0u, jr_ra, addiu_v0_7, b_self, 0u});
  auto nret = bv3->AddFunctionForAnalysis(ee_plat, 0x00100210);
  REQUIRE(nret != nullptr);
  nret->SetAutoCanReturn(Confidence<bool>(false, BN_FULL_CONFIDENCE));
  auto caller3 = bv3->GetAnalysisFunction(ee_plat, 0x00100200);
  REQUIRE(caller3 != nullptr);
  caller3->Reanalyze();
  bv3->UpdateAnalysisAndWait();
  bool reached_ret = false;
  for (const auto& bb : caller3->GetBasicBlocks()) {
    if (bb->GetStart() <= 0x00100208 && bb->GetEnd() > 0x00100208) reached_ret = true;
  }
  CHECK_MSG(reached_ret, "ConditionalCall bltzal to noreturn callee must keep fallthrough block 0x00100208");

  // 4) Profile-scoped intrinsics: ps2-iop exposes neither R5900 MMI/VU0 nor PSP VFPU intrinsics.
  const auto iop_intrins = iop->GetAllIntrinsics();
  auto has_intrin = [&](uint32_t id) {
    return std::find(iop_intrins.begin(), iop_intrins.end(), id) != iop_intrins.end();
  };
  CHECK(!has_intrin(INTRIN_MMI_PADDW));
  CHECK(!has_intrin(INTRIN_VFPU_FLUSH));
  CHECK(!has_intrin(INTRIN_VU0_RNEXT));
  CHECK(has_intrin(INTRIN_MFC0));

  // 5) R5900 COP2 VR dataflow: vrinit -> vrnext -> vrget reads and writes REG_VR consistently.
  const uint32_t vrinit_v1 = (0x12u << 26) | (0x10u << 21) | (1u << 11) | (0x10u << 6) | 0x3Eu;
  const uint32_t vrnext_v2 = (0x12u << 26) | (0x18u << 21) | (2u << 16) | (0x10u << 6) | 0x3Cu;
  const uint32_t vrget_v3 = (0x12u << 26) | (0x18u << 21) | (3u << 16) | (0x10u << 6) | 0x3Du;
  auto bv4 = make_arch_code_view(ee, 0x00100300, {vrinit_v1, vrnext_v2, vrget_v3, jr_ra, 0u});
  auto funcs4 = bv4->GetAnalysisFunctionList();
  REQUIRE(funcs4.size() == 1);
  auto il4 = funcs4[0]->GetLiftedIL();
  REQUIRE(il4 != nullptr);
  int vr_writes = 0;
  int vr_reads = 0;
  for (size_t i = 0; i < il4->GetInstructionCount(); ++i) {
    auto ins = il4->GetInstruction(i);
    if (ins.operation == LLIL_SET_REG && ins.GetDestRegister<LLIL_SET_REG>() == REG_VR) ++vr_writes;
    if (ins.operation == LLIL_INTRINSIC) {
      for (const auto& out : ins.GetOutputRegisterOrFlagList<LLIL_INTRINSIC>()) {
        if (out.IsRegister() && out.GetRegister() == REG_VR) ++vr_writes;
      }
    }
    ins.VisitExprs([&](const LowLevelILInstruction& e) {
      if (e.operation == LLIL_REG && e.GetSourceRegister<LLIL_REG>() == REG_VR) ++vr_reads;
      return true;
    });
  }
  CHECK_MSG(vr_writes == 2, "expected 2 REG_VR writes (vrinit + vrnext), got " << vr_writes);
  CHECK_MSG(vr_reads == 3, "expected 3 REG_VR reads (vrnext input + lane store + vrget), got " << vr_reads);
}

TEST_CASE("MIPS and VU architectures register control/status registers as system registers") {
  auto check_sys = [](const char* arch_name, std::initializer_list<const char*> expected_names) {
    auto a = Architecture::GetByName(arch_name);
    REQUIRE(a != nullptr);
    const auto all = a->GetAllRegisters();
    const auto sys = a->GetSystemRegisters();
    for (uint32_t r : sys) {
      CHECK(std::find(all.begin(), all.end(), r) != all.end());
      CHECK(!a->GetRegisterName(r).empty());
    }
    for (const char* name : expected_names) {
      const uint32_t id = a->GetRegisterByName(name);
      CHECK(id != BN_INVALID_REGISTER);
      CHECK(std::find(sys.begin(), sys.end(), id) != sys.end());
    }
  };
  check_sys("ps2-r5900", {"$fcr0", "$fcr31", "$vstatus", "$vmac", "$vclip"});
  check_sys("psp-allegrex", {"$fcr0", "$fcr31", "vfpu_spfx", "vfpu_tpfx", "vfpu_dpfx"});
  check_sys("ps2-vu", {"status", "mac", "clip", "R", "top", "itop"});
}
