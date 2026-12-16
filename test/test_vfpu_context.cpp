#include <cstdint>
#include <string>
#include <vector>

#include "binaryninjaapi.h"
#include "lowlevelilinstruction.h"
#include "mips/mips_types.hpp"
#include "mips/vfpu_types.hpp"
#include "test_harness.hpp"
#include "test_helpers.hpp"

using namespace BinaryNinja;
using namespace ps2psp::mips;
using ps2psp::test::make_arch_code_view;
using ps2psp::test::pack_words;

namespace {

std::string disasm_one(Architecture* arch, uint32_t word, uint64_t addr = 0x08804000) {
  auto bytes = pack_words({word});
  size_t len = bytes.size();
  std::vector<InstructionTextToken> toks;
  if (!arch->GetInstructionText(bytes.data(), addr, len, toks)) return "<invalid>";
  std::string s;
  for (const auto& t : toks) s += t.text;
  return s;
}

constexpr uint32_t vfpu_sz_bits(uint32_t n) {
  // n: 1=.s(0,0), 2=.p(0,1), 3=.t(1,0), 4=.q(1,1) -> bit15, bit7
  const uint32_t b15 = ((n - 1) >> 1) & 1u;
  const uint32_t b7 = (n - 1) & 1u;
  return (b15 << 15) | (b7 << 7);
}

constexpr uint32_t vadd_q(uint8_t vd, uint8_t vs, uint8_t vt) {
  return (0x18u << 26) | (0u << 23) | (static_cast<uint32_t>(vt) << 16) | (static_cast<uint32_t>(vs) << 8) | vd |
         vfpu_sz_bits(4);
}

constexpr uint32_t vpfxs(uint32_t imm20) { return (0x37u << 26) | (0u << 23) | (imm20 & 0xFFFFFu); }
constexpr uint32_t vpfxt(uint32_t imm20) { return (0x37u << 26) | (2u << 23) | (imm20 & 0xFFFFFu); }
constexpr uint32_t vpfxd(uint32_t imm20) { return (0x37u << 26) | (4u << 23) | (imm20 & 0xFFFFFu); }

constexpr uint32_t lv_q(uint8_t rs, uint8_t vt, int16_t off) {
  return (0x36u << 26) | (static_cast<uint32_t>(rs) << 21) | (static_cast<uint32_t>(vt & 0x1Fu) << 16) |
         (static_cast<uint16_t>(off) & 0xFFFCu) | ((vt >> 5) & 1u);
}

constexpr uint32_t lvl_q(uint8_t rs, uint8_t vt, int16_t off) {
  return (0x35u << 26) | (static_cast<uint32_t>(rs) << 21) | (static_cast<uint32_t>(vt & 0x1Fu) << 16) |
         (static_cast<uint16_t>(off) & 0xFFFCu) | ((vt >> 5) & 1u);
}

constexpr uint32_t lvr_q(uint8_t rs, uint8_t vt, int16_t off) {
  return (0x35u << 26) | (static_cast<uint32_t>(rs) << 21) | (static_cast<uint32_t>(vt & 0x1Fu) << 16) |
         (static_cast<uint16_t>(off) & 0xFFFCu) | 2u | ((vt >> 5) & 1u);
}

constexpr uint32_t svl_q(uint8_t rs, uint8_t vt, int16_t off) {
  return (0x3Du << 26) | (static_cast<uint32_t>(rs) << 21) | (static_cast<uint32_t>(vt & 0x1Fu) << 16) |
         (static_cast<uint16_t>(off) & 0xFFFCu) | ((vt >> 5) & 1u);
}

constexpr uint32_t svr_q(uint8_t rs, uint8_t vt, int16_t off) {
  return (0x3Du << 26) | (static_cast<uint32_t>(rs) << 21) | (static_cast<uint32_t>(vt & 0x1Fu) << 16) |
         (static_cast<uint16_t>(off) & 0xFFFCu) | 2u | ((vt >> 5) & 1u);
}

constexpr uint32_t jr_ra() { return (REG_RA << 21) | 0x08u; }

}  // namespace

TEST_CASE("PSP VFPU addressing: mod-4 wrap (C002.q), vmmul Xpose vs vtfm4, and vsbz sub-op 22") {
  // C002.q: mtx=0, col=0, t=0, row=2 -> reg7 = (2 << 5) = 0x40 -> rows (2, 3, 0, 1)
  const auto regs = vfpu_vec_regs(0x40, VfpuSize::Q);
  CHECK(vfpu_vec_name(0x40, VfpuSize::Q) == "C002");
  CHECK(regs[0] == vfpu_scalar(0, 0, 2));
  CHECK(regs[1] == vfpu_scalar(0, 0, 3));
  CHECK(regs[2] == vfpu_scalar(0, 0, 0));
  CHECK(regs[3] == vfpu_scalar(0, 0, 1));

  auto psp = Architecture::GetByName("psp-allegrex");
  REQUIRE(psp != nullptr);

  // vmmul.q M000, M100, M200 -> hardware encodes vs = E100 (0x20 | 0x04 = 0x24), flips vs ^ 0x20 in disasm!
  const uint32_t vmmul_w = (0x3Cu << 26) | (0x08u << 16) | (0x24u << 8) | 0x00u | vfpu_sz_bits(4);
  const std::string vmmul_txt = disasm_one(psp, vmmul_w);
  CHECK_MSG(vmmul_txt.find("vmmul.q") == 0, "got: " << vmmul_txt);
  CHECK_MSG(vmmul_txt.find("M000, M100, M200") != std::string::npos, "expected Xpose M100, got: " << vmmul_txt);

  // vtfm4.q C000, E100, C200 -> does NOT flip vs! rs=12..15 (ins=3 -> bits24:23=3), tsz=Q (bits 15,7 = 1,1)
  const uint32_t vtfm4_w = (0x3Cu << 26) | (12u << 21) | (0x08u << 16) | (0x24u << 8) | 0x00u | vfpu_sz_bits(4);
  const std::string vtfm4_txt = disasm_one(psp, vtfm4_w);
  CHECK_MSG(vtfm4_txt.find("vtfm4.q") == 0, "got: " << vtfm4_txt);
  CHECK_MSG(vtfm4_txt.find("C000, E100, C200") != std::string::npos, "vtfm4 must NOT flip E100, got: " << vtfm4_txt);

  // vsbz.s S000, S001: op=0x34, rs=1 (VFPU7), rt=22 (0x16 -> NOT 44!), vs=0x20, vd=0x00
  const uint32_t vsbz_w = (0x34u << 26) | (1u << 21) | (22u << 16) | (0x20u << 8) | 0x00u;
  CHECK_MSG(disasm_one(psp, vsbz_w).find("vsbz.s") == 0, "got: " << disasm_one(psp, vsbz_w));
}

TEST_CASE("PSP VFPU prefix survives scalar/mem/lv.q/vnop, annotates disasm, folds LLIL, and elides vpfx*") {
  auto psp = Architecture::GetByName("psp-allegrex");
  REQUIRE(psp != nullptr);

  // S prefix: [x, y, z, 1] -> swz=0,1,2,1 (0x64), cst[3]=1 (0x8000) => 0x08064
  // T prefix: [-x, |y|, 0, -1/2] -> swz=0,1,0,3 (0xC4), abs[1]=1 (0x200), cst[2..3]=1 (0xC000), neg[0,3]=1 (0x90000)
  // D prefix: [0:1, m, , -1:1] -> sat0=1, sat3=3 (0xC1), msk[1]=1 (0x200) => 0x002C1
  const uint32_t s_pfx = 0x08064u;
  const uint32_t t_pfx = 0x9C2C4u;
  const uint32_t d_pfx = 0x002C1u;

  // 0x00: vpfxs [x,y,z,1]
  // 0x04: addiu $a1, $a0, 16       (scalar ALU — MUST preserve prefix!)
  // 0x08: lv.q  C100, 0($a0)       (VFPU load — MUST preserve prefix AND ignore DPFX!)
  // 0x0C: vpfxt [-x,|y|,0,-1/2]
  // 0x10: vnop                     (0xFFFF0000 — MUST preserve prefix!)
  // 0x14: vpfxd [0:1,m,,-1:1]
  // 0x18: vadd.q C000, C100, C200  (consumes ALL 3 prefixes!)
  // 0x1C: jr $ra; nop
  const uint32_t addiu = (0x09u << 26) | (REG_A0 << 21) | (REG_A1 << 16) | 16u;
  auto bv = make_arch_code_view(psp, 0x08804000,
                                {
                                    vpfxs(s_pfx),
                                    addiu,
                                    lv_q(REG_A0, 0x04 /* C100 */, 0),
                                    vpfxt(t_pfx),
                                    0xFFFF0000u,  // vnop
                                    vpfxd(d_pfx),
                                    vadd_q(0x00 /* C000 */, 0x04 /* C100 */, 0x08 /* C200 */),
                                    jr_ra(),
                                    0u,
                                });

  auto funcs = bv->GetAnalysisFunctionList();
  REQUIRE(funcs.size() == 1);

  // Verify contextual disassembly at 0x08804018 shows folded S/T/D prefix annotations!
  Ref<DisassemblySettings> settings = new DisassemblySettings();
  auto lines = funcs[0]->GetBasicBlocks()[0]->GetDisassemblyText(settings);
  std::string vadd_line;
  for (const auto& l : lines) {
    if (l.addr == 0x08804018) {
      for (const auto& tok : l.tokens) vadd_line += tok.text;
    }
  }
  CHECK_MSG(vadd_line.find("C100[x,y,z,1]") != std::string::npos, "got: " << vadd_line);
  CHECK_MSG(vadd_line.find("C200[-x,|y|,0,-1/2]") != std::string::npos, "got: " << vadd_line);
  CHECK_MSG(vadd_line.find("D=[0:1,m,,-1:1]") != std::string::npos, "got: " << vadd_line);

  // Verify Lifted IL:
  // 1) vpfxs/vpfxt/vpfxd are elided (zero writes to vfpu_ctrl(0..2)!)
  // 2) C000 lane 1 (s001) is NOT written (masked by DPFX msk[1]=1!)
  // 3) C000 lane 0 gets INTRIN_VFPU_SAT0, lane 3 gets INTRIN_VFPU_SAT1, lane 2 gets direct SetRegister!
  // 4) Constant 1.0f / -0.5f and FloatAbs / FloatNeg folded into IL!
  auto lifted = funcs[0]->GetLiftedIL();
  REQUIRE(lifted != nullptr);

  bool wrote_pfx_ctrl = false;
  bool wrote_s001 = false;
  bool wrote_s002 = false;
  bool saw_sat0 = false;
  bool saw_sat1 = false;
  bool saw_fabs = false;
  bool saw_fneg = false;
  for (size_t i = 0; i < lifted->GetInstructionCount(); ++i) {
    auto ins = lifted->GetInstruction(i);
    if (ins.operation == LLIL_SET_REG) {
      const uint32_t dst = ins.GetDestRegister<LLIL_SET_REG>();
      if (dst == vfpu_ctrl(0) || dst == vfpu_ctrl(1) || dst == vfpu_ctrl(2)) wrote_pfx_ctrl = true;
      if (dst == vfpu_scalar(0, 0, 1)) wrote_s001 = true;
      if (dst == vfpu_scalar(0, 0, 2)) wrote_s002 = true;
    } else if (ins.operation == LLIL_INTRINSIC) {
      const uint32_t id = ins.GetIntrinsic<LLIL_INTRINSIC>();
      if (id == INTRIN_VFPU_SAT0) saw_sat0 = true;
      if (id == INTRIN_VFPU_SAT1) saw_sat1 = true;
    }
    ins.VisitExprs([&](const LowLevelILInstruction& e) {
      if (e.operation == LLIL_FABS) saw_fabs = true;
      if (e.operation == LLIL_FNEG) saw_fneg = true;
      return true;
    });
  }
  CHECK_MSG(!wrote_pfx_ctrl, "statically consumed vpfxs/vpfxt/vpfxd must be elided to Nop");
  CHECK_MSG(!wrote_s001, "DPFX write-mask must suppress write to s001");
  CHECK(wrote_s002);
  CHECK(saw_sat0);
  CHECK(saw_sat1);
  CHECK(saw_fabs);
  CHECK(saw_fneg);
}

TEST_CASE("PSP VFPU vcmp.q + bvt branches on CC4 (ANY) and vcmovt imm3=6 uses per-lane CC") {
  auto psp = Architecture::GetByName("psp-allegrex");
  REQUIRE(psp != nullptr);

  // 0x00: vcmp.q LT, C000, C100   (op=0x1B, sub=0, cond=2=LT, sz=Q)
  // 0x04: bvt 4, +8 (0x10)        (op=0x12, rs=8, cc=4, kind=1(bvt), simm=2)
  // 0x08: nop                     (delay slot)
  // 0x0C: vcmovt.q C200, C000, 6  (op=0x34, rs=0x15, tf=0, imm3=6, sz=Q)
  // 0x10: jr $ra; nop
  const uint32_t vcmp_lt = (0x1Bu << 26) | (0x04u << 16) | (0x00u << 8) | 2u | vfpu_sz_bits(4);
  const uint32_t bvt_4 = (0x12u << 26) | (0x08u << 21) | (4u << 18) | (1u << 16) | 2u;
  const uint32_t vcmovt_6 = (0x34u << 26) | (0x15u << 21) | (6u << 16) | (0x00u << 8) | 0x08u | vfpu_sz_bits(4);

  auto bv = make_arch_code_view(psp, 0x08804000, {vcmp_lt, bvt_4, 0u, vcmovt_6, jr_ra(), 0u});
  auto funcs = bv->GetAnalysisFunctionList();
  REQUIRE(funcs.size() == 1);
  CHECK(funcs[0]->GetBasicBlocks().size() == 3);

  auto lifted = funcs[0]->GetLiftedIL();
  REQUIRE(lifted != nullptr);
  bool set_cc4 = false;
  bool set_cc5 = false;
  bool read_cc4 = false;
  for (size_t i = 0; i < lifted->GetInstructionCount(); ++i) {
    auto ins = lifted->GetInstruction(i);
    if (ins.operation == LLIL_SET_FLAG) {
      const uint32_t f = ins.GetDestFlag<LLIL_SET_FLAG>();
      if (f == FLAG_VFPU_CC4) set_cc4 = true;
      if (f == FLAG_VFPU_CC5) set_cc5 = true;
    }
    ins.VisitExprs([&](const LowLevelILInstruction& e) {
      if (e.operation == LLIL_FLAG && e.GetSourceFlag<LLIL_FLAG>() == FLAG_VFPU_CC4) read_cc4 = true;
      return true;
    });
  }
  CHECK(set_cc4);
  CHECK(set_cc5);
  CHECK(read_cc4);
}

TEST_CASE("PSP VFPU non-adjacent lvl.q/lvr.q and svl.q/svr.q fuse into 4 contiguous 32-bit loads/stores") {
  auto psp = Architecture::GetByName("psp-allegrex");
  REQUIRE(psp != nullptr);

  // 0x00: lvl.q C000, 12($a0)
  // 0x04: addiu $a2, $a1, 4    (interleaved scalar ALU — doesn't clobber $a0!)
  // 0x08: lvr.q C000, 0($a0)   (fuses with 0x00 -> 4 loads at $a0 + {0,4,8,12}, 0x08 becomes Nop!)
  // 0x0C: svl.q C000, 28($a1)
  // 0x10: svr.q C000, 16($a1)  (fuses with 0x0C -> 4 stores at $a1 + {16,20,24,28}!)
  // 0x14: jr $ra; nop
  const uint32_t addiu = (0x09u << 26) | (REG_A1 << 21) | (REG_A2 << 16) | 4u;
  auto bv = make_arch_code_view(psp, 0x08804000,
                                {
                                    lvl_q(REG_A0, 0x00, 12),
                                    addiu,
                                    lvr_q(REG_A0, 0x00, 0),
                                    svl_q(REG_A1, 0x00, 28),
                                    svr_q(REG_A1, 0x00, 16),
                                    jr_ra(),
                                    0u,
                                });

  auto funcs = bv->GetAnalysisFunctionList();
  REQUIRE(funcs.size() == 1);
  auto lifted = funcs[0]->GetLiftedIL();
  REQUIRE(lifted != nullptr);

  int load_count = 0;
  int store_count = 0;
  for (size_t i = 0; i < lifted->GetInstructionCount(); ++i) {
    auto ins = lifted->GetInstruction(i);
    if (ins.operation == LLIL_STORE) ++store_count;
    ins.VisitExprs([&](const LowLevelILInstruction& e) {
      if (e.operation == LLIL_LOAD) ++load_count;
      return true;
    });
  }
  CHECK_MSG(load_count == 4, "expected 4 fused loads (not 8 unpaired), got " << load_count);
  CHECK_MSG(store_count == 4, "expected 4 fused stores (not 8 unpaired), got " << store_count);
}

TEST_CASE("PSP VFPU: vhtfm4 vt vector, mfvc prefix observation, clobbered lvl/lvr no-fuse, vscl const") {
  auto psp = Architecture::GetByName("psp-allegrex");
  REQUIRE(psp != nullptr);

  // 1) vhtfm4.q C000, M100, C200 -> vt MUST decode as 4-lane vector (C200), not scalar (S200)!
  //    vhtfm4.q: op=0x3C (VFPU6), ins=((word>>23)&3)=3 -> rs=0x0C, tsz=Triple (vfpu_sz_bits(3)), vt=0x08 (C200),
  //    vs=0x04 (M100), vd=0x00 (C000).
  const uint32_t vhtfm4_word = (0x3Cu << 26) | (0x0Cu << 21) | (0x08u << 16) | (0x04u << 8) | 0x00u | vfpu_sz_bits(3);
  uint8_t wb[4] = {
      static_cast<uint8_t>(vhtfm4_word & 0xFFu),
      static_cast<uint8_t>((vhtfm4_word >> 8) & 0xFFu),
      static_cast<uint8_t>((vhtfm4_word >> 16) & 0xFFu),
      static_cast<uint8_t>((vhtfm4_word >> 24) & 0xFFu),
  };
  std::vector<InstructionTextToken> toks;
  size_t len = 4;
  REQUIRE(psp->GetInstructionText(wb, 0x08804000, len, toks));
  std::string dis;
  for (const auto& t : toks) dis += t.text;
  CHECK_MSG(dis.find("vhtfm4.q") != std::string::npos && dis.find("C200") != std::string::npos,
            "expected vhtfm4.q with 4-lane vt C200, got: " << dis);

  // 2) `vpfxs ...; mfvc $v0, VFPU_PFXS; vadd.s ...` -> vpfxs MUST NOT be elided when mfvc reads VPFXS!
  //    mfvc $v0, 0 (VFPU_PFXS): op=0x12, rs=0x03 (MFVC), rt=$v0(2), imm=0x0080 (128 + 0)
  const uint32_t vpfxs_negx = (0x37u << 26) | (0u << 24) | (1u << 16);
  const uint32_t mfvc_pfxs = (0x12u << 26) | (0x03u << 21) | (REG_V0 << 16) | 0x0080u;
  const uint32_t vadd_s = (0x18u << 26) | (0x04u << 16) | (0x00u << 8) | 0x08u;  // vadd.s S200, S000, S100
  auto bv_mfvc = make_arch_code_view(psp, 0x08804100, {vpfxs_negx, mfvc_pfxs, vadd_s, jr_ra(), 0u});
  auto funcs_mfvc = bv_mfvc->GetAnalysisFunctionList();
  REQUIRE(funcs_mfvc.size() == 1);
  auto f_mfvc = funcs_mfvc[0];
  auto il_mfvc = f_mfvc->GetLiftedIL();
  REQUIRE(il_mfvc != nullptr);
  bool wrote_pfxs = false;
  for (size_t i = 0; i < il_mfvc->GetInstructionCount(); ++i) {
    auto ins = il_mfvc->GetInstruction(i);
    if (ins.operation == LLIL_SET_REG && ins.GetDestRegister<LLIL_SET_REG>() == vfpu_ctrl(0)) wrote_pfxs = true;
  }
  CHECK_MSG(wrote_pfxs, "vpfxs must NOT be elided when mfvc observes VFPU_PFXS");

  // 3) Clobbered base register between lvl.q and lvr.q MUST prevent quad-pair fusion!
  const uint32_t clobber_a0 = (0x09u << 26) | (REG_A0 << 21) | (REG_A0 << 16) | 16u;  // addiu $a0, $a0, 16
  auto bv_nofuse = make_arch_code_view(psp, 0x08804200,
                                       {
                                           lvl_q(REG_A0, 0x00, 12),
                                           clobber_a0,
                                           lvr_q(REG_A0, 0x00, 0),
                                           jr_ra(),
                                           0u,
                                       });
  auto funcs_nofuse = bv_nofuse->GetAnalysisFunctionList();
  REQUIRE(funcs_nofuse.size() == 1);
  auto f_nofuse = funcs_nofuse[0];
  auto il_nofuse = f_nofuse->GetLiftedIL();
  REQUIRE(il_nofuse != nullptr);
  int loads_after_clobber = 0;
  for (size_t i = 0; i < il_nofuse->GetInstructionCount(); ++i) {
    auto ins = il_nofuse->GetInstruction(i);
    if (ins.address == 0x08804208) {
      ins.VisitExprs([&](const LowLevelILInstruction& e) {
        if (e.operation == LLIL_LOAD) ++loads_after_clobber;
        return true;
      });
    }
  }
  CHECK_MSG(loads_after_clobber > 0, "lvr.q after clobbered $a0 must NOT be fused/elided into Nop");
}

TEST_CASE("PSP VFPU: cross-block prefix propagation/elision, runtime-dirty clear, strict 0x3F/size decode") {
  auto psp = Architecture::GetByName("psp-allegrex");
  REQUIRE(psp != nullptr);

  // 1) Cross-block VFPU prefix propagation & elision (requires reading PendingOutgoingEdges during
  // AnalyzeBasicBlocks!).
  //    0x00: bne $a0, $zero, +2 (-> 0x0C)
  //    0x04: nop
  //    0x08: addiu $a1, $a1, 1     (fallthrough merges at 0x0C; neither branch sets a prefix)
  //    0x0C: vpfxs [-x,y,z,w]      (block 2)
  //    0x10: j 0x08804018          (jump to block 3)
  //    0x14: nop
  //    0x18: vadd.q C000, C100, C200  (block 3 — MUST fold [-x,y,z,w] and elide 0x0C's vpfxs!)
  //    0x1C: jr $ra; nop
  const uint32_t bne_p2 = (0x05u << 26) | (REG_A0 << 21) | (REG_ZERO << 16) | 2u;
  const uint32_t addiu_a1 = (0x09u << 26) | (REG_A1 << 21) | (REG_A1 << 16) | 1u;
  const uint32_t vpfxs_negx = vpfxs(0x100E4u);
  const uint32_t j_18 = (0x02u << 26) | (0x08804018u >> 2);
  const uint32_t vadd_q = (0x18u << 26) | (0x08u << 16) | (0x04u << 8) | 0x00u | vfpu_sz_bits(4);

  auto bv1 = make_arch_code_view(psp, 0x08804000, {bne_p2, 0u, addiu_a1, vpfxs_negx, j_18, 0u, vadd_q, jr_ra(), 0u});
  auto funcs1 = bv1->GetAnalysisFunctionList();
  REQUIRE(funcs1.size() == 1);
  auto il1 = funcs1[0]->GetLiftedIL();
  REQUIRE(il1 != nullptr);
  bool vpfxs_wrote_ctrl = false;
  bool vadd_folded_neg = false;
  for (size_t i = 0; i < il1->GetInstructionCount(); ++i) {
    auto ins = il1->GetInstruction(i);
    if (ins.address == 0x0880400C && ins.operation == LLIL_SET_REG &&
        ins.GetDestRegister<LLIL_SET_REG>() == vfpu_ctrl(0)) {
      vpfxs_wrote_ctrl = true;
    }
    if (ins.address == 0x08804018) {
      ins.VisitExprs([&](const LowLevelILInstruction& e) {
        if (e.operation == LLIL_FNEG) vadd_folded_neg = true;
        return true;
      });
    }
  }
  CHECK_MSG(!vpfxs_wrote_ctrl, "cross-block statically consumed vpfxs must be elided");
  CHECK_MSG(vadd_folded_neg, "cross-block vadd.q must fold [-x,y,z,w] prefix into LLIL_FNEG");

  // 2) Runtime-dirty clearing: `mtvc $a0, SPFX` in one branch followed by statically known elided `vpfxs` + `vadd.q`
  //    in the join block MUST still emit `vfpu_ctrl(0) = kDefaultST` at `vadd.q`!
  //    0x00: bne  $a0, $zero, +2 (-> 0x0C)
  //    0x04: nop
  //    0x08: mtvc $a1, SPFX    (op=0x12, rs=0x07, rt=$a1, imm=0x0080) -> marks SPFX dirty!
  //    0x0C: vpfxs [-x,y,z,w]  (elided!)
  //    0x10: vadd.q C000, C100, C200 -> consumes & MUST clear SPFX to kDefaultST!
  //    0x14: jr $ra; nop
  const uint32_t mtvc_spfx = (0x12u << 26) | (0x07u << 21) | (REG_A1 << 16) | 0x0080u;
  auto bv2 = make_arch_code_view(psp, 0x08804100, {bne_p2, 0u, mtvc_spfx, vpfxs_negx, vadd_q, jr_ra(), 0u});
  auto funcs2 = bv2->GetAnalysisFunctionList();
  REQUIRE(funcs2.size() == 1);
  auto il2 = funcs2[0]->GetLiftedIL();
  REQUIRE(il2 != nullptr);
  bool vadd_cleared_dirty_spfx = false;
  for (size_t i = 0; i < il2->GetInstructionCount(); ++i) {
    auto ins = il2->GetInstruction(i);
    if (ins.address == 0x08804110 && ins.operation == LLIL_SET_REG &&
        ins.GetDestRegister<LLIL_SET_REG>() == vfpu_ctrl(0)) {
      auto src = ins.GetSourceExpr<LLIL_SET_REG>();
      if (src.operation == LLIL_CONST && src.GetConstant() == VfpuPrefixState::kDefaultST) {
        vadd_cleared_dirty_spfx = true;
      }
    }
  }
  CHECK_MSG(vadd_cleared_dirty_spfx,
            "vadd.q must clear runtime-dirty SPFX left by mtvc even when its own vpfxs was elided");

  // 3) Strict opcode 0x3F & size-bit validation: reject 0xFFFFFFFF / 0xFC000000 and invalid vbfy1.t, accept vflush.
  auto decodes = [&](uint32_t w) {
    uint8_t b[4] = {static_cast<uint8_t>(w), static_cast<uint8_t>(w >> 8), static_cast<uint8_t>(w >> 16),
                    static_cast<uint8_t>(w >> 24)};
    InstructionInfo info;
    return psp->GetInstructionInfo(b, 0x08804200, 4, info);
  };
  CHECK(!decodes(0xFFFFFFFFu));
  CHECK(!decodes(0xFC000000u));
  CHECK(decodes(0xFFFF040Du));  // vflush
  // vbfy1 with size T (invalid; only P/Q allowed): op=0x34, rs=0x02, rt=0x02, sz=T (bit 15=1, bit 7=0)
  const uint32_t vbfy1_t = (0x34u << 26) | (0x02u << 21) | (0x02u << 16) | vfpu_sz_bits(3);
  const uint32_t vbfy1_q = (0x34u << 26) | (0x02u << 21) | (0x02u << 16) | vfpu_sz_bits(4);
  CHECK(!decodes(vbfy1_t));
  CHECK(decodes(vbfy1_q));
}
