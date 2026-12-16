#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "binaryninjaapi.h"
#include "lowlevelilinstruction.h"
#include "test_harness.hpp"
#include "test_helpers.hpp"
#include "vu/vu_types.hpp"

using namespace BinaryNinja;
using namespace ps2psp::vu;

namespace {

constexpr uint32_t VU_UPPER_NOP = 0x000002FFu;
constexpr uint32_t VU_LOWER_NOP = 0x8000033Cu;

uint32_t f32_bits(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

std::vector<uint8_t> pack_vu_packets(const std::vector<std::pair<uint32_t, uint32_t>>& pkts) {
  // Each pair is {lower, upper}.
  std::vector<uint8_t> out;
  out.reserve(pkts.size() * 8);
  for (auto [lo, hi] : pkts) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((lo >> (i * 8)) & 0xFFu));
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((hi >> (i * 8)) & 0xFFu));
  }
  return out;
}

Ref<BinaryView> make_vu_view(Architecture* vu, uint64_t base, const std::vector<std::pair<uint32_t, uint32_t>>& pkts) {
  std::vector<uint32_t> words;
  words.reserve(pkts.size() * 2);
  for (auto [lo, hi] : pkts) {
    words.push_back(lo);
    words.push_back(hi);
  }
  return ps2psp::test::make_arch_code_view(vu, base, words);
}

// Helper encoders for VU upper/lower words
constexpr uint32_t vu_upper(uint32_t flags_hi, uint32_t dest, uint32_t ft, uint32_t fs, uint32_t fd, uint32_t fn) {
  return (flags_hi << 27) | ((dest & 0xFu) << 21) | ((ft & 0x1Fu) << 16) | ((fs & 0x1Fu) << 11) | ((fd & 0x1Fu) << 6) |
         (fn & 0x3Fu);
}

constexpr uint32_t vu_lower_40(uint32_t dest, uint32_t it, uint32_t is, uint32_t id, uint32_t sub) {
  return (0x40u << 25) | ((dest & 0xFu) << 21) | ((it & 0x1Fu) << 16) | ((is & 0x1Fu) << 11) | ((id & 0x1Fu) << 6) |
         (sub & 0x3Fu);
}

constexpr uint32_t vu_lower_op(uint32_t op, uint32_t dest, uint32_t it, uint32_t is, uint32_t imm11) {
  return ((op & 0x7Fu) << 25) | ((dest & 0xFu) << 21) | ((it & 0x1Fu) << 16) | ((is & 0x1Fu) << 11) | (imm11 & 0x7FFu);
}

}  // namespace

TEST_CASE("ps2-vu architecture registers and decodes basic VLIW packets") {
  auto vu = Architecture::GetByName("ps2-vu");
  REQUIRE(vu != nullptr);
  CHECK(vu->GetRegisterName(vf_reg(1, 0)) == "vf01.x");
  CHECK(vu->GetRegisterName(acc_reg(3)) == "acc.w");
  CHECK(vu->GetRegisterName(vi_reg(15)) == "vi15");
  CHECK(vu->GetRegisterName(VU_REG_DATA_BASE) == "vu_data_base");

  // addi.xyzw vf01, vf02, I  |  loi 2.5
  const uint32_t hi = vu_upper(0x10 /* I-bit */, 0xF, 0, 2, 1, 0x22 /* ADDi */);
  const uint32_t lo = f32_bits(2.5f);
  auto bytes = pack_vu_packets({{lo, hi}});
  size_t len = bytes.size();
  std::vector<InstructionTextToken> toks;
  REQUIRE(vu->GetInstructionText(bytes.data(), 0, len, toks));
  CHECK(len == 8);
  std::string text;
  for (const auto& t : toks) text += t.text;
  CHECK(text.find("addi.xyzw vf01, vf02, I") != std::string::npos);
  CHECK(text.find("loi 2.5") != std::string::npos);
}

TEST_CASE("ps2-vu ADDi[I] | LOI reads OLD I before committing new I") {
  auto vu = Architecture::GetByName("ps2-vu");
  REQUIRE(vu != nullptr);
  // Packet 0: addi.x vf01, vf02, I [I] | loi 3.0f
  // Packet 1: nop [E] | nop
  // Packet 2: nop | nop  (E delay slot)
  const uint32_t p0_hi = vu_upper(0x10 /* I */, 0x8 /* .x */, 0, 2, 1, 0x22 /* ADDi */);
  const uint32_t p0_lo = f32_bits(3.0f);
  const uint32_t p1_hi = (1u << 30) | VU_UPPER_NOP;
  auto bv = make_vu_view(vu, 0x0, {{p0_lo, p0_hi}, {VU_LOWER_NOP, p1_hi}, {VU_LOWER_NOP, VU_UPPER_NOP}});

  auto funcs = bv->GetAnalysisFunctionList();
  REQUIRE(funcs.size() == 1);
  auto lifted = funcs[0]->GetLiftedIL();
  REQUIRE(lifted != nullptr);

  // Verify ADDi reads OLD VU_REG_I (directly into vf01.x or staged) BEFORE LOI writes VU_REG_I = 3.0f.
  int read_i_idx = -1;
  int write_vf1_idx = -1;
  int write_i_idx = -1;
  int ret_idx = -1;
  for (size_t i = 0; i < lifted->GetInstructionCount(); ++i) {
    auto ins = lifted->GetInstruction(i);
    if (ins.operation == LLIL_SET_REG) {
      const uint32_t dst = ins.GetDestRegister<LLIL_SET_REG>();
      if (read_i_idx < 0) {
        ins.VisitExprs([&](const LowLevelILInstruction& e) {
          if (e.operation == LLIL_REG && e.GetSourceRegister<LLIL_REG>() == VU_REG_I) {
            read_i_idx = static_cast<int>(i);
          }
          return true;
        });
      }
      if (dst == vf_reg(1, 0)) {
        write_vf1_idx = static_cast<int>(i);
      } else if (dst == VU_REG_I) {
        write_i_idx = static_cast<int>(i);
      }
    } else if (ins.operation == LLIL_RET) {
      ret_idx = static_cast<int>(i);
    }
  }
  CHECK_MSG(read_i_idx >= 0, "expected ADDi to read old I");
  CHECK_MSG(write_vf1_idx >= read_i_idx, "expected vf01.x write at or after reading old I");
  CHECK_MSG(write_i_idx > read_i_idx, "expected LOI write to I strictly after reading old I");
  CHECK_MSG(ret_idx > write_i_idx, "expected E-bit delay return");
}

TEST_CASE("ps2-vu WAW priority: Upper > Lower in full register units, Lower VI post-inc still runs") {
  auto vu = Architecture::GetByName("ps2-vu");
  REQUIRE(vu != nullptr);
  // Packet 0: add.x vf01, vf02, vf03 | lqi.xyzw vf01, (vi02++)
  // Upper writes vf01.x, Lower tries to write vf01.xyzw AND increments vi02.
  // Hardware WAW rule: Lower's ENTIRE vf01 write (even y,z,w!) is discarded, while vi02++ STILL commits!
  const uint32_t p0_hi = vu_upper(0, 0x8 /* .x */, 3, 2, 1, 0x28 /* ADD */);
  // LQI: op=0x40, code=0x34 -> id=0x0D (13), sub=0x3C (0x0D<<2 | 0 = 0x34)
  const uint32_t p0_lo = vu_lower_40(0xF /* .xyzw */, 1 /* vf01 */, 2 /* vi02 */, 0x0D, 0x3C);
  const uint32_t p1_hi = (1u << 30) | VU_UPPER_NOP;
  auto bv = make_vu_view(vu, 0x0, {{p0_lo, p0_hi}, {VU_LOWER_NOP, p1_hi}, {VU_LOWER_NOP, VU_UPPER_NOP}});

  auto funcs = bv->GetAnalysisFunctionList();
  REQUIRE(funcs.size() == 1);
  auto lifted = funcs[0]->GetLiftedIL();
  REQUIRE(lifted != nullptr);

  bool wrote_vf1_x = false;
  bool wrote_vf1_yzw = false;
  bool wrote_vi2 = false;
  for (size_t i = 0; i < lifted->GetInstructionCount(); ++i) {
    auto ins = lifted->GetInstruction(i);
    if (ins.operation == LLIL_SET_REG) {
      const uint32_t dst = ins.GetDestRegister<LLIL_SET_REG>();
      if (dst == vf_reg(1, 0)) wrote_vf1_x = true;
      if (dst == vf_reg(1, 1) || dst == vf_reg(1, 2) || dst == vf_reg(1, 3)) wrote_vf1_yzw = true;
      if (dst == vi_reg(2)) wrote_vi2 = true;
    }
  }
  CHECK(wrote_vf1_x);
  CHECK_MSG(!wrote_vf1_yzw, "WAW full-register rule must discard Lower's vf01.yzw writes too");
  CHECK_MSG(wrote_vi2, "LQI post-increment of vi02 must still execute despite WAW");
}

TEST_CASE("ps2-vu E-bit executes 1 delay-slot packet before halt and stops CFG") {
  auto vu = Architecture::GetByName("ps2-vu");
  REQUIRE(vu != nullptr);
  // Packet 0 (0x00): nop [E] | nop
  // Packet 1 (0x08): nop     | xgkick vi05   (delay slot — MUST execute before return!)
  // Packet 2 (0x10): add.x vf09, vf01, vf02 | nop (unreachable past E-bit halt!)
  const uint32_t p0_hi = (1u << 30) | VU_UPPER_NOP;
  // XGKICK: op=0x40, code=0x6C -> id=0x1B, sub=0x3C
  const uint32_t p1_lo = vu_lower_40(0, 0, 5 /* vi05 */, 0x1B, 0x3C);
  const uint32_t p2_hi = vu_upper(0, 0x8, 2, 1, 9, 0x28);
  auto bv = make_vu_view(vu, 0x0, {{VU_LOWER_NOP, p0_hi}, {p1_lo, VU_UPPER_NOP}, {VU_LOWER_NOP, p2_hi}});

  auto funcs = bv->GetAnalysisFunctionList();
  REQUIRE(funcs.size() == 1);
  auto blocks = funcs[0]->GetBasicBlocks();
  REQUIRE(blocks.size() == 1);
  CHECK(blocks[0]->GetStart() == 0x0);
  CHECK(blocks[0]->GetEnd() == 0x10);  // Stops right after delay slot at 0x08!

  auto llil = funcs[0]->GetLowLevelIL();
  REQUIRE(llil != nullptr);
  int xgkick_idx = -1;
  int ret_idx = -1;
  for (size_t i = 0; i < llil->GetInstructionCount(); ++i) {
    auto ins = llil->GetInstruction(i);
    if (ins.operation == LLIL_INTRINSIC && ins.GetIntrinsic<LLIL_INTRINSIC>() == VU_INTRIN_XGKICK) {
      xgkick_idx = static_cast<int>(i);
    }
    if (ins.operation == LLIL_RET) ret_idx = static_cast<int>(i);
  }
  CHECK_MSG(xgkick_idx >= 0, "delay-slot xgkick must be lifted (llil count=" << llil->GetInstructionCount() << ")");
  CHECK_MSG(ret_idx > xgkick_idx,
            "return must follow delay-slot xgkick (ret_idx=" << ret_idx << ", xgkick_idx=" << xgkick_idx << ")");
}

TEST_CASE("ps2-vu VI_BACKUP 1-cycle stale-read branch hazard annotates and lifts pre-write value") {
  auto vu = Architecture::GetByName("ps2-vu");
  REQUIRE(vu != nullptr);
  // 0x00: nop | iaddi vi01, vi01, -1   (triggers VI_BACKUP on vi01!)
  // 0x08: nop | ibgtz vi01, 0x00       (reads STALE pre-decrement vi01!)
  // 0x10: nop | nop                    (branch delay slot)
  // 0x18: nop [E] | nop
  // 0x20: nop | nop
  const uint32_t iaddi_vi1_m1 = vu_lower_40(0, 1 /* it=vi01 */, 1 /* is=vi01 */, 0x1F /* -1 */, 0x32 /* IADDI */);
  // ibgtz: op=0x2D, is=1, target=0x00 from addr=0x08 -> simm11 = (0 - 16)/8 = -2 = 0x7FE
  const uint32_t ibgtz_loop = vu_lower_op(0x2D, 0, 0, 1 /* is=vi01 */, 0x7FEu);
  const uint32_t e_nop = (1u << 30) | VU_UPPER_NOP;
  auto bv = make_vu_view(vu, 0x0,
                         {{iaddi_vi1_m1, VU_UPPER_NOP},
                          {ibgtz_loop, VU_UPPER_NOP},
                          {VU_LOWER_NOP, VU_UPPER_NOP},
                          {VU_LOWER_NOP, e_nop},
                          {VU_LOWER_NOP, VU_UPPER_NOP}});

  auto funcs = bv->GetAnalysisFunctionList();
  REQUIRE(funcs.size() == 1);

  // Verify contextual disassembly annotates `; [stale vi01]` at 0x08.
  Ref<DisassemblySettings> settings = new DisassemblySettings();
  auto lines = funcs[0]->GetBasicBlocks()[0]->GetDisassemblyText(settings);
  bool found_stale_note = false;
  for (const auto& line : lines) {
    if (line.addr == 0x08) {
      std::string s;
      for (const auto& t : line.tokens) s += t.text;
      if (s.find("[stale vi01]") != std::string::npos) found_stale_note = true;
    }
  }
  CHECK_MSG(found_stale_note, "expected contextual disassembly to annotate [stale vi01] at 0x08");

  // Verify lifted IL saves vi01 into temp(22) BEFORE iaddi writes vi01, and branch condition reads temp(22)!
  auto lifted = funcs[0]->GetLiftedIL();
  REQUIRE(lifted != nullptr);
  int save_idx = -1;
  int dec_idx = -1;
  int use_idx = -1;
  for (size_t i = 0; i < lifted->GetInstructionCount(); ++i) {
    auto ins = lifted->GetInstruction(i);
    if (ins.operation == LLIL_SET_REG) {
      const uint32_t dst = ins.GetDestRegister<LLIL_SET_REG>();
      if (dst == LLIL_TEMP(22))
        save_idx = static_cast<int>(i);
      else if (dst == vi_reg(1))
        dec_idx = static_cast<int>(i);
      else if (dst == LLIL_TEMP(20)) {
        ins.VisitExprs([&](const LowLevelILInstruction& e) {
          if (e.operation == LLIL_REG && e.GetSourceRegister<LLIL_REG>() == LLIL_TEMP(22)) {
            use_idx = static_cast<int>(i);
          }
          return true;
        });
      }
    }
  }
  CHECK(save_idx >= 0);
  CHECK(dec_idx > save_idx);
  CHECK_MSG(use_idx > dec_idx, "expected ibgtz condition to compare saved pre-write temp(22)");
}

TEST_CASE("ps2-vu MAC/Status/CLIP flags, vf00 flag update, ISW 32-bit zeroing, and EFU") {
  auto vu = Architecture::GetByName("ps2-vu");
  REQUIRE(vu != nullptr);
  // 0x00: sub.xyzw vf00, vf01, vf02 | fmand vi03, vi04  (vf00 dest STILL updates MAC!)
  // 0x08: clipw.xyz vf01, vf02.w    | fcor vi01, 0x3ffff
  // 0x10: nop                       | fsset 0xfff       (sticky [11:6] only!)
  // 0x18: nop                       | isw.x vi05, 0(vi06)
  // 0x20: nop                       | eleng P, vf07
  // 0x28: nop [E]                   | mfp.x vf08, P
  // 0x30: nop                       | nop
  const uint32_t sub_vf0 = vu_upper(0, 0xF, 2, 1, 0 /* vf00 */, 0x2C /* SUB */);
  const uint32_t fmand = vu_lower_op(0x1A, 0, 3 /* it=vi03 */, 4 /* is=vi04 */, 0);
  // CLIPw: fn=0x3F (code=0x1F -> fd=7, fn=0x3F)
  const uint32_t clipw = vu_upper(0, 0xE, 2, 1, 7, 0x3F);
  const uint32_t fcor = (0x13u << 25) | 0x3FFFFu;
  const uint32_t fsset = (0x15u << 25) | (1u << 21) | 0x7FFu;  // 0xFFF
  const uint32_t isw = vu_lower_op(0x05, 0x8 /* .x */, 5 /* it=vi05 */, 6 /* is=vi06 */, 0);
  // ELENG: code=0x72 -> id=0x1C, sub=0x3E
  const uint32_t eleng = vu_lower_40(0, 0, 7 /* vf07 */, 0x1C, 0x3E);
  // MFP: code=0x64 -> id=0x19, sub=0x3C
  const uint32_t mfp = vu_lower_40(0x8 /* .x */, 8 /* vf08 */, 0, 0x19, 0x3C);
  const uint32_t e_nop = (1u << 30) | VU_UPPER_NOP;

  auto bv = make_vu_view(vu, 0x0,
                         {{fmand, sub_vf0},
                          {fcor, clipw},
                          {fsset, VU_UPPER_NOP},
                          {isw, VU_UPPER_NOP},
                          {eleng, VU_UPPER_NOP},
                          {mfp, e_nop},
                          {VU_LOWER_NOP, VU_UPPER_NOP}});

  auto funcs = bv->GetAnalysisFunctionList();
  REQUIRE(funcs.size() == 1);
  auto lifted = funcs[0]->GetLiftedIL();
  REQUIRE(lifted != nullptr);

  bool has_mac_update = false;
  bool wrote_vf0 = false;
  bool has_clipw = false;
  bool fcor_wrote_vi1 = false;
  bool isw_4byte_store = false;
  bool has_fsqrt_for_eleng = false;
  bool wrote_vf8_x = false;

  for (size_t i = 0; i < lifted->GetInstructionCount(); ++i) {
    auto ins = lifted->GetInstruction(i);
    if (ins.operation == LLIL_INTRINSIC) {
      if (ins.GetIntrinsic<LLIL_INTRINSIC>() == VU_INTRIN_UPDATE_MAC) has_mac_update = true;
      if (ins.GetIntrinsic<LLIL_INTRINSIC>() == VU_INTRIN_CLIPW) has_clipw = true;
    } else if (ins.operation == LLIL_SET_REG) {
      const uint32_t dst = ins.GetDestRegister<LLIL_SET_REG>();
      if (dst >= vf_reg(0, 0) && dst <= vf_reg(0, 3)) wrote_vf0 = true;
      if (dst == vi_reg(1)) fcor_wrote_vi1 = true;
      if (dst == vf_reg(8, 0)) wrote_vf8_x = true;
      ins.VisitExprs([&](const LowLevelILInstruction& e) {
        if (e.operation == LLIL_FSQRT) has_fsqrt_for_eleng = true;
        return true;
      });
    } else if (ins.operation == LLIL_STORE && ins.size == 4) {
      isw_4byte_store = true;
    }
  }

  CHECK_MSG(has_mac_update, "sub vf00 must STILL emit MAC flag update when function uses MAC");
  CHECK_MSG(!wrote_vf0, "vf00 must remain hardwired read-only");
  CHECK(has_clipw);
  CHECK_MSG(fcor_wrote_vi1, "fcor must write hardcoded vi01");
  CHECK_MSG(isw_4byte_store, "isw must perform 4-byte zero-extended store");
  CHECK(has_fsqrt_for_eleng);
  CHECK(wrote_vf8_x);
}

TEST_CASE("ps2-vu: temp-free ILW HLIL, VI_BACKUP reset across BAL, and VU0 4KiB wrap") {
  auto vu = Architecture::GetByName("ps2-vu");
  REQUIRE(vu != nullptr);

  // 1) `nop | ilw.x vi01, 0(vi00)` + `nop | iaddiu vi02, vi01, 5` + `nop [E] | isw.x vi02, 1(vi00)`
  //    Direct emission must NOT leak `temp8` into HLIL!
  const uint32_t ilw_v1 = vu_lower_op(0x04, 0x8 /* .x */, 1 /* vi01 */, 0 /* vi00 */, 0);
  const uint32_t iaddiu_v2 = (0x08u << 25) | (1u << 11) | (2u << 16) | 5u;  // iaddiu vi02, vi01, 5
  const uint32_t isw_v2 = vu_lower_op(0x05, 0x8 /* .x */, 2 /* vi02 */, 0 /* vi00 */, 1);
  const uint32_t e_nop = (1u << 30) | VU_UPPER_NOP;

  auto bv1 = make_vu_view(
      vu, 0x0, {{ilw_v1, VU_UPPER_NOP}, {iaddiu_v2, VU_UPPER_NOP}, {isw_v2, e_nop}, {VU_LOWER_NOP, VU_UPPER_NOP}});
  auto f1 = bv1->GetAnalysisFunction(bv1->GetDefaultPlatform(), 0x0);
  REQUIRE(f1 != nullptr);
  const std::string hlil1 = ps2psp::test::dump_hlil(f1);
  CHECK_MSG(hlil1.find("temp") == std::string::npos, "VU HLIL must not leak staging temp vars:\n" << hlil1);

  // 2) `BAL vi15, +3` followed by `iaddi vi01, vi01, -1` in BAL delay slot, then `ibne vi01, vi00, +1`:
  //    MUST NOT falsely flag [stale vi01] across a call boundary!
  //    0x00: bal vi15, +3 (target = 0x08 + 24 = 0x20)
  //    0x08: iaddi vi01, vi01, -1 (BAL delay slot!)
  //    0x10: ibne vi01, vi00, +1 -> 0x20
  //    0x18: nop | nop (delay slot of ibne)
  //    0x20: [E] nop | nop (callee / target)
  //    0x28: nop | nop
  const uint32_t bal_20 = (0x21u << 25) | (15u << 16) | 3u;
  const uint32_t iaddi_m1 = vu_lower_40(0, 1, 1, 0x1F, 0x32);  // iaddi vi01, vi01, -1
  const uint32_t ibne_20 = (0x29u << 25) | (0u << 16) | (1u << 11) | 1u;
  auto bv2 = make_vu_view(vu, 0x0,
                          {
                              {bal_20, VU_UPPER_NOP},
                              {iaddi_m1, VU_UPPER_NOP},
                              {ibne_20, VU_UPPER_NOP},
                              {VU_LOWER_NOP, VU_UPPER_NOP},
                              {VU_LOWER_NOP, e_nop},
                              {VU_LOWER_NOP, VU_UPPER_NOP},
                          });
  auto f2 = bv2->GetAnalysisFunction(bv2->GetDefaultPlatform(), 0x0);
  REQUIRE(f2 != nullptr);
  auto lifted2 = f2->GetLiftedIL();
  REQUIRE(lifted2 != nullptr);
  bool saw_false_vi_backup = false;
  for (size_t i = 0; i < lifted2->GetInstructionCount(); ++i) {
    auto ins = lifted2->GetInstruction(i);
    if (ins.operation == LLIL_SET_REG && ins.GetDestRegister<LLIL_SET_REG>() == LLIL_TEMP(22)) {
      saw_false_vi_backup = true;
    }
  }
  CHECK_MSG(!saw_false_vi_backup, "BAL delay-slot vi write must NOT trigger false VI_BACKUP across call return");

  // 3) Non-zero VMA BAL link index wraps within 16 KiB micro-memory ((fallthrough & 0x3FFF) >> 3).
  auto bv3 = make_vu_view(vu, 0x11008000,
                          {
                              {bal_20, VU_UPPER_NOP},
                              {VU_LOWER_NOP, VU_UPPER_NOP},
                              {VU_LOWER_NOP, e_nop},
                              {VU_LOWER_NOP, VU_UPPER_NOP},
                              {VU_LOWER_NOP, e_nop},
                              {VU_LOWER_NOP, VU_UPPER_NOP},
                          });
  auto f3 = bv3->GetAnalysisFunction(bv3->GetDefaultPlatform(), 0x11008000);
  REQUIRE(f3 != nullptr);
  auto lifted3 = f3->GetLiftedIL();
  REQUIRE(lifted3 != nullptr);
  bool saw_wrapped_link = false;
  for (size_t i = 0; i < lifted3->GetInstructionCount(); ++i) {
    auto ins = lifted3->GetInstruction(i);
    if (ins.operation == LLIL_SET_REG && ins.GetDestRegister<LLIL_SET_REG>() == vi_reg(15)) {
      auto src = ins.GetSourceExpr<LLIL_SET_REG>();
      if (src.operation == LLIL_CONST && src.GetConstant() == 2u) saw_wrapped_link = true;
    }
  }
  CHECK_MSG(saw_wrapped_link, "BAL at 0x11008000 must write wrapped link index 2 (not 0x1002)");
}

TEST_CASE("ps2-vu: clean branch HLIL without temp20, VU0 4KiB wrap at VMA 0, SQRT FloatAbs, shared delay slot") {
  auto vu = Architecture::GetByName("ps2-vu");
  auto vu0_plat = Platform::GetByName("ps2-vu0");
  REQUIRE(vu != nullptr && vu0_plat != nullptr);
  const uint32_t e_nop = (1u << 30) | VU_UPPER_NOP;

  // 1) Non-clobbering delay slot (`add.x vf01, vf02, vf03 | nop`) after `ibne vi01, vi00, +1` emits ZERO temp20!
  const uint32_t ibne_p1 = (0x29u << 25) | (0u << 16) | (1u << 11) | 1u;  // target = 0x08 + 8 = 0x10
  const uint32_t add_x_123 = (0x8u << 21) | (3u << 16) | (2u << 11) | (1u << 6) | 0x28u;
  auto bv1 = make_vu_view(vu, 0x0,
                          {
                              {ibne_p1, VU_UPPER_NOP},
                              {VU_LOWER_NOP, add_x_123},
                              {VU_LOWER_NOP, e_nop},
                              {VU_LOWER_NOP, VU_UPPER_NOP},
                          });
  auto f1 = bv1->GetAnalysisFunction(bv1->GetDefaultPlatform(), 0x0);
  REQUIRE(f1 != nullptr);
  auto lifted1 = f1->GetLiftedIL();
  REQUIRE(lifted1 != nullptr);
  bool saw_temp20 = false;
  for (size_t i = 0; i < lifted1->GetInstructionCount(); ++i) {
    auto ins = lifted1->GetInstruction(i);
    if (ins.operation == LLIL_SET_REG && ins.GetDestRegister<LLIL_SET_REG>() == LLIL_TEMP(20)) saw_temp20 = true;
  }
  CHECK_MSG(!saw_temp20, "non-clobbering VU delay slot must not emit kTempBranchCond (temp20)");
  const std::string hlil1 = ps2psp::test::dump_hlil(f1);
  CHECK_MSG(hlil1.find("temp") == std::string::npos, "VU branch HLIL must not leak temp20:\n" << hlil1);

  // 2) VU0 platform at VMA 0x0 uses 4 KiB (0x0FFF) memory wrap AND SQRT wraps source in FloatAbs!
  //    sqrt Q, vf01.x: op=0x40, ftf=0, it=1, id=0x0E (0x39>>2), sub=0x3D (0x3C | 1)
  const uint32_t lq_v1 = vu_lower_op(0x00, 0xFu, 1, 1, 0);
  const uint32_t sqrt_q = vu_lower_40(0, 1, 0, 0x0Eu, 0x3Du);
  std::vector<uint32_t> vu0_words = {lq_v1, VU_UPPER_NOP, sqrt_q, e_nop, VU_LOWER_NOP, VU_UPPER_NOP};
  auto bv2 = ps2psp::test::make_code_view(vu0_plat, 0x0, vu0_words);
  auto f2 = bv2->GetAnalysisFunction(vu0_plat, 0x0);
  REQUIRE(f2 != nullptr);
  auto lifted2 = f2->GetLiftedIL();
  REQUIRE(lifted2 != nullptr);
  bool saw_vu0_mask = false;
  bool saw_sqrt_abs = false;
  for (size_t i = 0; i < lifted2->GetInstructionCount(); ++i) {
    auto ins = lifted2->GetInstruction(i);
    ins.VisitExprs([&](const LowLevelILInstruction& e) {
      if (e.operation == LLIL_AND) {
        auto rhs = e.GetRightExpr<LLIL_AND>();
        if (rhs.operation == LLIL_CONST && rhs.GetConstant() == 0x0FFFu) saw_vu0_mask = true;
      }
      if (e.operation == LLIL_FSQRT && e.GetSourceExpr<LLIL_FSQRT>().operation == LLIL_FABS) {
        saw_sqrt_abs = true;
      }
      return true;
    });
  }
  CHECK_MSG(saw_vu0_mask, "ps2-vu0 at VMA 0 must wrap VU data memory with 0x0FFF (4 KiB)");
  CHECK_MSG(saw_sqrt_abs, "VU SQRT must wrap source lane in FloatAbs");

  // 3) Shared delay slot: target 0x18 is BOTH a standalone branch target AND the delay slot of branch at 0x10!
  //    0x00: ibeq vi01, vi00, +2 (-> 0x18)    ; pushes 0x18 BEFORE 0x10!
  //    0x08: nop | nop
  //    0x10: b +1 (-> 0x20)                   ; its delay slot is 0x18 (already in instrBlocks!)
  //    0x18: nop | iaddiu vi02, vi00, 9       ; shared delay slot!
  //    0x20: [E] nop | nop
  //    0x28: nop | nop
  const uint32_t ibeq_18 = (0x28u << 25) | (0u << 16) | (1u << 11) | 2u;  // 0x08 + 16 = 0x18
  const uint32_t b_20 = (0x20u << 25) | 1u;                               // 0x18 + 8 = 0x20
  const uint32_t iaddiu_v2_9 = (0x08u << 25) | (2u << 16) | 9u;
  auto bv3 = make_vu_view(vu, 0x0,
                          {
                              {ibeq_18, VU_UPPER_NOP},
                              {VU_LOWER_NOP, VU_UPPER_NOP},
                              {b_20, VU_UPPER_NOP},
                              {iaddiu_v2_9, VU_UPPER_NOP},
                              {VU_LOWER_NOP, e_nop},
                              {VU_LOWER_NOP, VU_UPPER_NOP},
                          });
  auto f3 = bv3->GetAnalysisFunction(bv3->GetDefaultPlatform(), 0x0);
  REQUIRE(f3 != nullptr);
  bool blk10_includes_delay = false;
  for (const auto& bb : f3->GetBasicBlocks()) {
    if (bb->GetStart() == 0x10 && bb->GetEnd() == 0x20) blk10_includes_delay = true;
  }
  CHECK_MSG(blk10_includes_delay, "branch block at 0x10 must include shared delay slot 0x18 (end == 0x20)");
}

TEST_CASE(
    "ps2-vu: [E]-halting pure register-output kernel preserves matrix math via __vu_out instead of empty return") {
  auto vu1_plat = Platform::GetByName("ps2-vu1");
  REQUIRE(vu1_plat != nullptr);
  const uint32_t e_nop = (1u << 30) | VU_UPPER_NOP;

  // Classic VU matrix-vector transform kernel (like commercial VU1 skinning/transform subroutines):
  //   0x00: mulax.xyzw  ACC, vf05, vf01.x | nop
  //   0x08: madday.xyzw ACC, vf06, vf01.y | nop
  //   0x10: maddaz.xyzw ACC, vf07, vf01.z | nop
  //   0x18: [E] maddw.xyzw vf04, vf08, vf01.w | nop
  //   0x20: nop | nop
  // Upper encoding:
  //   SPECIAL2 (fn 0x3C..0x3F): sp2 = ((w >> 4) & 0x7C) | (w & 3)
  //   mulax:  sp2=0x18 -> (6<<6)|0x3C, dest=0xF, ft=1, fs=5
  //   madday: sp2=0x09 -> (2<<6)|0x3D, dest=0xF, ft=1, fs=6
  //   maddaz: sp2=0x0A -> (2<<6)|0x3E, dest=0xF, ft=1, fs=7
  //   SPECIAL1: maddw fn=0x0B, dest=0xF, ft=1, fs=8, fd=4
  const uint32_t mulax = (0xFu << 21) | (1u << 16) | (5u << 11) | (6u << 6) | 0x3Cu;
  const uint32_t madday = (0xFu << 21) | (1u << 16) | (6u << 11) | (2u << 6) | 0x3Du;
  const uint32_t maddaz = (0xFu << 21) | (1u << 16) | (7u << 11) | (2u << 6) | 0x3Eu;
  const uint32_t maddw_e = (1u << 30) | (0xFu << 21) | (1u << 16) | (8u << 11) | (4u << 6) | 0x0Bu;

  auto bv = ps2psp::test::make_code_view(vu1_plat, 0x0,
                                         {VU_LOWER_NOP, mulax, VU_LOWER_NOP, madday, VU_LOWER_NOP, maddaz, VU_LOWER_NOP,
                                          maddw_e, VU_LOWER_NOP, VU_UPPER_NOP});
  auto fn = bv->GetAnalysisFunction(vu1_plat, 0x0);
  REQUIRE(fn != nullptr);
  const std::string hlil = ps2psp::test::dump_hlil(fn);
  CHECK_MSG(hlil.find("__vu_out4(") != std::string::npos, "expected __vu_out4 sink in register-output VU kernel:\n"
                                                              << hlil);
  CHECK_MSG(hlil.find(" * ") != std::string::npos && hlil.find(" + ") != std::string::npos,
            "expected matrix multiply arithmetic preserved in HLIL:\n"
                << hlil);
  CHECK_MSG(hlil.find("ACC") == std::string::npos, "ACC should fold cleanly into matrix multiply expression:\n"
                                                       << hlil);
  (void) e_nop;
}
