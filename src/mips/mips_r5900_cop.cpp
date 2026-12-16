#include <string>

#include "lowlevelilinstruction.h"
#include "mips/mips_context.hpp"
#include "mips/mips_types.hpp"
#include "util.hpp"

using namespace BinaryNinja;

namespace ps2psp::mips {

namespace {

constexpr uint64_t branch_target(uint64_t addr, int32_t simm) {
  return static_cast<uint64_t>(static_cast<int64_t>(addr) + 4 + (static_cast<int64_t>(simm) << 2));
}

std::string dest_suffix(uint8_t mask) {
  std::string s = ".";
  if (mask & 8u) s += 'x';
  if (mask & 4u) s += 'y';
  if (mask & 2u) s += 'z';
  if (mask & 1u) s += 'w';
  return (s.size() > 1) ? s : "";
}

char lane_char(uint8_t l) {
  static constexpr char kL[4] = {'x', 'y', 'z', 'w'};
  return kL[l & 3u];
}

const char* vu0_ctrl_name(uint8_t idx) {
  if (idx < 16) {
    static constexpr const char* kVi[16] = {
        "$vi0", "$vi1", "$vi2",  "$vi3",  "$vi4",  "$vi5",  "$vi6",  "$vi7",
        "$vi8", "$vi9", "$vi10", "$vi11", "$vi12", "$vi13", "$vi14", "$vi15",
    };
    return kVi[idx];
  }
  switch (idx) {
    case 16:
      return "$vstatus";
    case 17:
      return "$vmac";
    case 18:
      return "$vclip";
    case 20:
      return "$vr";
    case 21:
      return "$vi_imm";
    case 22:
      return "$vq";
    case 26:
      return "$vtpc";
    case 27:
      return "$vcmsar0";
    case 28:
      return "$vfbrst";
    case 29:
      return "$vvpu_stat";
    case 31:
      return "$vcmsar1";
    default:
      return "$vcr_unk";
  }
}

uint32_t vu0_ctrl_reg(uint8_t idx) {
  if (idx < 16) return vi_reg(idx);
  switch (idx) {
    case 16:
      return REG_VSTATUS;
    case 17:
      return REG_VMAC;
    case 18:
      return REG_VCLIP;
    case 20:
      return REG_VR;
    case 21:
      return REG_V_I;
    case 22:
      return REG_VQ;
    case 26:
      return REG_VTPC;
    case 27:
      return REG_VCMSAR0;
    case 28:
      return REG_VFBRST;
    case 29:
      return REG_VVPU_STAT;
    case 31:
      return REG_VCMSAR1;
    default:
      return UINT32_MAX;
  }
}

void emit_mnem_pad(std::vector<InstructionTextToken>& t, const std::string& mnem) {
  t.emplace_back(InstructionToken, mnem);
  size_t sp = (mnem.size() < 12) ? (12 - mnem.size()) : 1;
  t.emplace_back(TextToken, std::string(sp, ' '));
}

void emit_sep(std::vector<InstructionTextToken>& t) { t.emplace_back(OperandSeparatorToken, ", "); }
void emit_gpr(std::vector<InstructionTextToken>& t, uint8_t r) { t.emplace_back(RegisterToken, gpr_name(r)); }
void emit_vf(std::vector<InstructionTextToken>& t, uint8_t v) {
  t.emplace_back(RegisterToken, "$vf" + std::to_string(v & 31u));
}
void emit_vf_field(std::vector<InstructionTextToken>& t, uint8_t v, uint8_t f) {
  t.emplace_back(RegisterToken, "$vf" + std::to_string(v & 31u) + "." + lane_char(f));
}
void emit_vi(std::vector<InstructionTextToken>& t, uint8_t v) {
  t.emplace_back(RegisterToken, "$vi" + std::to_string(v & 15u));
}

// LLIL helpers for R5900 128-bit split GPRs and VU0 lane-split registers
ExprId read_gpr64(LowLevelILFunction& il, uint8_t r) { return (r == REG_ZERO) ? il.Const(8, 0) : il.Register(8, r); }

ExprId read_gpr32(LowLevelILFunction& il, uint8_t r) {
  return (r == REG_ZERO) ? il.Const(4, 0) : il.LowPart(4, il.Register(8, r));
}

ExprId read_gpr_hi64(LowLevelILFunction& il, uint8_t r) {
  return (r == REG_ZERO) ? il.Const(8, 0) : il.Register(8, gpr_hi(r));
}

ExprId read_qword(LowLevelILFunction& il, uint8_t r, uint32_t tmp_base) {
  if (r == REG_ZERO) return il.Const(16, 0);
  // Temp-buffer halves so BN binds multi-register incoming quadword params cleanly!
  il.AddInstruction(il.SetRegister(8, LLIL_TEMP(tmp_base), il.Register(8, r)));
  il.AddInstruction(il.SetRegister(8, LLIL_TEMP(tmp_base + 1), il.Register(8, gpr_hi(r))));
  return il.RegisterSplit(8, LLIL_TEMP(tmp_base + 1), LLIL_TEMP(tmp_base));
}

void write_qword_from_temp(LowLevelILFunction& il, uint8_t r, uint32_t temp16) {
  if (r == REG_ZERO) return;
  il.AddInstruction(il.SetRegisterSplit(8, gpr_hi(r), r, il.Register(16, temp16)));
}

void emit_mmi_binary(LowLevelILFunction& il, uint32_t intrin, uint8_t rd, uint8_t rs, uint8_t rt) {
  if (rd == REG_ZERO) {
    il.AddInstruction(il.Nop());
    return;
  }
  ExprId a = read_qword(il, rs, 0);
  ExprId b = read_qword(il, rt, 2);
  il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(LLIL_TEMP(4))}, intrin, {a, b}));
  write_qword_from_temp(il, rd, LLIL_TEMP(4));
}

void emit_mmi_unary(LowLevelILFunction& il, uint32_t intrin, uint8_t rd, uint8_t rt) {
  if (rd == REG_ZERO) {
    il.AddInstruction(il.Nop());
    return;
  }
  ExprId a = read_qword(il, rt, 0);
  il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(LLIL_TEMP(2))}, intrin, {a}));
  write_qword_from_temp(il, rd, LLIL_TEMP(2));
}

void emit_mmi_shift_imm(LowLevelILFunction& il, uint32_t intrin, uint8_t rd, uint8_t rt, uint8_t sa) {
  if (rd == REG_ZERO) {
    il.AddInstruction(il.Nop());
    return;
  }
  ExprId a = read_qword(il, rt, 0);
  il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(LLIL_TEMP(2))}, intrin, {a, il.Const(4, sa)}));
  write_qword_from_temp(il, rd, LLIL_TEMP(2));
}

void emit_mmi_mul_acc(LowLevelILFunction& il, uint32_t intrin, uint8_t rd, uint8_t rs, uint8_t rt, bool reads_acc) {
  ExprId a = read_qword(il, rs, 0);
  ExprId b = read_qword(il, rt, 2);
  std::vector<ExprId> params = {a, b};
  if (reads_acc) {
    params.push_back(il.RegisterSplit(8, REG_LO1, REG_LO));
    params.push_back(il.RegisterSplit(8, REG_HI1, REG_HI));
  }
  il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(LLIL_TEMP(4)), RegisterOrFlag::Register(LLIL_TEMP(5)),
                                  RegisterOrFlag::Register(LLIL_TEMP(6))},
                                 intrin, params));
  write_qword_from_temp(il, rd, LLIL_TEMP(4));
  il.AddInstruction(il.SetRegisterSplit(8, REG_LO1, REG_LO, il.Register(16, LLIL_TEMP(5))));
  il.AddInstruction(il.SetRegisterSplit(8, REG_HI1, REG_HI, il.Register(16, LLIL_TEMP(6))));
}

void emit_mmi_div(LowLevelILFunction& il, uint32_t intrin, uint8_t rs, uint8_t rt) {
  ExprId a = read_qword(il, rs, 0);
  ExprId b = read_qword(il, rt, 2);
  il.AddInstruction(
      il.Intrinsic({RegisterOrFlag::Register(LLIL_TEMP(4)), RegisterOrFlag::Register(LLIL_TEMP(5))}, intrin, {a, b}));
  il.AddInstruction(il.SetRegisterSplit(8, REG_LO1, REG_LO, il.Register(16, LLIL_TEMP(4))));
  il.AddInstruction(il.SetRegisterSplit(8, REG_HI1, REG_HI, il.Register(16, LLIL_TEMP(5))));
}

// Hardwired vf0 = (0.0f, 0.0f, 0.0f, 1.0f), vi0 = 0
ExprId read_vf(LowLevelILFunction& il, uint8_t vf, uint8_t lane) {
  if (vf == 0) return il.FloatConstSingle(lane == 3 ? 1.0f : 0.0f);
  return il.Register(4, vf_lane(vf, lane));
}

void write_vf(LowLevelILFunction& il, uint8_t vf, uint8_t lane, ExprId val) {
  if (vf == 0) return;
  il.AddInstruction(il.SetRegister(4, vf_lane(vf, lane), val));
}

ExprId read_vi(LowLevelILFunction& il, uint8_t vi) {
  if (vi == 0) return il.Const(4, 0);
  return il.And(4, il.Register(4, vi_reg(vi)), il.Const(4, 0xFFFF));
}

void write_vi(LowLevelILFunction& il, uint8_t vi, ExprId val) {
  if (vi == 0) return;
  il.AddInstruction(il.SetRegister(4, vi_reg(vi), il.And(4, val, il.Const(4, 0xFFFF))));
}

constexpr uint32_t kVu0DataBase = 0x11004000u;

ExprId vu0_data_addr(LowLevelILFunction& il, uint8_t vi) {
  return il.Add(4, il.ConstPointer(4, kVu0DataBase),
                il.ShiftLeft(4, il.And(4, read_vi(il, vi), il.Const(4, 0xFF)), il.Const(4, 4)));
}

}  // namespace

// ============================================================================
// R5900 MMI DECODER (op = 0x1C)
// ============================================================================
bool decode_r5900_mmi(uint32_t word, uint64_t, MipsInsn& out) {
  const uint8_t fn = word & 0x3Fu;
  const uint8_t sa = out.sa;

  switch (fn) {
    case 0x00:
      out.op = MipsOp::MmiMadd;
      return true;
    case 0x01:
      out.op = MipsOp::MmiMaddu;
      return true;
    case 0x04:
      out.op = MipsOp::Plzcw;
      return true;
    case 0x08:  // MMI0
      switch (sa) {
        case 0x00:
          out.op = MipsOp::Paddw;
          return true;
        case 0x01:
          out.op = MipsOp::Psubw;
          return true;
        case 0x02:
          out.op = MipsOp::Pcgtw;
          return true;
        case 0x03:
          out.op = MipsOp::Pmaxw;
          return true;
        case 0x04:
          out.op = MipsOp::Paddh;
          return true;
        case 0x05:
          out.op = MipsOp::Psubh;
          return true;
        case 0x06:
          out.op = MipsOp::Pcgth;
          return true;
        case 0x07:
          out.op = MipsOp::Pmaxh;
          return true;
        case 0x08:
          out.op = MipsOp::Paddb;
          return true;
        case 0x09:
          out.op = MipsOp::Psubb;
          return true;
        case 0x0A:
          out.op = MipsOp::Pcgtb;
          return true;
        case 0x10:
          out.op = MipsOp::Paddsw;
          return true;
        case 0x11:
          out.op = MipsOp::Psubsw;
          return true;
        case 0x12:
          out.op = MipsOp::Pextlw;
          return true;
        case 0x13:
          out.op = MipsOp::Ppacw;
          return true;
        case 0x14:
          out.op = MipsOp::Paddsh;
          return true;
        case 0x15:
          out.op = MipsOp::Psubsh;
          return true;
        case 0x16:
          out.op = MipsOp::Pextlh;
          return true;
        case 0x17:
          out.op = MipsOp::Ppach;
          return true;
        case 0x18:
          out.op = MipsOp::Paddsb;
          return true;
        case 0x19:
          out.op = MipsOp::Psubsb;
          return true;
        case 0x1A:
          out.op = MipsOp::Pextlb;
          return true;
        case 0x1B:
          out.op = MipsOp::Ppacb;
          return true;
        case 0x1E:
          out.op = MipsOp::Pext5;
          return true;
        case 0x1F:
          out.op = MipsOp::Ppac5;
          return true;
        default:
          return false;
      }
    case 0x09:  // MMI2
      switch (sa) {
        case 0x00:
          out.op = MipsOp::Pmaddw;
          return true;
        case 0x02:
          out.op = MipsOp::Psllvw;
          return true;
        case 0x03:
          out.op = MipsOp::Psrlvw;
          return true;
        case 0x04:
          out.op = MipsOp::Pmsubw;
          return true;
        case 0x08:
          out.op = MipsOp::Pmfhi;
          return true;
        case 0x09:
          out.op = MipsOp::Pmflo;
          return true;
        case 0x0A:
          out.op = MipsOp::Pinth;
          return true;
        case 0x0C:
          out.op = MipsOp::Pmultw;
          return true;
        case 0x0D:
          out.op = MipsOp::Pdivw;
          return true;
        case 0x0E:
          out.op = MipsOp::Pcpyld;
          return true;
        case 0x10:
          out.op = MipsOp::Pmaddh;
          return true;
        case 0x11:
          out.op = MipsOp::Phmadh;
          return true;
        case 0x12:
          out.op = MipsOp::Pand;
          return true;
        case 0x13:
          out.op = MipsOp::Pxor;
          return true;
        case 0x14:
          out.op = MipsOp::Pmsubh;
          return true;
        case 0x15:
          out.op = MipsOp::Phmsbh;
          return true;
        case 0x1A:
          out.op = MipsOp::Pexeh;
          return true;
        case 0x1B:
          out.op = MipsOp::Prevh;
          return true;
        case 0x1C:
          out.op = MipsOp::Pmulth;
          return true;
        case 0x1D:
          out.op = MipsOp::Pdivbw;
          return true;
        case 0x1E:
          out.op = MipsOp::Pexew;
          return true;
        case 0x1F:
          out.op = MipsOp::Prot3w;
          return true;
        default:
          return false;
      }
    case 0x10:
      out.op = MipsOp::MmiMfhi1;
      return true;
    case 0x11:
      out.op = MipsOp::MmiMthi1;
      return true;
    case 0x12:
      out.op = MipsOp::MmiMflo1;
      return true;
    case 0x13:
      out.op = MipsOp::MmiMtlo1;
      return true;
    case 0x18:
      out.op = MipsOp::MmiMult1;
      return true;
    case 0x19:
      out.op = MipsOp::MmiMultu1;
      return true;
    case 0x1A:
      out.op = MipsOp::MmiDiv1;
      return true;
    case 0x1B:
      out.op = MipsOp::MmiDivu1;
      return true;
    case 0x20:
      out.op = MipsOp::MmiMadd1;
      return true;
    case 0x21:
      out.op = MipsOp::MmiMaddu1;
      return true;
    case 0x28:  // MMI1
      switch (sa) {
        case 0x01:
          out.op = MipsOp::Pabsw;
          return true;
        case 0x02:
          out.op = MipsOp::Pceqw;
          return true;
        case 0x03:
          out.op = MipsOp::Pminw;
          return true;
        case 0x04:
          out.op = MipsOp::Padsbh;
          return true;
        case 0x05:
          out.op = MipsOp::Pabsh;
          return true;
        case 0x06:
          out.op = MipsOp::Pceqh;
          return true;
        case 0x07:
          out.op = MipsOp::Pminh;
          return true;
        case 0x0A:
          out.op = MipsOp::Pceqb;
          return true;
        case 0x10:
          out.op = MipsOp::Padduw;
          return true;
        case 0x11:
          out.op = MipsOp::Psubuw;
          return true;
        case 0x12:
          out.op = MipsOp::Pextuw;
          return true;
        case 0x14:
          out.op = MipsOp::Padduh;
          return true;
        case 0x15:
          out.op = MipsOp::Psubuh;
          return true;
        case 0x16:
          out.op = MipsOp::Pextuh;
          return true;
        case 0x18:
          out.op = MipsOp::Paddub;
          return true;
        case 0x19:
          out.op = MipsOp::Psubub;
          return true;
        case 0x1A:
          out.op = MipsOp::Pextub;
          return true;
        case 0x1B:
          out.op = MipsOp::Qfsrv;
          return true;
        default:
          return false;
      }
    case 0x29:  // MMI3
      switch (sa) {
        case 0x00:
          out.op = MipsOp::Pmadduw;
          return true;
        case 0x03:
          out.op = MipsOp::Psravw;
          return true;
        case 0x08:
          out.op = MipsOp::Pmthi;
          return true;
        case 0x09:
          out.op = MipsOp::Pmtlo;
          return true;
        case 0x0A:
          out.op = MipsOp::Pinteh;
          return true;
        case 0x0C:
          out.op = MipsOp::Pmultuw;
          return true;
        case 0x0D:
          out.op = MipsOp::Pdivuw;
          return true;
        case 0x0E:
          out.op = MipsOp::Pcpyud;
          return true;
        case 0x12:
          out.op = MipsOp::Por;
          return true;
        case 0x13:
          out.op = MipsOp::Pnor;
          return true;
        case 0x1A:
          out.op = MipsOp::Pexch;
          return true;
        case 0x1B:
          out.op = MipsOp::Pcpyh;
          return true;
        case 0x1E:
          out.op = MipsOp::Pexcw;
          return true;
        default:
          return false;
      }
    case 0x30:
      if (sa > 4) return false;
      out.op = MipsOp::Pmfhl;
      out.sel = sa;
      return true;
    case 0x31:
      if (sa != 0) return false;
      out.op = MipsOp::Pmthl;
      out.sel = 0;
      return true;
    case 0x34:
      out.op = MipsOp::Psllh;
      return true;
    case 0x36:
      out.op = MipsOp::Psrlh;
      return true;
    case 0x37:
      out.op = MipsOp::Psrah;
      return true;
    case 0x3C:
      out.op = MipsOp::Psllw;
      return true;
    case 0x3E:
      out.op = MipsOp::Psrlw;
      return true;
    case 0x3F:
      out.op = MipsOp::Psraw;
      return true;
    default:
      return false;
  }
}

// ============================================================================
// R5900 VU0 COP2 MACRO DECODER (op = 0x12, 0x36, 0x3E)
// ============================================================================
bool decode_r5900_cop2(uint32_t word, uint64_t addr, MipsInsn& out) {
  const uint8_t primary = static_cast<uint8_t>(word >> 26);
  if (primary == 0x36) {
    out.op = MipsOp::Lqc2;
    return true;
  }
  if (primary == 0x3E) {
    out.op = MipsOp::Sqc2;
    return true;
  }

  const uint8_t rs = out.rs;
  if ((rs & 0x10u) == 0) {
    switch (rs) {
      case 0x01:
        out.op = MipsOp::Qmfc2;
        out.interlock = (word & 1u) != 0;
        return true;
      case 0x02:
        out.op = MipsOp::Cfc2;
        out.interlock = (word & 1u) != 0;
        return true;
      case 0x05:
        out.op = MipsOp::Qmtc2;
        out.interlock = (word & 1u) != 0;
        return true;
      case 0x06:
        out.op = MipsOp::Ctc2;
        out.interlock = (word & 1u) != 0;
        return true;
      case 0x08:
        out.has_delay_slot = true;
        out.branch_kind = BranchKind::Conditional;
        out.target = branch_target(addr, out.simm);
        switch (out.rt) {
          case 0:
            out.op = MipsOp::Bc2f;
            return true;
          case 1:
            out.op = MipsOp::Bc2t;
            return true;
          case 2:
            out.op = MipsOp::Bc2fl;
            out.branch_likely = true;
            return true;
          case 3:
            out.op = MipsOp::Bc2tl;
            out.branch_likely = true;
            return true;
          default:
            return false;
        }
      default:
        return false;
    }
  }

  // CO=1 VU0 macro instructions
  out.dest_mask = static_cast<uint8_t>((word >> 21) & 0xFu);
  out.fsf = static_cast<uint8_t>((word >> 21) & 3u);
  out.ftf = static_cast<uint8_t>((word >> 23) & 3u);
  const uint8_t fn = word & 0x3Fu;

  if (fn == 0x38) {
    out.op = MipsOp::Vcallms;
    out.uimm = ((word >> 6) & 0x7FFFu) * 8u;
    return true;
  }
  if (fn == 0x39) {
    out.op = MipsOp::Vcallmsr;
    return true;
  }

  // COP2 SPECIAL2 when bits [5:2] == 0xF (fn >= 0x3C)
  if ((fn & 0x3Cu) == 0x3Cu) {
    const uint8_t sp2 = static_cast<uint8_t>(((word >> 4) & 0x7Cu) | (word & 3u));
    out.sel = sp2 & 3u;
    switch (sp2) {
      case 0x00:
      case 0x01:
      case 0x02:
      case 0x03:
        out.op = MipsOp::VaddaBc;
        return true;
      case 0x04:
      case 0x05:
      case 0x06:
      case 0x07:
        out.op = MipsOp::VsubaBc;
        return true;
      case 0x08:
      case 0x09:
      case 0x0A:
      case 0x0B:
        out.op = MipsOp::VmaddaBc;
        return true;
      case 0x0C:
      case 0x0D:
      case 0x0E:
      case 0x0F:
        out.op = MipsOp::VmsubaBc;
        return true;
      case 0x10:
        out.op = MipsOp::Vitof0;
        return true;
      case 0x11:
        out.op = MipsOp::Vitof4;
        return true;
      case 0x12:
        out.op = MipsOp::Vitof12;
        return true;
      case 0x13:
        out.op = MipsOp::Vitof15;
        return true;
      case 0x14:
        out.op = MipsOp::Vftoi0;
        return true;
      case 0x15:
        out.op = MipsOp::Vftoi4;
        return true;
      case 0x16:
        out.op = MipsOp::Vftoi12;
        return true;
      case 0x17:
        out.op = MipsOp::Vftoi15;
        return true;
      case 0x18:
      case 0x19:
      case 0x1A:
      case 0x1B:
        out.op = MipsOp::VmulaBc;
        return true;
      case 0x1C:
        out.op = MipsOp::Vmulaq;
        return true;
      case 0x1D:
        out.op = MipsOp::Vabs;
        return true;
      case 0x1E:
        out.op = MipsOp::Vmulai;
        return true;
      case 0x1F:
        out.op = MipsOp::Vclipw;
        return true;
      case 0x20:
        out.op = MipsOp::Vaddaq;
        return true;
      case 0x21:
        out.op = MipsOp::Vmaddaq;
        return true;
      case 0x22:
        out.op = MipsOp::Vaddai;
        return true;
      case 0x23:
        out.op = MipsOp::Vmaddai;
        return true;
      case 0x24:
        out.op = MipsOp::Vsubaq;
        return true;
      case 0x25:
        out.op = MipsOp::Vmsubaq;
        return true;
      case 0x26:
        out.op = MipsOp::Vsubai;
        return true;
      case 0x27:
        out.op = MipsOp::Vmsubai;
        return true;
      case 0x28:
        out.op = MipsOp::Vadda;
        return true;
      case 0x29:
        out.op = MipsOp::Vmadda;
        return true;
      case 0x2A:
        out.op = MipsOp::Vmula;
        return true;
      case 0x2C:
        out.op = MipsOp::Vsuba;
        return true;
      case 0x2D:
        out.op = MipsOp::Vmsuba;
        return true;
      case 0x2E:
        out.op = MipsOp::Vopmula;
        return true;
      case 0x2F:
        out.op = MipsOp::Vnop;
        return true;
      case 0x30:
        out.op = MipsOp::Vmove;
        return true;
      case 0x31:
        out.op = MipsOp::Vmr32;
        return true;
      case 0x34:
        out.op = MipsOp::Vlqi;
        return true;
      case 0x35:
        out.op = MipsOp::Vsqi;
        return true;
      case 0x36:
        out.op = MipsOp::Vlqd;
        return true;
      case 0x37:
        out.op = MipsOp::Vsqd;
        return true;
      case 0x38:
        out.op = MipsOp::Vdiv;
        return true;
      case 0x39:
        out.op = MipsOp::Vsqrt;
        return true;
      case 0x3A:
        out.op = MipsOp::Vrsqrt;
        return true;
      case 0x3B:
        out.op = MipsOp::Vwaitq;
        return true;
      case 0x3C:
        out.op = MipsOp::Vmtir;
        return true;
      case 0x3D:
        out.op = MipsOp::Vmfir;
        return true;
      case 0x3E:
        out.op = MipsOp::Vilwr;
        return true;
      case 0x3F:
        out.op = MipsOp::Viswr;
        return true;
      case 0x40:
        out.op = MipsOp::Vrnext;
        return true;
      case 0x41:
        out.op = MipsOp::Vrget;
        return true;
      case 0x42:
        out.op = MipsOp::Vrinit;
        return true;
      case 0x43:
        out.op = MipsOp::Vrxor;
        return true;
      default:
        return false;
    }
  }

  // COP2 SPECIAL1 (fn 0x00..0x35)
  out.sel = fn & 3u;
  switch (fn) {
    case 0x00:
    case 0x01:
    case 0x02:
    case 0x03:
      out.op = MipsOp::VaddBc;
      return true;
    case 0x04:
    case 0x05:
    case 0x06:
    case 0x07:
      out.op = MipsOp::VsubBc;
      return true;
    case 0x08:
    case 0x09:
    case 0x0A:
    case 0x0B:
      out.op = MipsOp::VmaddBc;
      return true;
    case 0x0C:
    case 0x0D:
    case 0x0E:
    case 0x0F:
      out.op = MipsOp::VmsubBc;
      return true;
    case 0x10:
    case 0x11:
    case 0x12:
    case 0x13:
      out.op = MipsOp::VmaxBc;
      return true;
    case 0x14:
    case 0x15:
    case 0x16:
    case 0x17:
      out.op = MipsOp::VminiBc;
      return true;
    case 0x18:
    case 0x19:
    case 0x1A:
    case 0x1B:
      out.op = MipsOp::VmulBc;
      return true;
    case 0x1C:
      out.op = MipsOp::Vmulq;
      return true;
    case 0x1D:
      out.op = MipsOp::Vmaxi;
      return true;
    case 0x1E:
      out.op = MipsOp::Vmuli;
      return true;
    case 0x1F:
      out.op = MipsOp::Vminii;
      return true;
    case 0x20:
      out.op = MipsOp::Vaddq;
      return true;
    case 0x21:
      out.op = MipsOp::Vmaddq;
      return true;
    case 0x22:
      out.op = MipsOp::Vaddi;
      return true;
    case 0x23:
      out.op = MipsOp::Vmaddi;
      return true;
    case 0x24:
      out.op = MipsOp::Vsubq;
      return true;
    case 0x25:
      out.op = MipsOp::Vmsubq;
      return true;
    case 0x26:
      out.op = MipsOp::Vsubi;
      return true;
    case 0x27:
      out.op = MipsOp::Vmsubi;
      return true;
    case 0x28:
      out.op = MipsOp::Vadd;
      return true;
    case 0x29:
      out.op = MipsOp::Vmadd;
      return true;
    case 0x2A:
      out.op = MipsOp::Vmul;
      return true;
    case 0x2B:
      out.op = MipsOp::Vmax;
      return true;
    case 0x2C:
      out.op = MipsOp::Vsub;
      return true;
    case 0x2D:
      out.op = MipsOp::Vmsub;
      return true;
    case 0x2E:
      out.op = MipsOp::Vopmsub;
      return true;
    case 0x2F:
      out.op = MipsOp::Vmini;
      return true;
    case 0x30:
      out.op = MipsOp::Viadd;
      return true;
    case 0x31:
      out.op = MipsOp::Visub;
      return true;
    case 0x32:
      out.op = MipsOp::Viaddi;
      out.simm = sext5(out.sa);
      return true;
    case 0x34:
      out.op = MipsOp::Viand;
      return true;
    case 0x35:
      out.op = MipsOp::Vior;
      return true;
    default:
      return false;
  }
}

// ============================================================================
// R5900 MMI FORMATTER
// ============================================================================
void format_r5900_mmi(const MipsInsn& insn, std::vector<InstructionTextToken>& t) {
  auto r3 = [&](const char* mnem) {
    emit_mnem_pad(t, mnem);
    emit_gpr(t, insn.rd);
    emit_sep(t);
    emit_gpr(t, insn.rs);
    emit_sep(t);
    emit_gpr(t, insn.rt);
  };
  auto r2_dt = [&](const char* mnem) {
    emit_mnem_pad(t, mnem);
    emit_gpr(t, insn.rd);
    emit_sep(t);
    emit_gpr(t, insn.rt);
  };
  auto r2_ds = [&](const char* mnem) {
    emit_mnem_pad(t, mnem);
    emit_gpr(t, insn.rd);
    emit_sep(t);
    emit_gpr(t, insn.rs);
  };
  auto r2_st = [&](const char* mnem) {
    emit_mnem_pad(t, mnem);
    emit_gpr(t, insn.rs);
    emit_sep(t);
    emit_gpr(t, insn.rt);
  };
  auto r1 = [&](const char* mnem, uint8_t reg) {
    emit_mnem_pad(t, mnem);
    emit_gpr(t, reg);
  };
  auto sh_imm = [&](const char* mnem) {
    emit_mnem_pad(t, mnem);
    emit_gpr(t, insn.rd);
    emit_sep(t);
    emit_gpr(t, insn.rt);
    emit_sep(t);
    t.emplace_back(IntegerToken, hex_u32(insn.sa), insn.sa);
  };
  auto sh_var = [&](const char* mnem) {
    emit_mnem_pad(t, mnem);
    emit_gpr(t, insn.rd);
    emit_sep(t);
    emit_gpr(t, insn.rt);
    emit_sep(t);
    emit_gpr(t, insn.rs);
  };
  auto mul_opt_rd = [&](const char* mnem) {
    emit_mnem_pad(t, mnem);
    if (insn.rd != REG_ZERO) {
      emit_gpr(t, insn.rd);
      emit_sep(t);
    }
    emit_gpr(t, insn.rs);
    emit_sep(t);
    emit_gpr(t, insn.rt);
  };

  switch (insn.op) {
    case MipsOp::MmiMadd:
      mul_opt_rd("madd");
      break;
    case MipsOp::MmiMaddu:
      mul_opt_rd("maddu");
      break;
    case MipsOp::MmiMadd1:
      mul_opt_rd("madd1");
      break;
    case MipsOp::MmiMaddu1:
      mul_opt_rd("maddu1");
      break;
    case MipsOp::MmiMult1:
      mul_opt_rd("mult1");
      break;
    case MipsOp::MmiMultu1:
      mul_opt_rd("multu1");
      break;
    case MipsOp::MmiDiv1:
      r2_st("div1");
      break;
    case MipsOp::MmiDivu1:
      r2_st("divu1");
      break;
    case MipsOp::MmiMfhi1:
      r1("mfhi1", insn.rd);
      break;
    case MipsOp::MmiMthi1:
      r1("mthi1", insn.rs);
      break;
    case MipsOp::MmiMflo1:
      r1("mflo1", insn.rd);
      break;
    case MipsOp::MmiMtlo1:
      r1("mtlo1", insn.rs);
      break;
    case MipsOp::Plzcw:
      r2_ds("plzcw");
      break;
    case MipsOp::Pmfhl: {
      static constexpr const char* kFmt[5] = {"pmfhl.lw", "pmfhl.uw", "pmfhl.slw", "pmfhl.lh", "pmfhl.sh"};
      r1(kFmt[insn.sel < 5 ? insn.sel : 0], insn.rd);
      break;
    }
    case MipsOp::Pmthl:
      r1("pmthl.lw", insn.rs);
      break;
    case MipsOp::Psllh:
      sh_imm("psllh");
      break;
    case MipsOp::Psrlh:
      sh_imm("psrlh");
      break;
    case MipsOp::Psrah:
      sh_imm("psrah");
      break;
    case MipsOp::Psllw:
      sh_imm("psllw");
      break;
    case MipsOp::Psrlw:
      sh_imm("psrlw");
      break;
    case MipsOp::Psraw:
      sh_imm("psraw");
      break;
    case MipsOp::Psllvw:
      sh_var("psllvw");
      break;
    case MipsOp::Psrlvw:
      sh_var("psrlvw");
      break;
    case MipsOp::Psravw:
      sh_var("psravw");
      break;
    case MipsOp::Paddw:
      r3("paddw");
      break;
    case MipsOp::Psubw:
      r3("psubw");
      break;
    case MipsOp::Pcgtw:
      r3("pcgtw");
      break;
    case MipsOp::Pmaxw:
      r3("pmaxw");
      break;
    case MipsOp::Paddh:
      r3("paddh");
      break;
    case MipsOp::Psubh:
      r3("psubh");
      break;
    case MipsOp::Pcgth:
      r3("pcgth");
      break;
    case MipsOp::Pmaxh:
      r3("pmaxh");
      break;
    case MipsOp::Paddb:
      r3("paddb");
      break;
    case MipsOp::Psubb:
      r3("psubb");
      break;
    case MipsOp::Pcgtb:
      r3("pcgtb");
      break;
    case MipsOp::Paddsw:
      r3("paddsw");
      break;
    case MipsOp::Psubsw:
      r3("psubsw");
      break;
    case MipsOp::Pextlw:
      r3("pextlw");
      break;
    case MipsOp::Ppacw:
      r3("ppacw");
      break;
    case MipsOp::Paddsh:
      r3("paddsh");
      break;
    case MipsOp::Psubsh:
      r3("psubsh");
      break;
    case MipsOp::Pextlh:
      r3("pextlh");
      break;
    case MipsOp::Ppach:
      r3("ppach");
      break;
    case MipsOp::Paddsb:
      r3("paddsb");
      break;
    case MipsOp::Psubsb:
      r3("psubsb");
      break;
    case MipsOp::Pextlb:
      r3("pextlb");
      break;
    case MipsOp::Ppacb:
      r3("ppacb");
      break;
    case MipsOp::Pext5:
      r2_dt("pext5");
      break;
    case MipsOp::Ppac5:
      r2_dt("ppac5");
      break;
    case MipsOp::Pabsw:
      r2_dt("pabsw");
      break;
    case MipsOp::Pceqw:
      r3("pceqw");
      break;
    case MipsOp::Pminw:
      r3("pminw");
      break;
    case MipsOp::Padsbh:
      r3("padsbh");
      break;
    case MipsOp::Pabsh:
      r2_dt("pabsh");
      break;
    case MipsOp::Pceqh:
      r3("pceqh");
      break;
    case MipsOp::Pminh:
      r3("pminh");
      break;
    case MipsOp::Pceqb:
      r3("pceqb");
      break;
    case MipsOp::Padduw:
      r3("padduw");
      break;
    case MipsOp::Psubuw:
      r3("psubuw");
      break;
    case MipsOp::Pextuw:
      r3("pextuw");
      break;
    case MipsOp::Padduh:
      r3("padduh");
      break;
    case MipsOp::Psubuh:
      r3("psubuh");
      break;
    case MipsOp::Pextuh:
      r3("pextuh");
      break;
    case MipsOp::Paddub:
      r3("paddub");
      break;
    case MipsOp::Psubub:
      r3("psubub");
      break;
    case MipsOp::Pextub:
      r3("pextub");
      break;
    case MipsOp::Qfsrv:
      r3("qfsrv");
      break;
    case MipsOp::Pmaddw:
      r3("pmaddw");
      break;
    case MipsOp::Pmsubw:
      r3("pmsubw");
      break;
    case MipsOp::Pmfhi:
      r1("pmfhi", insn.rd);
      break;
    case MipsOp::Pmflo:
      r1("pmflo", insn.rd);
      break;
    case MipsOp::Pinth:
      r3("pinth");
      break;
    case MipsOp::Pmultw:
      r3("pmultw");
      break;
    case MipsOp::Pdivw:
      r2_st("pdivw");
      break;
    case MipsOp::Pcpyld:
      r3("pcpyld");
      break;
    case MipsOp::Pmaddh:
      r3("pmaddh");
      break;
    case MipsOp::Phmadh:
      r3("phmadh");
      break;
    case MipsOp::Pand:
      r3("pand");
      break;
    case MipsOp::Pxor:
      r3("pxor");
      break;
    case MipsOp::Pmsubh:
      r3("pmsubh");
      break;
    case MipsOp::Phmsbh:
      r3("phmsbh");
      break;
    case MipsOp::Pexeh:
      r2_dt("pexeh");
      break;
    case MipsOp::Prevh:
      r2_dt("prevh");
      break;
    case MipsOp::Pmulth:
      r3("pmulth");
      break;
    case MipsOp::Pdivbw:
      r2_st("pdivbw");
      break;
    case MipsOp::Pexew:
      r2_dt("pexew");
      break;
    case MipsOp::Prot3w:
      r2_dt("prot3w");
      break;
    case MipsOp::Pmadduw:
      r3("pmadduw");
      break;
    case MipsOp::Pmthi:
      r1("pmthi", insn.rs);
      break;
    case MipsOp::Pmtlo:
      r1("pmtlo", insn.rs);
      break;
    case MipsOp::Pinteh:
      r3("pinteh");
      break;
    case MipsOp::Pmultuw:
      r3("pmultuw");
      break;
    case MipsOp::Pdivuw:
      r2_st("pdivuw");
      break;
    case MipsOp::Pcpyud:
      r3("pcpyud");
      break;
    case MipsOp::Por:
      r3("por");
      break;
    case MipsOp::Pnor:
      r3("pnor");
      break;
    case MipsOp::Pexch:
      r2_dt("pexch");
      break;
    case MipsOp::Pcpyh:
      r2_dt("pcpyh");
      break;
    case MipsOp::Pexcw:
      r2_dt("pexcw");
      break;
    default:
      t.emplace_back(InstructionToken, "mmi??");
      break;
  }
}

// ============================================================================
// R5900 VU0 COP2 MACRO FORMATTER
// ============================================================================
void format_r5900_cop2(const MipsInsn& insn, uint64_t, std::vector<InstructionTextToken>& t) {
  const std::string dsuf = dest_suffix(insn.dest_mask);
  const char bcc = lane_char(insn.sel);
  auto v3 = [&](const std::string& base) {
    emit_mnem_pad(t, base + dsuf);
    emit_vf(t, insn.sa);
    emit_sep(t);
    emit_vf(t, insn.rd);
    emit_sep(t);
    emit_vf(t, insn.rt);
  };
  auto v3_bc = [&](const std::string& base) {
    emit_mnem_pad(t, base + bcc + dsuf);
    emit_vf(t, insn.sa);
    emit_sep(t);
    emit_vf(t, insn.rd);
    emit_sep(t);
    emit_vf_field(t, insn.rt, insn.sel);
  };
  auto v2_spec = [&](const std::string& base, const char* sreg) {
    emit_mnem_pad(t, base + dsuf);
    emit_vf(t, insn.sa);
    emit_sep(t);
    emit_vf(t, insn.rd);
    emit_sep(t);
    t.emplace_back(RegisterToken, sreg);
  };
  auto vacc2 = [&](const std::string& base) {
    emit_mnem_pad(t, base + dsuf);
    t.emplace_back(RegisterToken, "$vacc");
    emit_sep(t);
    emit_vf(t, insn.rd);
    emit_sep(t);
    emit_vf(t, insn.rt);
  };
  auto vacc2_bc = [&](const std::string& base) {
    emit_mnem_pad(t, base + bcc + dsuf);
    t.emplace_back(RegisterToken, "$vacc");
    emit_sep(t);
    emit_vf(t, insn.rd);
    emit_sep(t);
    emit_vf_field(t, insn.rt, insn.sel);
  };
  auto vacc_spec = [&](const std::string& base, const char* sreg) {
    emit_mnem_pad(t, base + dsuf);
    t.emplace_back(RegisterToken, "$vacc");
    emit_sep(t);
    emit_vf(t, insn.rd);
    emit_sep(t);
    t.emplace_back(RegisterToken, sreg);
  };
  auto v2_ts = [&](const std::string& base) {
    emit_mnem_pad(t, base + dsuf);
    emit_vf(t, insn.rt);
    emit_sep(t);
    emit_vf(t, insn.rd);
  };
  auto vi3 = [&](const char* mnem) {
    emit_mnem_pad(t, mnem);
    emit_vi(t, insn.sa);
    emit_sep(t);
    emit_vi(t, insn.rd);
    emit_sep(t);
    emit_vi(t, insn.rt);
  };

  switch (insn.op) {
    case MipsOp::Lqc2:
    case MipsOp::Sqc2:
      emit_mnem_pad(t, insn.op == MipsOp::Lqc2 ? "lqc2" : "sqc2");
      emit_vf(t, insn.rt);
      emit_sep(t);
      t.emplace_back(IntegerToken, hex_s32(insn.simm), static_cast<uint64_t>(sext64(insn.simm)));
      t.emplace_back(BeginMemoryOperandToken, "(");
      emit_gpr(t, insn.rs);
      t.emplace_back(EndMemoryOperandToken, ")");
      break;
    case MipsOp::Qmfc2:
    case MipsOp::Qmtc2:
      emit_mnem_pad(t, std::string(insn.op == MipsOp::Qmfc2 ? "qmfc2" : "qmtc2") + (insn.interlock ? ".i" : ".ni"));
      emit_gpr(t, insn.rt);
      emit_sep(t);
      emit_vf(t, insn.rd);
      break;
    case MipsOp::Cfc2:
    case MipsOp::Ctc2:
      emit_mnem_pad(t, std::string(insn.op == MipsOp::Cfc2 ? "cfc2" : "ctc2") + (insn.interlock ? ".i" : ".ni"));
      emit_gpr(t, insn.rt);
      emit_sep(t);
      t.emplace_back(RegisterToken, vu0_ctrl_name(insn.rd));
      break;
    case MipsOp::Bc2f:
    case MipsOp::Bc2t:
    case MipsOp::Bc2fl:
    case MipsOp::Bc2tl: {
      const char* m = (insn.op == MipsOp::Bc2f)    ? "bc2f"
                      : (insn.op == MipsOp::Bc2t)  ? "bc2t"
                      : (insn.op == MipsOp::Bc2fl) ? "bc2fl"
                                                   : "bc2tl";
      emit_mnem_pad(t, m);
      t.emplace_back(PossibleAddressToken, hex_addr(insn.target), insn.target);
      break;
    }
    case MipsOp::Vcallms:
      emit_mnem_pad(t, "vcallms");
      t.emplace_back(IntegerToken, hex_u32(insn.uimm), insn.uimm);
      break;
    case MipsOp::Vcallmsr:
      t.emplace_back(InstructionToken, "vcallmsr");
      break;
    case MipsOp::Vadd:
      v3("vadd");
      break;
    case MipsOp::VaddBc:
      v3_bc("vadd");
      break;
    case MipsOp::Vaddq:
      v2_spec("vaddq", "$vq");
      break;
    case MipsOp::Vaddi:
      v2_spec("vaddi", "$vi_imm");
      break;
    case MipsOp::Vsub:
      v3("vsub");
      break;
    case MipsOp::VsubBc:
      v3_bc("vsub");
      break;
    case MipsOp::Vsubq:
      v2_spec("vsubq", "$vq");
      break;
    case MipsOp::Vsubi:
      v2_spec("vsubi", "$vi_imm");
      break;
    case MipsOp::Vmul:
      v3("vmul");
      break;
    case MipsOp::VmulBc:
      v3_bc("vmul");
      break;
    case MipsOp::Vmulq:
      v2_spec("vmulq", "$vq");
      break;
    case MipsOp::Vmuli:
      v2_spec("vmuli", "$vi_imm");
      break;
    case MipsOp::Vmadd:
      v3("vmadd");
      break;
    case MipsOp::VmaddBc:
      v3_bc("vmadd");
      break;
    case MipsOp::Vmaddq:
      v2_spec("vmaddq", "$vq");
      break;
    case MipsOp::Vmaddi:
      v2_spec("vmaddi", "$vi_imm");
      break;
    case MipsOp::Vmsub:
      v3("vmsub");
      break;
    case MipsOp::VmsubBc:
      v3_bc("vmsub");
      break;
    case MipsOp::Vmsubq:
      v2_spec("vmsubq", "$vq");
      break;
    case MipsOp::Vmsubi:
      v2_spec("vmsubi", "$vi_imm");
      break;
    case MipsOp::Vmax:
      v3("vmax");
      break;
    case MipsOp::VmaxBc:
      v3_bc("vmax");
      break;
    case MipsOp::Vmaxi:
      v2_spec("vmaxi", "$vi_imm");
      break;
    case MipsOp::Vmini:
      v3("vmini");
      break;
    case MipsOp::VminiBc:
      v3_bc("vmini");
      break;
    case MipsOp::Vminii:
      v2_spec("vminii", "$vi_imm");
      break;
    case MipsOp::Vopmsub:
      emit_mnem_pad(t, "vopmsub.xyz");
      emit_vf(t, insn.sa);
      emit_sep(t);
      emit_vf(t, insn.rd);
      emit_sep(t);
      emit_vf(t, insn.rt);
      break;
    case MipsOp::Vopmula:
      emit_mnem_pad(t, "vopmula.xyz");
      t.emplace_back(RegisterToken, "$vacc");
      emit_sep(t);
      emit_vf(t, insn.rd);
      emit_sep(t);
      emit_vf(t, insn.rt);
      break;
    case MipsOp::Vadda:
      vacc2("vadda");
      break;
    case MipsOp::VaddaBc:
      vacc2_bc("vadda");
      break;
    case MipsOp::Vaddaq:
      vacc_spec("vaddaq", "$vq");
      break;
    case MipsOp::Vaddai:
      vacc_spec("vaddai", "$vi_imm");
      break;
    case MipsOp::Vsuba:
      vacc2("vsuba");
      break;
    case MipsOp::VsubaBc:
      vacc2_bc("vsuba");
      break;
    case MipsOp::Vsubaq:
      vacc_spec("vsubaq", "$vq");
      break;
    case MipsOp::Vsubai:
      vacc_spec("vsubai", "$vi_imm");
      break;
    case MipsOp::Vmula:
      vacc2("vmula");
      break;
    case MipsOp::VmulaBc:
      vacc2_bc("vmula");
      break;
    case MipsOp::Vmulaq:
      vacc_spec("vmulaq", "$vq");
      break;
    case MipsOp::Vmulai:
      vacc_spec("vmulai", "$vi_imm");
      break;
    case MipsOp::Vmadda:
      vacc2("vmadda");
      break;
    case MipsOp::VmaddaBc:
      vacc2_bc("vmadda");
      break;
    case MipsOp::Vmaddaq:
      vacc_spec("vmaddaq", "$vq");
      break;
    case MipsOp::Vmaddai:
      vacc_spec("vmaddai", "$vi_imm");
      break;
    case MipsOp::Vmsuba:
      vacc2("vmsuba");
      break;
    case MipsOp::VmsubaBc:
      vacc2_bc("vmsuba");
      break;
    case MipsOp::Vmsubaq:
      vacc_spec("vmsubaq", "$vq");
      break;
    case MipsOp::Vmsubai:
      vacc_spec("vmsubai", "$vi_imm");
      break;
    case MipsOp::Vitof0:
      v2_ts("vitof0");
      break;
    case MipsOp::Vitof4:
      v2_ts("vitof4");
      break;
    case MipsOp::Vitof12:
      v2_ts("vitof12");
      break;
    case MipsOp::Vitof15:
      v2_ts("vitof15");
      break;
    case MipsOp::Vftoi0:
      v2_ts("vftoi0");
      break;
    case MipsOp::Vftoi4:
      v2_ts("vftoi4");
      break;
    case MipsOp::Vftoi12:
      v2_ts("vftoi12");
      break;
    case MipsOp::Vftoi15:
      v2_ts("vftoi15");
      break;
    case MipsOp::Vabs:
      v2_ts("vabs");
      break;
    case MipsOp::Vclipw:
      emit_mnem_pad(t, "vclipw.xyz");
      emit_vf(t, insn.rd);
      emit_sep(t);
      emit_vf_field(t, insn.rt, 3);
      break;
    case MipsOp::Vnop:
      t.emplace_back(InstructionToken, "vnop");
      break;
    case MipsOp::Vmove:
      v2_ts("vmove");
      break;
    case MipsOp::Vmr32:
      v2_ts("vmr32");
      break;
    case MipsOp::Vlqi:
      emit_mnem_pad(t, "vlqi" + dsuf);
      emit_vf(t, insn.rt);
      emit_sep(t);
      t.emplace_back(BeginMemoryOperandToken, "(");
      emit_vi(t, insn.rd);
      t.emplace_back(TextToken, "++");
      t.emplace_back(EndMemoryOperandToken, ")");
      break;
    case MipsOp::Vsqi:
      emit_mnem_pad(t, "vsqi" + dsuf);
      emit_vf(t, insn.rd);
      emit_sep(t);
      t.emplace_back(BeginMemoryOperandToken, "(");
      emit_vi(t, insn.rt);
      t.emplace_back(TextToken, "++");
      t.emplace_back(EndMemoryOperandToken, ")");
      break;
    case MipsOp::Vlqd:
      emit_mnem_pad(t, "vlqd" + dsuf);
      emit_vf(t, insn.rt);
      emit_sep(t);
      t.emplace_back(BeginMemoryOperandToken, "(--");
      emit_vi(t, insn.rd);
      t.emplace_back(EndMemoryOperandToken, ")");
      break;
    case MipsOp::Vsqd:
      emit_mnem_pad(t, "vsqd" + dsuf);
      emit_vf(t, insn.rd);
      emit_sep(t);
      t.emplace_back(BeginMemoryOperandToken, "(--");
      emit_vi(t, insn.rt);
      t.emplace_back(EndMemoryOperandToken, ")");
      break;
    case MipsOp::Vdiv:
      emit_mnem_pad(t, "vdiv");
      t.emplace_back(RegisterToken, "$vq");
      emit_sep(t);
      emit_vf_field(t, insn.rd, insn.fsf);
      emit_sep(t);
      emit_vf_field(t, insn.rt, insn.ftf);
      break;
    case MipsOp::Vsqrt:
      emit_mnem_pad(t, "vsqrt");
      t.emplace_back(RegisterToken, "$vq");
      emit_sep(t);
      emit_vf_field(t, insn.rt, insn.ftf);
      break;
    case MipsOp::Vrsqrt:
      emit_mnem_pad(t, "vrsqrt");
      t.emplace_back(RegisterToken, "$vq");
      emit_sep(t);
      emit_vf_field(t, insn.rd, insn.fsf);
      emit_sep(t);
      emit_vf_field(t, insn.rt, insn.ftf);
      break;
    case MipsOp::Vwaitq:
      t.emplace_back(InstructionToken, "vwaitq");
      break;
    case MipsOp::Vmtir:
      emit_mnem_pad(t, "vmtir");
      emit_vi(t, insn.rt);
      emit_sep(t);
      emit_vf_field(t, insn.rd, insn.fsf);
      break;
    case MipsOp::Vmfir:
      emit_mnem_pad(t, "vmfir" + dsuf);
      emit_vf(t, insn.rt);
      emit_sep(t);
      emit_vi(t, insn.rd);
      break;
    case MipsOp::Vilwr:
      emit_mnem_pad(t, "vilwr" + dsuf);
      emit_vi(t, insn.rt);
      emit_sep(t);
      t.emplace_back(BeginMemoryOperandToken, "(");
      emit_vi(t, insn.rd);
      t.emplace_back(EndMemoryOperandToken, ")");
      break;
    case MipsOp::Viswr:
      emit_mnem_pad(t, "viswr" + dsuf);
      emit_vi(t, insn.rt);
      emit_sep(t);
      t.emplace_back(BeginMemoryOperandToken, "(");
      emit_vi(t, insn.rd);
      t.emplace_back(EndMemoryOperandToken, ")");
      break;
    case MipsOp::Viadd:
      vi3("viadd");
      break;
    case MipsOp::Visub:
      vi3("visub");
      break;
    case MipsOp::Viaddi:
      emit_mnem_pad(t, "viaddi");
      emit_vi(t, insn.rt);
      emit_sep(t);
      emit_vi(t, insn.rd);
      emit_sep(t);
      t.emplace_back(IntegerToken, hex_s32(insn.simm), static_cast<uint64_t>(sext64(insn.simm)));
      break;
    case MipsOp::Viand:
      vi3("viand");
      break;
    case MipsOp::Vior:
      vi3("vior");
      break;
    case MipsOp::Vrnext:
      emit_mnem_pad(t, "vrnext" + dsuf);
      emit_vf(t, insn.rt);
      emit_sep(t);
      t.emplace_back(RegisterToken, "$vr");
      break;
    case MipsOp::Vrget:
      emit_mnem_pad(t, "vrget" + dsuf);
      emit_vf(t, insn.rt);
      emit_sep(t);
      t.emplace_back(RegisterToken, "$vr");
      break;
    case MipsOp::Vrinit:
      emit_mnem_pad(t, "vrinit");
      t.emplace_back(RegisterToken, "$vr");
      emit_sep(t);
      emit_vf_field(t, insn.rd, insn.fsf);
      break;
    case MipsOp::Vrxor:
      emit_mnem_pad(t, "vrxor");
      t.emplace_back(RegisterToken, "$vr");
      emit_sep(t);
      emit_vf_field(t, insn.rd, insn.fsf);
      break;
    default:
      t.emplace_back(InstructionToken, "cop2??");
      break;
  }
}

// ============================================================================
// R5900 MMI LIFTER
// ============================================================================
bool lift_r5900_mmi(const MipsInsn& insn, LowLevelILFunction& il) {
  auto lift_pipe_madd = [&](uint32_t lo_reg, uint32_t hi_reg, bool is_signed) {
    ExprId acc = il.Or(8, il.ShiftLeft(8, il.ZeroExtend(8, il.LowPart(4, il.Register(8, hi_reg))), il.Const(4, 32)),
                       il.ZeroExtend(8, il.LowPart(4, il.Register(8, lo_reg))));
    ExprId prod = is_signed ? il.MultDoublePrecSigned(4, read_gpr32(il, insn.rs), read_gpr32(il, insn.rt))
                            : il.MultDoublePrecUnsigned(4, read_gpr32(il, insn.rs), read_gpr32(il, insn.rt));
    il.AddInstruction(il.SetRegister(8, LLIL_TEMP(0), il.Add(8, acc, prod)));
    il.AddInstruction(il.SetRegister(8, lo_reg, il.SignExtend(8, il.LowPart(4, il.Register(8, LLIL_TEMP(0))))));
    il.AddInstruction(il.SetRegister(
        8, hi_reg,
        il.SignExtend(8, il.LowPart(4, il.LogicalShiftRight(8, il.Register(8, LLIL_TEMP(0)), il.Const(4, 32))))));
    if (insn.rd != REG_ZERO) {
      il.AddInstruction(il.SetRegister(8, insn.rd, il.Register(8, lo_reg)));
    }
  };

  switch (insn.op) {
    case MipsOp::MmiMadd:
      lift_pipe_madd(REG_LO, REG_HI, true);
      return true;
    case MipsOp::MmiMaddu:
      lift_pipe_madd(REG_LO, REG_HI, false);
      return true;
    case MipsOp::MmiMadd1:
      lift_pipe_madd(REG_LO1, REG_HI1, true);
      return true;
    case MipsOp::MmiMaddu1:
      lift_pipe_madd(REG_LO1, REG_HI1, false);
      return true;
    case MipsOp::MmiMult1:
    case MipsOp::MmiMultu1: {
      bool is_signed = (insn.op == MipsOp::MmiMult1);
      ExprId prod = is_signed ? il.MultDoublePrecSigned(4, read_gpr32(il, insn.rs), read_gpr32(il, insn.rt))
                              : il.MultDoublePrecUnsigned(4, read_gpr32(il, insn.rs), read_gpr32(il, insn.rt));
      il.AddInstruction(il.SetRegister(8, LLIL_TEMP(0), prod));
      il.AddInstruction(il.SetRegister(8, REG_LO1, il.SignExtend(8, il.LowPart(4, il.Register(8, LLIL_TEMP(0))))));
      il.AddInstruction(il.SetRegister(
          8, REG_HI1,
          il.SignExtend(8, il.LowPart(4, il.LogicalShiftRight(8, il.Register(8, LLIL_TEMP(0)), il.Const(4, 32))))));
      if (insn.rd != REG_ZERO) il.AddInstruction(il.SetRegister(8, insn.rd, il.Register(8, REG_LO1)));
      return true;
    }
    case MipsOp::MmiDiv1:
    case MipsOp::MmiDivu1: {
      bool is_signed = (insn.op == MipsOp::MmiDiv1);
      il.AddInstruction(il.SetRegister(
          8, REG_LO1,
          il.SignExtend(8, is_signed ? il.DivSigned(4, read_gpr32(il, insn.rs), read_gpr32(il, insn.rt))
                                     : il.DivUnsigned(4, read_gpr32(il, insn.rs), read_gpr32(il, insn.rt)))));
      il.AddInstruction(il.SetRegister(
          8, REG_HI1,
          il.SignExtend(8, is_signed ? il.ModSigned(4, read_gpr32(il, insn.rs), read_gpr32(il, insn.rt))
                                     : il.ModUnsigned(4, read_gpr32(il, insn.rs), read_gpr32(il, insn.rt)))));
      return true;
    }
    case MipsOp::MmiMfhi1:
      if (insn.rd != REG_ZERO) il.AddInstruction(il.SetRegister(8, insn.rd, il.Register(8, REG_HI1)));
      return true;
    case MipsOp::MmiMthi1:
      il.AddInstruction(il.SetRegister(8, REG_HI1, read_gpr64(il, insn.rs)));
      return true;
    case MipsOp::MmiMflo1:
      if (insn.rd != REG_ZERO) il.AddInstruction(il.SetRegister(8, insn.rd, il.Register(8, REG_LO1)));
      return true;
    case MipsOp::MmiMtlo1:
      il.AddInstruction(il.SetRegister(8, REG_LO1, read_gpr64(il, insn.rs)));
      return true;
    case MipsOp::Plzcw:
      if (insn.rd != REG_ZERO) {
        il.AddInstruction(
            il.Intrinsic({RegisterOrFlag::Register(insn.rd)}, INTRIN_MMI_PLZCW, {read_gpr64(il, insn.rs)}));
      } else {
        il.AddInstruction(il.Nop());
      }
      return true;
    case MipsOp::Pmfhl:
      if (insn.rd != REG_ZERO) {
        ExprId lo128 = il.RegisterSplit(8, REG_LO1, REG_LO);
        ExprId hi128 = il.RegisterSplit(8, REG_HI1, REG_HI);
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(LLIL_TEMP(0))}, INTRIN_MMI_PMFHL,
                                       {il.Const(4, insn.sel), lo128, hi128}));
        write_qword_from_temp(il, insn.rd, LLIL_TEMP(0));
      } else {
        il.AddInstruction(il.Nop());
      }
      return true;
    case MipsOp::Pmthl: {
      ExprId src = read_qword(il, insn.rs, 0);
      ExprId lo128 = il.RegisterSplit(8, REG_LO1, REG_LO);
      ExprId hi128 = il.RegisterSplit(8, REG_HI1, REG_HI);
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(LLIL_TEMP(2)), RegisterOrFlag::Register(LLIL_TEMP(3))},
                                     INTRIN_MMI_PMTHL, {src, lo128, hi128}));
      il.AddInstruction(il.SetRegisterSplit(8, REG_LO1, REG_LO, il.Register(16, LLIL_TEMP(2))));
      il.AddInstruction(il.SetRegisterSplit(8, REG_HI1, REG_HI, il.Register(16, LLIL_TEMP(3))));
      return true;
    }

    // Native LLIL for 128-bit moves, bitwise, and HI/LO transfers (clean HLIL!)
    case MipsOp::Por:
      if (insn.rd != REG_ZERO) {
        if (insn.rt == REG_ZERO) {
          il.AddInstruction(il.SetRegister(8, insn.rd, read_gpr64(il, insn.rs)));
          il.AddInstruction(il.SetRegister(8, gpr_hi(insn.rd), read_gpr_hi64(il, insn.rs)));
        } else if (insn.rs == REG_ZERO) {
          il.AddInstruction(il.SetRegister(8, insn.rd, read_gpr64(il, insn.rt)));
          il.AddInstruction(il.SetRegister(8, gpr_hi(insn.rd), read_gpr_hi64(il, insn.rt)));
        } else {
          il.AddInstruction(il.SetRegister(8, insn.rd, il.Or(8, read_gpr64(il, insn.rs), read_gpr64(il, insn.rt))));
          il.AddInstruction(
              il.SetRegister(8, gpr_hi(insn.rd), il.Or(8, read_gpr_hi64(il, insn.rs), read_gpr_hi64(il, insn.rt))));
        }
      } else {
        il.AddInstruction(il.Nop());
      }
      return true;
    case MipsOp::Pand:
      if (insn.rd != REG_ZERO) {
        il.AddInstruction(il.SetRegister(8, insn.rd, il.And(8, read_gpr64(il, insn.rs), read_gpr64(il, insn.rt))));
        il.AddInstruction(
            il.SetRegister(8, gpr_hi(insn.rd), il.And(8, read_gpr_hi64(il, insn.rs), read_gpr_hi64(il, insn.rt))));
      } else {
        il.AddInstruction(il.Nop());
      }
      return true;
    case MipsOp::Pxor:
      if (insn.rd != REG_ZERO) {
        il.AddInstruction(il.SetRegister(8, insn.rd, il.Xor(8, read_gpr64(il, insn.rs), read_gpr64(il, insn.rt))));
        il.AddInstruction(
            il.SetRegister(8, gpr_hi(insn.rd), il.Xor(8, read_gpr_hi64(il, insn.rs), read_gpr_hi64(il, insn.rt))));
      } else {
        il.AddInstruction(il.Nop());
      }
      return true;
    case MipsOp::Pnor:
      if (insn.rd != REG_ZERO) {
        il.AddInstruction(
            il.SetRegister(8, insn.rd, il.Not(8, il.Or(8, read_gpr64(il, insn.rs), read_gpr64(il, insn.rt)))));
        il.AddInstruction(il.SetRegister(8, gpr_hi(insn.rd),
                                         il.Not(8, il.Or(8, read_gpr_hi64(il, insn.rs), read_gpr_hi64(il, insn.rt)))));
      } else {
        il.AddInstruction(il.Nop());
      }
      return true;
    case MipsOp::Pcpyld:
      // rd = {rs[63:0], rt[63:0]} — snapshot in case rd aliases rs or rt
      if (insn.rd != REG_ZERO) {
        il.AddInstruction(il.SetRegister(8, LLIL_TEMP(0), read_gpr64(il, insn.rt)));
        il.AddInstruction(il.SetRegister(8, LLIL_TEMP(1), read_gpr64(il, insn.rs)));
        il.AddInstruction(il.SetRegister(8, insn.rd, il.Register(8, LLIL_TEMP(0))));
        il.AddInstruction(il.SetRegister(8, gpr_hi(insn.rd), il.Register(8, LLIL_TEMP(1))));
      } else {
        il.AddInstruction(il.Nop());
      }
      return true;
    case MipsOp::Pcpyud:
      // rd = {rt[127:64], rs[127:64]}
      if (insn.rd != REG_ZERO) {
        il.AddInstruction(il.SetRegister(8, LLIL_TEMP(0), read_gpr_hi64(il, insn.rs)));
        il.AddInstruction(il.SetRegister(8, LLIL_TEMP(1), read_gpr_hi64(il, insn.rt)));
        il.AddInstruction(il.SetRegister(8, insn.rd, il.Register(8, LLIL_TEMP(0))));
        il.AddInstruction(il.SetRegister(8, gpr_hi(insn.rd), il.Register(8, LLIL_TEMP(1))));
      } else {
        il.AddInstruction(il.Nop());
      }
      return true;
    case MipsOp::Pmfhi:
      if (insn.rd != REG_ZERO) {
        il.AddInstruction(il.SetRegister(8, insn.rd, il.Register(8, REG_HI)));
        il.AddInstruction(il.SetRegister(8, gpr_hi(insn.rd), il.Register(8, REG_HI1)));
      } else {
        il.AddInstruction(il.Nop());
      }
      return true;
    case MipsOp::Pmflo:
      if (insn.rd != REG_ZERO) {
        il.AddInstruction(il.SetRegister(8, insn.rd, il.Register(8, REG_LO)));
        il.AddInstruction(il.SetRegister(8, gpr_hi(insn.rd), il.Register(8, REG_LO1)));
      } else {
        il.AddInstruction(il.Nop());
      }
      return true;
    case MipsOp::Pmthi:
      il.AddInstruction(il.SetRegister(8, REG_HI, read_gpr64(il, insn.rs)));
      il.AddInstruction(il.SetRegister(8, REG_HI1, read_gpr_hi64(il, insn.rs)));
      return true;
    case MipsOp::Pmtlo:
      il.AddInstruction(il.SetRegister(8, REG_LO, read_gpr64(il, insn.rs)));
      il.AddInstruction(il.SetRegister(8, REG_LO1, read_gpr_hi64(il, insn.rs)));
      return true;

    // Packed SIMD intrinsics (clean, typed, zero Unimplemented)
    case MipsOp::Paddb:
      emit_mmi_binary(il, INTRIN_MMI_PADDB, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Paddh:
      emit_mmi_binary(il, INTRIN_MMI_PADDH, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Paddw:
      emit_mmi_binary(il, INTRIN_MMI_PADDW, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Paddsb:
      emit_mmi_binary(il, INTRIN_MMI_PADDSB, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Paddsh:
      emit_mmi_binary(il, INTRIN_MMI_PADDSH, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Paddsw:
      emit_mmi_binary(il, INTRIN_MMI_PADDSW, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Paddub:
      emit_mmi_binary(il, INTRIN_MMI_PADDUB, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Padduh:
      emit_mmi_binary(il, INTRIN_MMI_PADDUH, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Padduw:
      emit_mmi_binary(il, INTRIN_MMI_PADDUW, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Psubb:
      emit_mmi_binary(il, INTRIN_MMI_PSUBB, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Psubh:
      emit_mmi_binary(il, INTRIN_MMI_PSUBH, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Psubw:
      emit_mmi_binary(il, INTRIN_MMI_PSUBW, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Psubsb:
      emit_mmi_binary(il, INTRIN_MMI_PSUBSB, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Psubsh:
      emit_mmi_binary(il, INTRIN_MMI_PSUBSH, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Psubsw:
      emit_mmi_binary(il, INTRIN_MMI_PSUBSW, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Psubub:
      emit_mmi_binary(il, INTRIN_MMI_PSUBUB, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Psubuh:
      emit_mmi_binary(il, INTRIN_MMI_PSUBUH, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Psubuw:
      emit_mmi_binary(il, INTRIN_MMI_PSUBUW, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Pcgtb:
      emit_mmi_binary(il, INTRIN_MMI_PCGTB, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Pcgth:
      emit_mmi_binary(il, INTRIN_MMI_PCGTH, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Pcgtw:
      emit_mmi_binary(il, INTRIN_MMI_PCGTW, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Pceqb:
      emit_mmi_binary(il, INTRIN_MMI_PCEQB, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Pceqh:
      emit_mmi_binary(il, INTRIN_MMI_PCEQH, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Pceqw:
      emit_mmi_binary(il, INTRIN_MMI_PCEQW, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Pmaxh:
      emit_mmi_binary(il, INTRIN_MMI_PMAXH, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Pmaxw:
      emit_mmi_binary(il, INTRIN_MMI_PMAXW, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Pminh:
      emit_mmi_binary(il, INTRIN_MMI_PMINH, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Pminw:
      emit_mmi_binary(il, INTRIN_MMI_PMINW, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Pabsh:
      emit_mmi_unary(il, INTRIN_MMI_PABSH, insn.rd, insn.rt);
      return true;
    case MipsOp::Pabsw:
      emit_mmi_unary(il, INTRIN_MMI_PABSW, insn.rd, insn.rt);
      return true;
    case MipsOp::Padsbh:
      emit_mmi_binary(il, INTRIN_MMI_PADSBH, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Pextlb:
      emit_mmi_binary(il, INTRIN_MMI_PEXTLB, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Pextlh:
      emit_mmi_binary(il, INTRIN_MMI_PEXTLH, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Pextlw:
      emit_mmi_binary(il, INTRIN_MMI_PEXTLW, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Pextub:
      emit_mmi_binary(il, INTRIN_MMI_PEXTUB, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Pextuh:
      emit_mmi_binary(il, INTRIN_MMI_PEXTUH, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Pextuw:
      emit_mmi_binary(il, INTRIN_MMI_PEXTUW, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Ppacb:
      emit_mmi_binary(il, INTRIN_MMI_PPACB, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Ppach:
      emit_mmi_binary(il, INTRIN_MMI_PPACH, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Ppacw:
      emit_mmi_binary(il, INTRIN_MMI_PPACW, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Pext5:
      emit_mmi_unary(il, INTRIN_MMI_PEXT5, insn.rd, insn.rt);
      return true;
    case MipsOp::Ppac5:
      emit_mmi_unary(il, INTRIN_MMI_PPAC5, insn.rd, insn.rt);
      return true;
    case MipsOp::Pinth:
      emit_mmi_binary(il, INTRIN_MMI_PINTH, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Pinteh:
      emit_mmi_binary(il, INTRIN_MMI_PINTEH, insn.rd, insn.rs, insn.rt);
      return true;
    case MipsOp::Pexeh:
      emit_mmi_unary(il, INTRIN_MMI_PEXEH, insn.rd, insn.rt);
      return true;
    case MipsOp::Pexew:
      emit_mmi_unary(il, INTRIN_MMI_PEXEW, insn.rd, insn.rt);
      return true;
    case MipsOp::Pexch:
      emit_mmi_unary(il, INTRIN_MMI_PEXCH, insn.rd, insn.rt);
      return true;
    case MipsOp::Pexcw:
      emit_mmi_unary(il, INTRIN_MMI_PEXCW, insn.rd, insn.rt);
      return true;
    case MipsOp::Prevh:
      emit_mmi_unary(il, INTRIN_MMI_PREVH, insn.rd, insn.rt);
      return true;
    case MipsOp::Prot3w:
      emit_mmi_unary(il, INTRIN_MMI_PROT3W, insn.rd, insn.rt);
      return true;
    case MipsOp::Pcpyh:
      emit_mmi_unary(il, INTRIN_MMI_PCPYH, insn.rd, insn.rt);
      return true;
    case MipsOp::Psllh:
      emit_mmi_shift_imm(il, INTRIN_MMI_PSLLH, insn.rd, insn.rt, insn.sa);
      return true;
    case MipsOp::Psrlh:
      emit_mmi_shift_imm(il, INTRIN_MMI_PSRLH, insn.rd, insn.rt, insn.sa);
      return true;
    case MipsOp::Psrah:
      emit_mmi_shift_imm(il, INTRIN_MMI_PSRAH, insn.rd, insn.rt, insn.sa);
      return true;
    case MipsOp::Psllw:
      emit_mmi_shift_imm(il, INTRIN_MMI_PSLLW, insn.rd, insn.rt, insn.sa);
      return true;
    case MipsOp::Psrlw:
      emit_mmi_shift_imm(il, INTRIN_MMI_PSRLW, insn.rd, insn.rt, insn.sa);
      return true;
    case MipsOp::Psraw:
      emit_mmi_shift_imm(il, INTRIN_MMI_PSRAW, insn.rd, insn.rt, insn.sa);
      return true;
    case MipsOp::Psllvw:
      emit_mmi_binary(il, INTRIN_MMI_PSLLVW, insn.rd, insn.rt, insn.rs);
      return true;
    case MipsOp::Psrlvw:
      emit_mmi_binary(il, INTRIN_MMI_PSRLVW, insn.rd, insn.rt, insn.rs);
      return true;
    case MipsOp::Psravw:
      emit_mmi_binary(il, INTRIN_MMI_PSRAVW, insn.rd, insn.rt, insn.rs);
      return true;
    case MipsOp::Qfsrv: {
      if (insn.rd == REG_ZERO) {
        il.AddInstruction(il.Nop());
        return true;
      }
      ExprId a = read_qword(il, insn.rs, 0);
      ExprId b = read_qword(il, insn.rt, 2);
      il.AddInstruction(
          il.Intrinsic({RegisterOrFlag::Register(LLIL_TEMP(4))}, INTRIN_MMI_QFSRV, {a, b, il.Register(4, REG_SA)}));
      write_qword_from_temp(il, insn.rd, LLIL_TEMP(4));
      return true;
    }
    case MipsOp::Pmultw:
      emit_mmi_mul_acc(il, INTRIN_MMI_PMULTW, insn.rd, insn.rs, insn.rt, false);
      return true;
    case MipsOp::Pmultuw:
      emit_mmi_mul_acc(il, INTRIN_MMI_PMULTUW, insn.rd, insn.rs, insn.rt, false);
      return true;
    case MipsOp::Pmulth:
      emit_mmi_mul_acc(il, INTRIN_MMI_PMULTH, insn.rd, insn.rs, insn.rt, false);
      return true;
    case MipsOp::Pmaddw:
      emit_mmi_mul_acc(il, INTRIN_MMI_PMADDW, insn.rd, insn.rs, insn.rt, true);
      return true;
    case MipsOp::Pmadduw:
      emit_mmi_mul_acc(il, INTRIN_MMI_PMADDUW, insn.rd, insn.rs, insn.rt, true);
      return true;
    case MipsOp::Pmaddh:
      emit_mmi_mul_acc(il, INTRIN_MMI_PMADDH, insn.rd, insn.rs, insn.rt, true);
      return true;
    case MipsOp::Pmsubw:
      emit_mmi_mul_acc(il, INTRIN_MMI_PMSUBW, insn.rd, insn.rs, insn.rt, true);
      return true;
    case MipsOp::Pmsubh:
      emit_mmi_mul_acc(il, INTRIN_MMI_PMSUBH, insn.rd, insn.rs, insn.rt, true);
      return true;
    case MipsOp::Phmadh:
      emit_mmi_mul_acc(il, INTRIN_MMI_PHMADH, insn.rd, insn.rs, insn.rt, false);
      return true;
    case MipsOp::Phmsbh:
      emit_mmi_mul_acc(il, INTRIN_MMI_PHMSBH, insn.rd, insn.rs, insn.rt, false);
      return true;
    case MipsOp::Pdivw:
      emit_mmi_div(il, INTRIN_MMI_PDIVW, insn.rs, insn.rt);
      return true;
    case MipsOp::Pdivuw:
      emit_mmi_div(il, INTRIN_MMI_PDIVUW, insn.rs, insn.rt);
      return true;
    case MipsOp::Pdivbw:
      emit_mmi_div(il, INTRIN_MMI_PDIVBW, insn.rs, insn.rt);
      return true;
    default:
      return false;
  }
}

// ============================================================================
// R5900 VU0 COP2 MACRO LIFTER
// ============================================================================
bool lift_r5900_cop2(const MipsInsn& insn, uint64_t, LowLevelILFunction& il) {
  const uint8_t mask = insn.dest_mask;
  auto lane_on = [&](uint8_t l) { return (mask & (8u >> l)) != 0; };

  // Helper: evaluate 4 masked lanes into temps 0..3, then write to dst (vf or vacc) — aliasing-safe!
  auto apply_vec = [&](bool to_acc, uint8_t dst_vf, auto&& lane_fn) {
    if (mask == 0 || (!to_acc && dst_vf == 0)) {
      il.AddInstruction(il.Nop());
      return;
    }
    for (uint8_t l = 0; l < 4; ++l) {
      if (lane_on(l)) {
        il.AddInstruction(il.SetRegister(4, LLIL_TEMP(l), lane_fn(l)));
      }
    }
    for (uint8_t l = 0; l < 4; ++l) {
      if (!lane_on(l)) continue;
      if (to_acc)
        il.AddInstruction(il.SetRegister(4, vacc_lane(l), il.Register(4, LLIL_TEMP(l))));
      else
        write_vf(il, dst_vf, l, il.Register(4, LLIL_TEMP(l)));
    }
  };

  auto apply_fminmax = [&](uint32_t intrin, uint8_t dst_vf, auto&& rhs_fn) {
    if (mask == 0 || dst_vf == 0) {
      il.AddInstruction(il.Nop());
      return;
    }
    for (uint8_t l = 0; l < 4; ++l) {
      if (lane_on(l)) {
        il.AddInstruction(
            il.Intrinsic({RegisterOrFlag::Register(LLIL_TEMP(l))}, intrin, {read_vf(il, insn.rd, l), rhs_fn(l)}));
      }
    }
    for (uint8_t l = 0; l < 4; ++l) {
      if (lane_on(l)) write_vf(il, dst_vf, l, il.Register(4, LLIL_TEMP(l)));
    }
  };

  switch (insn.op) {
    case MipsOp::Lqc2: {
      if (insn.rt == 0) {
        il.AddInstruction(il.Nop());
        return true;
      }
      if (insn.rs == REG_SP) {
        const int32_t aligned_off = insn.simm & ~0xF;
        for (uint8_t l = 0; l < 4; ++l) {
          const int32_t o = aligned_off + static_cast<int32_t>(l) * 4;
          ExprId a = (o == 0) ? il.Register(8, REG_SP) : il.Add(8, il.Register(8, REG_SP), il.Const(8, sext64(o)));
          write_vf(il, insn.rt, l, il.Load(4, a));
        }
        return true;
      }
      ExprId base = (insn.rs == REG_ZERO)
                        ? il.ConstPointer(4, static_cast<uint32_t>(insn.simm))
                        : il.LowPart(4, il.Add(8, read_gpr64(il, insn.rs), il.Const(8, sext64(insn.simm))));
      il.AddInstruction(il.SetRegister(4, LLIL_TEMP(0), il.And(4, base, il.Const(4, ~0xFu))));
      for (uint8_t l = 0; l < 4; ++l) {
        ExprId a =
            (l == 0) ? il.Register(4, LLIL_TEMP(0)) : il.Add(4, il.Register(4, LLIL_TEMP(0)), il.Const(4, l * 4));
        write_vf(il, insn.rt, l, il.Load(4, a));
      }
      return true;
    }
    case MipsOp::Sqc2: {
      if (insn.rs == REG_SP) {
        const int32_t aligned_off = insn.simm & ~0xF;
        for (uint8_t l = 0; l < 4; ++l) {
          const int32_t o = aligned_off + static_cast<int32_t>(l) * 4;
          ExprId a = (o == 0) ? il.Register(8, REG_SP) : il.Add(8, il.Register(8, REG_SP), il.Const(8, sext64(o)));
          il.AddInstruction(il.Store(4, a, read_vf(il, insn.rt, l)));
        }
        return true;
      }
      ExprId base = (insn.rs == REG_ZERO)
                        ? il.ConstPointer(4, static_cast<uint32_t>(insn.simm))
                        : il.LowPart(4, il.Add(8, read_gpr64(il, insn.rs), il.Const(8, sext64(insn.simm))));
      il.AddInstruction(il.SetRegister(4, LLIL_TEMP(0), il.And(4, base, il.Const(4, ~0xFu))));
      for (uint8_t l = 0; l < 4; ++l) {
        ExprId a =
            (l == 0) ? il.Register(4, LLIL_TEMP(0)) : il.Add(4, il.Register(4, LLIL_TEMP(0)), il.Const(4, l * 4));
        il.AddInstruction(il.Store(4, a, read_vf(il, insn.rt, l)));
      }
      return true;
    }
    case MipsOp::Qmfc2:
      if (insn.rt != REG_ZERO) {
        il.AddInstruction(
            il.SetRegister(8, insn.rt,
                           il.Or(8, il.ZeroExtend(8, read_vf(il, insn.rd, 0)),
                                 il.ShiftLeft(8, il.ZeroExtend(8, read_vf(il, insn.rd, 1)), il.Const(4, 32)))));
        il.AddInstruction(
            il.SetRegister(8, gpr_hi(insn.rt),
                           il.Or(8, il.ZeroExtend(8, read_vf(il, insn.rd, 2)),
                                 il.ShiftLeft(8, il.ZeroExtend(8, read_vf(il, insn.rd, 3)), il.Const(4, 32)))));
      } else {
        il.AddInstruction(il.Nop());
      }
      return true;
    case MipsOp::Qmtc2:
      if (insn.rd != 0) {
        write_vf(il, insn.rd, 0, il.LowPart(4, read_gpr64(il, insn.rt)));
        write_vf(il, insn.rd, 1, il.LowPart(4, il.LogicalShiftRight(8, read_gpr64(il, insn.rt), il.Const(4, 32))));
        write_vf(il, insn.rd, 2, il.LowPart(4, read_gpr_hi64(il, insn.rt)));
        write_vf(il, insn.rd, 3, il.LowPart(4, il.LogicalShiftRight(8, read_gpr_hi64(il, insn.rt), il.Const(4, 32))));
      } else {
        il.AddInstruction(il.Nop());
      }
      return true;
    case MipsOp::Cfc2:
      if (insn.rt != REG_ZERO) {
        const uint32_t cr = vu0_ctrl_reg(insn.rd);
        if (insn.rd == 0 || cr == UINT32_MAX) {
          il.AddInstruction(il.SetRegister(8, insn.rt, il.Const(8, 0)));
        } else if (insn.rd < 16) {
          // VU0 integer regs vi1..vi15 are 16-bit and sign-extend from bit 15 on CFC2.
          il.AddInstruction(il.SetRegister(8, insn.rt, il.SignExtend(8, il.LowPart(2, il.Register(4, cr)))));
        } else {
          il.AddInstruction(il.SetRegister(8, insn.rt, il.SignExtend(8, il.Register(4, cr))));
        }
      } else {
        il.AddInstruction(il.Nop());
      }
      return true;
    case MipsOp::Ctc2:
      if (insn.rd != 0) {
        const uint32_t cr = vu0_ctrl_reg(insn.rd);
        if (cr != UINT32_MAX) {
          il.AddInstruction(il.SetRegister(4, cr, read_gpr32(il, insn.rt)));
        } else {
          il.AddInstruction(il.Nop());
        }
      } else {
        il.AddInstruction(il.Nop());
      }
      return true;
    case MipsOp::Vcallms:
      il.AddInstruction(il.Intrinsic({}, INTRIN_VU0_VCALLMS, {il.Const(4, insn.uimm)}));
      return true;
    case MipsOp::Vcallmsr:
      il.AddInstruction(il.Intrinsic({}, INTRIN_VU0_VCALLMSR, {}));
      return true;
    case MipsOp::Vnop:
      il.AddInstruction(il.Nop());
      return true;

    // FMAC vector & broadcast & Q/I ops
    case MipsOp::Vadd:
      apply_vec(false, insn.sa,
                [&](uint8_t l) { return il.FloatAdd(4, read_vf(il, insn.rd, l), read_vf(il, insn.rt, l)); });
      return true;
    case MipsOp::VaddBc:
      apply_vec(false, insn.sa,
                [&](uint8_t l) { return il.FloatAdd(4, read_vf(il, insn.rd, l), read_vf(il, insn.rt, insn.sel)); });
      return true;
    case MipsOp::Vaddq:
      apply_vec(false, insn.sa,
                [&](uint8_t l) { return il.FloatAdd(4, read_vf(il, insn.rd, l), il.Register(4, REG_VQ)); });
      return true;
    case MipsOp::Vaddi:
      apply_vec(false, insn.sa,
                [&](uint8_t l) { return il.FloatAdd(4, read_vf(il, insn.rd, l), il.Register(4, REG_V_I)); });
      return true;
    case MipsOp::Vsub:
      apply_vec(false, insn.sa,
                [&](uint8_t l) { return il.FloatSub(4, read_vf(il, insn.rd, l), read_vf(il, insn.rt, l)); });
      return true;
    case MipsOp::VsubBc:
      apply_vec(false, insn.sa,
                [&](uint8_t l) { return il.FloatSub(4, read_vf(il, insn.rd, l), read_vf(il, insn.rt, insn.sel)); });
      return true;
    case MipsOp::Vsubq:
      apply_vec(false, insn.sa,
                [&](uint8_t l) { return il.FloatSub(4, read_vf(il, insn.rd, l), il.Register(4, REG_VQ)); });
      return true;
    case MipsOp::Vsubi:
      apply_vec(false, insn.sa,
                [&](uint8_t l) { return il.FloatSub(4, read_vf(il, insn.rd, l), il.Register(4, REG_V_I)); });
      return true;
    case MipsOp::Vmul:
      apply_vec(false, insn.sa,
                [&](uint8_t l) { return il.FloatMult(4, read_vf(il, insn.rd, l), read_vf(il, insn.rt, l)); });
      return true;
    case MipsOp::VmulBc:
      apply_vec(false, insn.sa,
                [&](uint8_t l) { return il.FloatMult(4, read_vf(il, insn.rd, l), read_vf(il, insn.rt, insn.sel)); });
      return true;
    case MipsOp::Vmulq:
      apply_vec(false, insn.sa,
                [&](uint8_t l) { return il.FloatMult(4, read_vf(il, insn.rd, l), il.Register(4, REG_VQ)); });
      return true;
    case MipsOp::Vmuli:
      apply_vec(false, insn.sa,
                [&](uint8_t l) { return il.FloatMult(4, read_vf(il, insn.rd, l), il.Register(4, REG_V_I)); });
      return true;
    case MipsOp::Vmadd:
      apply_vec(false, insn.sa, [&](uint8_t l) {
        return il.FloatAdd(4, il.Register(4, vacc_lane(l)),
                           il.FloatMult(4, read_vf(il, insn.rd, l), read_vf(il, insn.rt, l)));
      });
      return true;
    case MipsOp::VmaddBc:
      apply_vec(false, insn.sa, [&](uint8_t l) {
        return il.FloatAdd(4, il.Register(4, vacc_lane(l)),
                           il.FloatMult(4, read_vf(il, insn.rd, l), read_vf(il, insn.rt, insn.sel)));
      });
      return true;
    case MipsOp::Vmaddq:
      apply_vec(false, insn.sa, [&](uint8_t l) {
        return il.FloatAdd(4, il.Register(4, vacc_lane(l)),
                           il.FloatMult(4, read_vf(il, insn.rd, l), il.Register(4, REG_VQ)));
      });
      return true;
    case MipsOp::Vmaddi:
      apply_vec(false, insn.sa, [&](uint8_t l) {
        return il.FloatAdd(4, il.Register(4, vacc_lane(l)),
                           il.FloatMult(4, read_vf(il, insn.rd, l), il.Register(4, REG_V_I)));
      });
      return true;
    case MipsOp::Vmsub:
      apply_vec(false, insn.sa, [&](uint8_t l) {
        return il.FloatSub(4, il.Register(4, vacc_lane(l)),
                           il.FloatMult(4, read_vf(il, insn.rd, l), read_vf(il, insn.rt, l)));
      });
      return true;
    case MipsOp::VmsubBc:
      apply_vec(false, insn.sa, [&](uint8_t l) {
        return il.FloatSub(4, il.Register(4, vacc_lane(l)),
                           il.FloatMult(4, read_vf(il, insn.rd, l), read_vf(il, insn.rt, insn.sel)));
      });
      return true;
    case MipsOp::Vmsubq:
      apply_vec(false, insn.sa, [&](uint8_t l) {
        return il.FloatSub(4, il.Register(4, vacc_lane(l)),
                           il.FloatMult(4, read_vf(il, insn.rd, l), il.Register(4, REG_VQ)));
      });
      return true;
    case MipsOp::Vmsubi:
      apply_vec(false, insn.sa, [&](uint8_t l) {
        return il.FloatSub(4, il.Register(4, vacc_lane(l)),
                           il.FloatMult(4, read_vf(il, insn.rd, l), il.Register(4, REG_V_I)));
      });
      return true;
    case MipsOp::Vmax:
      apply_fminmax(INTRIN_FPU_MAX_S, insn.sa, [&](uint8_t l) { return read_vf(il, insn.rt, l); });
      return true;
    case MipsOp::VmaxBc:
      apply_fminmax(INTRIN_FPU_MAX_S, insn.sa, [&](uint8_t) { return read_vf(il, insn.rt, insn.sel); });
      return true;
    case MipsOp::Vmaxi:
      apply_fminmax(INTRIN_FPU_MAX_S, insn.sa, [&](uint8_t) { return il.Register(4, REG_V_I); });
      return true;
    case MipsOp::Vmini:
      apply_fminmax(INTRIN_FPU_MIN_S, insn.sa, [&](uint8_t l) { return read_vf(il, insn.rt, l); });
      return true;
    case MipsOp::VminiBc:
      apply_fminmax(INTRIN_FPU_MIN_S, insn.sa, [&](uint8_t) { return read_vf(il, insn.rt, insn.sel); });
      return true;
    case MipsOp::Vminii:
      apply_fminmax(INTRIN_FPU_MIN_S, insn.sa, [&](uint8_t) { return il.Register(4, REG_V_I); });
      return true;

    // Cross product ops: vopmula & vopmsub
    case MipsOp::Vopmula: {
      // ACC.xyz = fs.yzx * ft.zxy
      static constexpr uint8_t kS[3] = {1, 2, 0};
      static constexpr uint8_t kT[3] = {2, 0, 1};
      for (uint8_t l = 0; l < 3; ++l) {
        il.AddInstruction(
            il.SetRegister(4, LLIL_TEMP(l), il.FloatMult(4, read_vf(il, insn.rd, kS[l]), read_vf(il, insn.rt, kT[l]))));
      }
      for (uint8_t l = 0; l < 3; ++l) {
        il.AddInstruction(il.SetRegister(4, vacc_lane(l), il.Register(4, LLIL_TEMP(l))));
      }
      return true;
    }
    case MipsOp::Vopmsub: {
      // fd.xyz = ACC.xyz - (fs.yzx * ft.zxy)
      static constexpr uint8_t kS[3] = {1, 2, 0};
      static constexpr uint8_t kT[3] = {2, 0, 1};
      for (uint8_t l = 0; l < 3; ++l) {
        il.AddInstruction(
            il.SetRegister(4, LLIL_TEMP(l),
                           il.FloatSub(4, il.Register(4, vacc_lane(l)),
                                       il.FloatMult(4, read_vf(il, insn.rd, kS[l]), read_vf(il, insn.rt, kT[l])))));
      }
      for (uint8_t l = 0; l < 3; ++l) write_vf(il, insn.sa, l, il.Register(4, LLIL_TEMP(l)));
      return true;
    }

    // Accumulator writes
    case MipsOp::Vadda:
      apply_vec(true, 0, [&](uint8_t l) { return il.FloatAdd(4, read_vf(il, insn.rd, l), read_vf(il, insn.rt, l)); });
      return true;
    case MipsOp::VaddaBc:
      apply_vec(true, 0,
                [&](uint8_t l) { return il.FloatAdd(4, read_vf(il, insn.rd, l), read_vf(il, insn.rt, insn.sel)); });
      return true;
    case MipsOp::Vaddaq:
      apply_vec(true, 0, [&](uint8_t l) { return il.FloatAdd(4, read_vf(il, insn.rd, l), il.Register(4, REG_VQ)); });
      return true;
    case MipsOp::Vaddai:
      apply_vec(true, 0, [&](uint8_t l) { return il.FloatAdd(4, read_vf(il, insn.rd, l), il.Register(4, REG_V_I)); });
      return true;
    case MipsOp::Vsuba:
      apply_vec(true, 0, [&](uint8_t l) { return il.FloatSub(4, read_vf(il, insn.rd, l), read_vf(il, insn.rt, l)); });
      return true;
    case MipsOp::VsubaBc:
      apply_vec(true, 0,
                [&](uint8_t l) { return il.FloatSub(4, read_vf(il, insn.rd, l), read_vf(il, insn.rt, insn.sel)); });
      return true;
    case MipsOp::Vsubaq:
      apply_vec(true, 0, [&](uint8_t l) { return il.FloatSub(4, read_vf(il, insn.rd, l), il.Register(4, REG_VQ)); });
      return true;
    case MipsOp::Vsubai:
      apply_vec(true, 0, [&](uint8_t l) { return il.FloatSub(4, read_vf(il, insn.rd, l), il.Register(4, REG_V_I)); });
      return true;
    case MipsOp::Vmula:
      apply_vec(true, 0, [&](uint8_t l) { return il.FloatMult(4, read_vf(il, insn.rd, l), read_vf(il, insn.rt, l)); });
      return true;
    case MipsOp::VmulaBc:
      apply_vec(true, 0,
                [&](uint8_t l) { return il.FloatMult(4, read_vf(il, insn.rd, l), read_vf(il, insn.rt, insn.sel)); });
      return true;
    case MipsOp::Vmulaq:
      apply_vec(true, 0, [&](uint8_t l) { return il.FloatMult(4, read_vf(il, insn.rd, l), il.Register(4, REG_VQ)); });
      return true;
    case MipsOp::Vmulai:
      apply_vec(true, 0, [&](uint8_t l) { return il.FloatMult(4, read_vf(il, insn.rd, l), il.Register(4, REG_V_I)); });
      return true;
    case MipsOp::Vmadda:
      apply_vec(true, 0, [&](uint8_t l) {
        return il.FloatAdd(4, il.Register(4, vacc_lane(l)),
                           il.FloatMult(4, read_vf(il, insn.rd, l), read_vf(il, insn.rt, l)));
      });
      return true;
    case MipsOp::VmaddaBc:
      apply_vec(true, 0, [&](uint8_t l) {
        return il.FloatAdd(4, il.Register(4, vacc_lane(l)),
                           il.FloatMult(4, read_vf(il, insn.rd, l), read_vf(il, insn.rt, insn.sel)));
      });
      return true;
    case MipsOp::Vmaddaq:
      apply_vec(true, 0, [&](uint8_t l) {
        return il.FloatAdd(4, il.Register(4, vacc_lane(l)),
                           il.FloatMult(4, read_vf(il, insn.rd, l), il.Register(4, REG_VQ)));
      });
      return true;
    case MipsOp::Vmaddai:
      apply_vec(true, 0, [&](uint8_t l) {
        return il.FloatAdd(4, il.Register(4, vacc_lane(l)),
                           il.FloatMult(4, read_vf(il, insn.rd, l), il.Register(4, REG_V_I)));
      });
      return true;
    case MipsOp::Vmsuba:
      apply_vec(true, 0, [&](uint8_t l) {
        return il.FloatSub(4, il.Register(4, vacc_lane(l)),
                           il.FloatMult(4, read_vf(il, insn.rd, l), read_vf(il, insn.rt, l)));
      });
      return true;
    case MipsOp::VmsubaBc:
      apply_vec(true, 0, [&](uint8_t l) {
        return il.FloatSub(4, il.Register(4, vacc_lane(l)),
                           il.FloatMult(4, read_vf(il, insn.rd, l), read_vf(il, insn.rt, insn.sel)));
      });
      return true;
    case MipsOp::Vmsubaq:
      apply_vec(true, 0, [&](uint8_t l) {
        return il.FloatSub(4, il.Register(4, vacc_lane(l)),
                           il.FloatMult(4, read_vf(il, insn.rd, l), il.Register(4, REG_VQ)));
      });
      return true;
    case MipsOp::Vmsubai:
      apply_vec(true, 0, [&](uint8_t l) {
        return il.FloatSub(4, il.Register(4, vacc_lane(l)),
                           il.FloatMult(4, read_vf(il, insn.rd, l), il.Register(4, REG_V_I)));
      });
      return true;

    // Conversions, ABS, CLIP, Move, Rotate
    case MipsOp::Vitof0:
      apply_vec(false, insn.rt, [&](uint8_t l) { return il.IntToFloat(4, read_vf(il, insn.rd, l)); });
      return true;
    case MipsOp::Vitof4:
    case MipsOp::Vitof12:
    case MipsOp::Vitof15: {
      uint32_t sh = (insn.op == MipsOp::Vitof4) ? 4u : (insn.op == MipsOp::Vitof12) ? 12u : 15u;
      for (uint8_t l = 0; l < 4; ++l) {
        if (lane_on(l)) {
          il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(LLIL_TEMP(l))}, INTRIN_VU0_ITOF,
                                         {read_vf(il, insn.rd, l), il.Const(4, sh)}));
        }
      }
      for (uint8_t l = 0; l < 4; ++l)
        if (lane_on(l)) write_vf(il, insn.rt, l, il.Register(4, LLIL_TEMP(l)));
      return true;
    }
    case MipsOp::Vftoi0:
      apply_vec(false, insn.rt, [&](uint8_t l) { return il.FloatToInt(4, read_vf(il, insn.rd, l)); });
      return true;
    case MipsOp::Vftoi4:
    case MipsOp::Vftoi12:
    case MipsOp::Vftoi15: {
      uint32_t sh = (insn.op == MipsOp::Vftoi4) ? 4u : (insn.op == MipsOp::Vftoi12) ? 12u : 15u;
      for (uint8_t l = 0; l < 4; ++l) {
        if (lane_on(l)) {
          il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(LLIL_TEMP(l))}, INTRIN_VU0_FTOI,
                                         {read_vf(il, insn.rd, l), il.Const(4, sh)}));
        }
      }
      for (uint8_t l = 0; l < 4; ++l)
        if (lane_on(l)) write_vf(il, insn.rt, l, il.Register(4, LLIL_TEMP(l)));
      return true;
    }
    case MipsOp::Vabs:
      apply_vec(false, insn.rt, [&](uint8_t l) { return il.FloatAbs(4, read_vf(il, insn.rd, l)); });
      return true;
    case MipsOp::Vclipw:
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(REG_VCLIP)}, INTRIN_VU0_CLIPW,
                                     {read_vf(il, insn.rd, 0), read_vf(il, insn.rd, 1), read_vf(il, insn.rd, 2),
                                      read_vf(il, insn.rt, 3), il.Register(4, REG_VCLIP)}));
      return true;
    case MipsOp::Vmove:
      apply_vec(false, insn.rt, [&](uint8_t l) { return read_vf(il, insn.rd, l); });
      return true;
    case MipsOp::Vmr32:
      // Rotate right 32b: x=y, y=z, z=w, w=x
      apply_vec(false, insn.rt, [&](uint8_t l) { return read_vf(il, insn.rd, (l + 1u) & 3u); });
      return true;

    // VU0 Data Memory loads/stores (pre-decrement on d, post-increment on i!)
    case MipsOp::Vlqi: {
      il.AddInstruction(il.SetRegister(4, LLIL_TEMP(0), vu0_data_addr(il, insn.rd)));
      for (uint8_t l = 0; l < 4; ++l) {
        if (lane_on(l)) {
          write_vf(il, insn.rt, l, il.Load(4, il.Add(4, il.Register(4, LLIL_TEMP(0)), il.Const(4, l * 4))));
        }
      }
      write_vi(il, insn.rd, il.Add(4, read_vi(il, insn.rd), il.Const(4, 1)));
      return true;
    }
    case MipsOp::Vsqi: {
      il.AddInstruction(il.SetRegister(4, LLIL_TEMP(0), vu0_data_addr(il, insn.rt)));
      for (uint8_t l = 0; l < 4; ++l) {
        if (lane_on(l)) {
          il.AddInstruction(
              il.Store(4, il.Add(4, il.Register(4, LLIL_TEMP(0)), il.Const(4, l * 4)), read_vf(il, insn.rd, l)));
        }
      }
      write_vi(il, insn.rt, il.Add(4, read_vi(il, insn.rt), il.Const(4, 1)));
      return true;
    }
    case MipsOp::Vlqd: {
      write_vi(il, insn.rd, il.Sub(4, read_vi(il, insn.rd), il.Const(4, 1)));
      il.AddInstruction(il.SetRegister(4, LLIL_TEMP(0), vu0_data_addr(il, insn.rd)));
      for (uint8_t l = 0; l < 4; ++l) {
        if (lane_on(l)) {
          write_vf(il, insn.rt, l, il.Load(4, il.Add(4, il.Register(4, LLIL_TEMP(0)), il.Const(4, l * 4))));
        }
      }
      return true;
    }
    case MipsOp::Vsqd: {
      write_vi(il, insn.rt, il.Sub(4, read_vi(il, insn.rt), il.Const(4, 1)));
      il.AddInstruction(il.SetRegister(4, LLIL_TEMP(0), vu0_data_addr(il, insn.rt)));
      for (uint8_t l = 0; l < 4; ++l) {
        if (lane_on(l)) {
          il.AddInstruction(
              il.Store(4, il.Add(4, il.Register(4, LLIL_TEMP(0)), il.Const(4, l * 4)), read_vf(il, insn.rd, l)));
        }
      }
      return true;
    }
    case MipsOp::Vilwr: {
      il.AddInstruction(il.SetRegister(4, LLIL_TEMP(0), vu0_data_addr(il, insn.rd)));
      for (uint8_t l = 0; l < 4; ++l) {
        if (lane_on(l)) {
          write_vi(il, insn.rt,
                   il.ZeroExtend(4, il.Load(2, il.Add(4, il.Register(4, LLIL_TEMP(0)), il.Const(4, l * 4)))));
        }
      }
      return true;
    }
    case MipsOp::Viswr: {
      il.AddInstruction(il.SetRegister(4, LLIL_TEMP(0), vu0_data_addr(il, insn.rd)));
      for (uint8_t l = 0; l < 4; ++l) {
        if (lane_on(l)) {
          // ISWR writes low 16b of vi and zeroes upper 16b of the 32-bit lane!
          il.AddInstruction(
              il.Store(4, il.Add(4, il.Register(4, LLIL_TEMP(0)), il.Const(4, l * 4)), read_vi(il, insn.rt)));
        }
      }
      return true;
    }

    // FDIV (Q), Integer ALU, Move Int/Float, PRNG (R)
    case MipsOp::Vdiv:
      il.AddInstruction(
          il.SetRegister(4, REG_VQ, il.FloatDiv(4, read_vf(il, insn.rd, insn.fsf), read_vf(il, insn.rt, insn.ftf))));
      return true;
    case MipsOp::Vsqrt:
      il.AddInstruction(il.SetRegister(4, REG_VQ, il.FloatSqrt(4, il.FloatAbs(4, read_vf(il, insn.rt, insn.ftf)))));
      return true;
    case MipsOp::Vrsqrt:
      il.AddInstruction(il.SetRegister(4, REG_VQ,
                                       il.FloatDiv(4, read_vf(il, insn.rd, insn.fsf),
                                                   il.FloatSqrt(4, il.FloatAbs(4, read_vf(il, insn.rt, insn.ftf))))));
      return true;
    case MipsOp::Vwaitq:
      il.AddInstruction(il.Intrinsic({}, INTRIN_VU0_VWAITQ, {}));
      return true;
    case MipsOp::Vmtir:
      write_vi(il, insn.rt, read_vf(il, insn.rd, insn.fsf));
      return true;
    case MipsOp::Vmfir: {
      il.AddInstruction(il.SetRegister(4, LLIL_TEMP(4), il.SignExtend(4, il.LowPart(2, read_vi(il, insn.rd)))));
      apply_vec(false, insn.rt, [&](uint8_t) { return il.Register(4, LLIL_TEMP(4)); });
      return true;
    }
    case MipsOp::Viadd:
      write_vi(il, insn.sa, il.Add(4, read_vi(il, insn.rd), read_vi(il, insn.rt)));
      return true;
    case MipsOp::Visub:
      write_vi(il, insn.sa, il.Sub(4, read_vi(il, insn.rd), read_vi(il, insn.rt)));
      return true;
    case MipsOp::Viaddi:
      write_vi(il, insn.rt, il.Add(4, read_vi(il, insn.rd), il.Const(4, static_cast<uint32_t>(insn.simm))));
      return true;
    case MipsOp::Viand:
      write_vi(il, insn.sa, il.And(4, read_vi(il, insn.rd), read_vi(il, insn.rt)));
      return true;
    case MipsOp::Vior:
      write_vi(il, insn.sa, il.Or(4, read_vi(il, insn.rd), read_vi(il, insn.rt)));
      return true;
    case MipsOp::Vrnext:
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(REG_VR)}, INTRIN_VU0_RNEXT, {il.Register(4, REG_VR)}));
      apply_vec(false, insn.rt, [&](uint8_t) { return il.Register(4, REG_VR); });
      return true;
    case MipsOp::Vrget:
      apply_vec(false, insn.rt, [&](uint8_t) { return il.Register(4, REG_VR); });
      return true;
    case MipsOp::Vrinit:
      il.AddInstruction(
          il.Intrinsic({RegisterOrFlag::Register(REG_VR)}, INTRIN_VU0_RINIT, {read_vf(il, insn.rd, insn.fsf)}));
      return true;
    case MipsOp::Vrxor:
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(REG_VR)}, INTRIN_VU0_RXOR,
                                     {il.Register(4, REG_VR), read_vf(il, insn.rd, insn.fsf)}));
      return true;
    default:
      return false;
  }
}

}  // namespace ps2psp::mips
