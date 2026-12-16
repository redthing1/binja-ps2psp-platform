#include <array>
#include <cstring>

#include "lowlevelilinstruction.h"
#include "vu/vu_types.hpp"

using namespace BinaryNinja;

namespace ps2psp::vu {

namespace {

// Disjoint fixed-width temp layout so Upper, Lower, Branch, and VI_BACKUP never collide or mix widths:
// LLIL_TEMP(0..3)   = upper result lanes [x, y, z, w] (4B)
// LLIL_TEMP(4..7)   = lower VF result lanes [x, y, z, w] (4B)
// LLIL_TEMP(8)      = lower 2B VI / status scalar (ALWAYS 2B!)
// LLIL_TEMP(9)      = lower 4B memory address (ALWAYS 4B!)
// LLIL_TEMP(10)     = lower 2B auto-inc/dec VI new value (ALWAYS 2B!)
// LLIL_TEMP(12)     = lower 4B float / clip / isw scalar (ALWAYS 4B!)
// LLIL_TEMP(20)     = branch condition snapshot (1B, preserved across delay slot)
// LLIL_TEMP(21)     = branch target snapshot (4B, preserved across delay slot)
// LLIL_TEMP(22)     = VI_BACKUP stale vi value (2B, preserved from T-1 into branch at T)
constexpr uint32_t kTempUpperRes = LLIL_TEMP(0);
constexpr uint32_t kTempLowerVf = LLIL_TEMP(4);
constexpr uint32_t kTempLowerVi = LLIL_TEMP(8);
constexpr uint32_t kTempLowerAddr = LLIL_TEMP(9);
constexpr uint32_t kTempLowerViPost = LLIL_TEMP(10);
constexpr uint32_t kTempLowerF32 = LLIL_TEMP(12);
constexpr uint32_t kTempBranchCond = LLIL_TEMP(20);
constexpr uint32_t kTempBranchTarget = LLIL_TEMP(21);
constexpr uint32_t kTempViBackup = LLIL_TEMP(22);

ExprId read_vf(LowLevelILFunction& il, uint8_t vf, uint8_t lane) {
  vf &= 31u;
  lane &= 3u;
  if (vf == 0) {
    return il.FloatConstSingle(lane == 3 ? 1.0f : 0.0f);
  }
  return il.Register(4, vf_reg(vf, lane));
}

ExprId read_vi(LowLevelILFunction& il, uint8_t vi) {
  vi &= 15u;
  if (vi == 0) return il.Const(2, 0);
  return il.Register(2, vi_reg(vi));
}

ExprId read_vi_for_branch(LowLevelILFunction& il, uint8_t vi, uint8_t stale_vi) {
  vi &= 15u;
  if (vi == 0) return il.Const(2, 0);
  if (stale_vi != 0 && vi == stale_vi) return il.Register(2, kTempViBackup);
  return il.Register(2, vi_reg(vi));
}

// Compute VU Data Memory byte address: vu_data_base + (((sext16(vi) + simm) * 16) & mask)
ExprId vu_mem_addr_base(LowLevelILFunction& il, ExprId vi_expr, int32_t simm, uint64_t pkt_addr,
                        const VuFnCtx* fn_ctx) {
  ExprId idx = il.SignExtend(4, vi_expr);
  if (simm != 0) {
    idx = il.Add(4, idx, il.Const(4, static_cast<uint32_t>(simm)));
  }
  ExprId off = il.And(4, il.ShiftLeft(4, idx, il.Const(4, 4)), il.Const(4, vu_effective_mem_mask(pkt_addr, fn_ctx)));
  return il.Add(4, il.Register(4, VU_REG_DATA_BASE), off);
}

ExprId vu_mem_lane_addr(LowLevelILFunction& il, ExprId base_expr, uint8_t lane) {
  if (lane == 0) return base_expr;
  return il.Add(4, base_expr, il.Const(4, static_cast<uint32_t>(lane) * 4u));
}

// Compute VU micro-memory byte target from 16-bit packet index vi[is]: base | ((vi[is] * 8) & mask)
ExprId vu_indirect_target(LowLevelILFunction& il, uint8_t is_vi, uint64_t pkt_addr, const VuFnCtx* fn_ctx) {
  const uint64_t mask = vu_effective_mem_mask(pkt_addr, fn_ctx);
  const uint64_t base = pkt_addr & ~mask;
  ExprId off = il.And(4, il.ShiftLeft(4, il.ZeroExtend(4, read_vi(il, is_vi)), il.Const(4, 3)), il.Const(4, mask));
  return (base == 0) ? off : il.Or(4, il.Const(4, base), off);
}

bool vu_delay_writes_vi(const VuPacket* delay_pkt, uint8_t vi_idx) {
  vi_idx &= 15u;
  if (!delay_pkt || vi_idx == 0 || delay_pkt->upper.i_bit) return false;
  if (vu_lower_vi_backup_reg(delay_pkt->lower) == vi_idx) return true;
  if ((delay_pkt->lower.op == VuLowerOp::Bal || delay_pkt->lower.op == VuLowerOp::Jalr) &&
      (delay_pkt->lower.it & 15u) == vi_idx) {
    return true;
  }
  return false;
}

bool vu_delay_clobbers_branch_cond(const VuLowerInsn& br, const VuPacket* delay_pkt) {
  if (!delay_pkt) return false;
  switch (br.op) {
    case VuLowerOp::Ibeq:
    case VuLowerOp::Ibne:
      return vu_delay_writes_vi(delay_pkt, br.is) || vu_delay_writes_vi(delay_pkt, br.it);
    case VuLowerOp::Ibltz:
    case VuLowerOp::Ibgtz:
    case VuLowerOp::Iblez:
    case VuLowerOp::Ibgez:
      return vu_delay_writes_vi(delay_pkt, br.is);
    default:
      return true;
  }
}

bool lane_enabled(uint8_t dest, uint8_t lane) { return (dest & (8u >> (lane & 3u))) != 0; }

int lane_count(uint8_t dest) {
  int c = 0;
  for (uint8_t l = 0; l < 4; ++l) {
    if (lane_enabled(dest, l)) ++c;
  }
  return c;
}

BNLowLevelILLabel* safe_label_for_addr(LowLevelILFunction& il, uint64_t target) {
  Ref<Architecture> arch = il.GetArchitecture();
  return arch ? il.GetLabelForAddress(arch, target) : nullptr;
}

void safe_set_cur_addr(LowLevelILFunction& il, uint64_t addr) {
  if (Ref<Architecture> arch = il.GetArchitecture()) {
    il.SetCurrentAddress(arch, addr);
  }
}

void emit_jump_to_target(LowLevelILFunction& il, uint64_t target) {
  BNLowLevelILLabel* existing = safe_label_for_addr(il, target);
  if (existing) {
    il.AddInstruction(il.Goto(*existing));
  } else {
    il.AddInstruction(il.Jump(il.ConstPointer(4, target)));
  }
}

bool vu_upper_is_fmac(VuUpperOp op) {
  switch (op) {
    case VuUpperOp::Add: case VuUpperOp::AddBc: case VuUpperOp::AddI: case VuUpperOp::AddQ:
    case VuUpperOp::Sub: case VuUpperOp::SubBc: case VuUpperOp::SubI: case VuUpperOp::SubQ:
    case VuUpperOp::Mul: case VuUpperOp::MulBc: case VuUpperOp::MulI: case VuUpperOp::MulQ:
    case VuUpperOp::Madd: case VuUpperOp::MaddBc: case VuUpperOp::MaddI: case VuUpperOp::MaddQ:
    case VuUpperOp::Msub: case VuUpperOp::MsubBc: case VuUpperOp::MsubI: case VuUpperOp::MsubQ:
    case VuUpperOp::Opmsub:
    case VuUpperOp::Adda: case VuUpperOp::AddaBc: case VuUpperOp::AddaI: case VuUpperOp::AddaQ:
    case VuUpperOp::Suba: case VuUpperOp::SubaBc: case VuUpperOp::SubaI: case VuUpperOp::SubaQ:
    case VuUpperOp::Mula: case VuUpperOp::MulaBc: case VuUpperOp::MulaI: case VuUpperOp::MulaQ:
    case VuUpperOp::Madda: case VuUpperOp::MaddaBc: case VuUpperOp::MaddaI: case VuUpperOp::MaddaQ:
    case VuUpperOp::Msuba: case VuUpperOp::MsubaBc: case VuUpperOp::MsubaI: case VuUpperOp::MsubaQ:
    case VuUpperOp::Opmula:
      return true;
    default:
      return false;
  }
}

bool vu_upper_is_bc(VuUpperOp op) {
  switch (op) {
    case VuUpperOp::AddBc: case VuUpperOp::SubBc: case VuUpperOp::MulBc:
    case VuUpperOp::MaddBc: case VuUpperOp::MsubBc: case VuUpperOp::MaxBc: case VuUpperOp::MiniBc:
      return true;
    default:
      return false;
  }
}

bool vu_upper_reads_i(VuUpperOp op) {
  switch (op) {
    case VuUpperOp::AddI: case VuUpperOp::SubI: case VuUpperOp::MulI:
    case VuUpperOp::MaddI: case VuUpperOp::MsubI: case VuUpperOp::MaxI: case VuUpperOp::MiniI:
    case VuUpperOp::AddaI: case VuUpperOp::SubaI: case VuUpperOp::MulaI:
    case VuUpperOp::MaddaI: case VuUpperOp::MsubaI:
      return true;
    default:
      return false;
  }
}

bool vu_upper_reads_q(VuUpperOp op) {
  switch (op) {
    case VuUpperOp::AddQ: case VuUpperOp::SubQ: case VuUpperOp::MulQ:
    case VuUpperOp::MaddQ: case VuUpperOp::MsubQ:
    case VuUpperOp::AddaQ: case VuUpperOp::SubaQ: case VuUpperOp::MulaQ:
    case VuUpperOp::MaddaQ: case VuUpperOp::MsubaQ:
      return true;
    default:
      return false;
  }
}

bool vu_upper_reads_vf(const VuUpperInsn& u, uint8_t vf) {
  if (vf == 0 || u.op == VuUpperOp::Nop || u.op == VuUpperOp::Invalid) return false;
  if (u.fs == vf) return true;
  switch (u.op) {
    case VuUpperOp::Add: case VuUpperOp::AddBc: case VuUpperOp::Sub: case VuUpperOp::SubBc:
    case VuUpperOp::Mul: case VuUpperOp::MulBc: case VuUpperOp::Madd: case VuUpperOp::MaddBc:
    case VuUpperOp::Msub: case VuUpperOp::MsubBc: case VuUpperOp::Max: case VuUpperOp::MaxBc:
    case VuUpperOp::Mini: case VuUpperOp::MiniBc: case VuUpperOp::Opmsub: case VuUpperOp::Opmula:
    case VuUpperOp::Adda: case VuUpperOp::AddaBc: case VuUpperOp::Suba: case VuUpperOp::SubaBc:
    case VuUpperOp::Mula: case VuUpperOp::MulaBc: case VuUpperOp::Madda: case VuUpperOp::MaddaBc:
    case VuUpperOp::Msuba: case VuUpperOp::MsubaBc: case VuUpperOp::Clipw:
      return u.ft == vf;
    default:
      return false;
  }
}

bool vu_lower_reads_vf(const VuLowerInsn& l, uint8_t vf) {
  if (vf == 0) return false;
  switch (l.op) {
    case VuLowerOp::Move: case VuLowerOp::Mr32: case VuLowerOp::Mtir:
    case VuLowerOp::Sq: case VuLowerOp::Sqi: case VuLowerOp::Sqd:
    case VuLowerOp::Rinit: case VuLowerOp::Rxor:
    case VuLowerOp::Esadd: case VuLowerOp::Ersadd: case VuLowerOp::Eleng: case VuLowerOp::Erleng:
    case VuLowerOp::Eatanxy: case VuLowerOp::Eatanxz: case VuLowerOp::Esum:
    case VuLowerOp::Esqrt: case VuLowerOp::Ersqrt: case VuLowerOp::Ercpr:
    case VuLowerOp::Esin: case VuLowerOp::Eatan: case VuLowerOp::Eexp:
      return l.is == vf;
    case VuLowerOp::Div:
    case VuLowerOp::Rsqrt:
      return l.is == vf || l.it == vf;
    case VuLowerOp::Sqrt:
      return l.it == vf;
    default:
      return false;
  }
}

bool vu_lower_reads_clip(VuLowerOp op) {
  return op == VuLowerOp::Fcand || op == VuLowerOp::Fceq || op == VuLowerOp::Fcor || op == VuLowerOp::Fcget;
}

bool vu_lower_reads_mac(VuLowerOp op) {
  return op == VuLowerOp::Fmand || op == VuLowerOp::Fmor || op == VuLowerOp::Fmeq;
}

bool vu_lower_reads_status(VuLowerOp op) {
  return op == VuLowerOp::Fsand || op == VuLowerOp::Fsor || op == VuLowerOp::Fseq || op == VuLowerOp::Fsset;
}

ExprId eval_upper_lane(const VuUpperInsn& u, uint8_t l, LowLevelILFunction& il) {
  switch (u.op) {
    case VuUpperOp::Add: case VuUpperOp::Adda: return il.FloatAdd(4, read_vf(il, u.fs, l), read_vf(il, u.ft, l));
    case VuUpperOp::AddBc: case VuUpperOp::AddaBc: return il.FloatAdd(4, read_vf(il, u.fs, l), read_vf(il, u.ft, u.bc));
    case VuUpperOp::AddI: case VuUpperOp::AddaI: return il.FloatAdd(4, read_vf(il, u.fs, l), il.Register(4, VU_REG_I));
    case VuUpperOp::AddQ: case VuUpperOp::AddaQ: return il.FloatAdd(4, read_vf(il, u.fs, l), il.Register(4, VU_REG_Q));

    case VuUpperOp::Sub: case VuUpperOp::Suba: return il.FloatSub(4, read_vf(il, u.fs, l), read_vf(il, u.ft, l));
    case VuUpperOp::SubBc: case VuUpperOp::SubaBc: return il.FloatSub(4, read_vf(il, u.fs, l), read_vf(il, u.ft, u.bc));
    case VuUpperOp::SubI: case VuUpperOp::SubaI: return il.FloatSub(4, read_vf(il, u.fs, l), il.Register(4, VU_REG_I));
    case VuUpperOp::SubQ: case VuUpperOp::SubaQ: return il.FloatSub(4, read_vf(il, u.fs, l), il.Register(4, VU_REG_Q));

    case VuUpperOp::Mul: case VuUpperOp::Mula: return il.FloatMult(4, read_vf(il, u.fs, l), read_vf(il, u.ft, l));
    case VuUpperOp::MulBc: case VuUpperOp::MulaBc: return il.FloatMult(4, read_vf(il, u.fs, l), read_vf(il, u.ft, u.bc));
    case VuUpperOp::MulI: case VuUpperOp::MulaI: return il.FloatMult(4, read_vf(il, u.fs, l), il.Register(4, VU_REG_I));
    case VuUpperOp::MulQ: case VuUpperOp::MulaQ: return il.FloatMult(4, read_vf(il, u.fs, l), il.Register(4, VU_REG_Q));

    case VuUpperOp::Madd: case VuUpperOp::Madda:
      return il.FloatAdd(4, il.Register(4, acc_reg(l)), il.FloatMult(4, read_vf(il, u.fs, l), read_vf(il, u.ft, l)));
    case VuUpperOp::MaddBc: case VuUpperOp::MaddaBc:
      return il.FloatAdd(4, il.Register(4, acc_reg(l)), il.FloatMult(4, read_vf(il, u.fs, l), read_vf(il, u.ft, u.bc)));
    case VuUpperOp::MaddI: case VuUpperOp::MaddaI:
      return il.FloatAdd(4, il.Register(4, acc_reg(l)), il.FloatMult(4, read_vf(il, u.fs, l), il.Register(4, VU_REG_I)));
    case VuUpperOp::MaddQ: case VuUpperOp::MaddaQ:
      return il.FloatAdd(4, il.Register(4, acc_reg(l)), il.FloatMult(4, read_vf(il, u.fs, l), il.Register(4, VU_REG_Q)));

    case VuUpperOp::Msub: case VuUpperOp::Msuba:
      return il.FloatSub(4, il.Register(4, acc_reg(l)), il.FloatMult(4, read_vf(il, u.fs, l), read_vf(il, u.ft, l)));
    case VuUpperOp::MsubBc: case VuUpperOp::MsubaBc:
      return il.FloatSub(4, il.Register(4, acc_reg(l)), il.FloatMult(4, read_vf(il, u.fs, l), read_vf(il, u.ft, u.bc)));
    case VuUpperOp::MsubI: case VuUpperOp::MsubaI:
      return il.FloatSub(4, il.Register(4, acc_reg(l)), il.FloatMult(4, read_vf(il, u.fs, l), il.Register(4, VU_REG_I)));
    case VuUpperOp::MsubQ: case VuUpperOp::MsubaQ:
      return il.FloatSub(4, il.Register(4, acc_reg(l)), il.FloatMult(4, read_vf(il, u.fs, l), il.Register(4, VU_REG_Q)));

    case VuUpperOp::Abs: return il.FloatAbs(4, read_vf(il, u.fs, l));

    case VuUpperOp::Itof0: return il.IntToFloat(4, read_vf(il, u.fs, l));
    case VuUpperOp::Itof4: return il.FloatMult(4, il.IntToFloat(4, read_vf(il, u.fs, l)), il.FloatConstSingle(1.0f / 16.0f));
    case VuUpperOp::Itof12: return il.FloatMult(4, il.IntToFloat(4, read_vf(il, u.fs, l)), il.FloatConstSingle(1.0f / 4096.0f));
    case VuUpperOp::Itof15: return il.FloatMult(4, il.IntToFloat(4, read_vf(il, u.fs, l)), il.FloatConstSingle(1.0f / 32768.0f));

    case VuUpperOp::Ftoi0: return il.FloatToInt(4, read_vf(il, u.fs, l));
    case VuUpperOp::Ftoi4: return il.FloatToInt(4, il.FloatMult(4, read_vf(il, u.fs, l), il.FloatConstSingle(16.0f)));
    case VuUpperOp::Ftoi12: return il.FloatToInt(4, il.FloatMult(4, read_vf(il, u.fs, l), il.FloatConstSingle(4096.0f)));
    case VuUpperOp::Ftoi15: return il.FloatToInt(4, il.FloatMult(4, read_vf(il, u.fs, l), il.FloatConstSingle(32768.0f)));
    default: return il.FloatConstSingle(0.0f);
  }
}

struct UpperPlan {
  bool writes_vf = false;
  bool writes_acc = false;
  bool writes_clip = false;
  bool updates_mac = false;
  bool staged = false;
  uint8_t dest_vf = 0;
  uint8_t dest_mask = 0;
};

UpperPlan analyze_upper_plan(const VuUpperInsn& u) {
  UpperPlan plan;
  if (u.op == VuUpperOp::Nop || u.op == VuUpperOp::Invalid) return plan;
  if (u.op == VuUpperOp::Clipw) {
    plan.writes_clip = true;
    return plan;
  }
  if (u.op == VuUpperOp::Opmula || u.op == VuUpperOp::Opmsub) {
    plan.dest_mask = 0xEu;
    plan.updates_mac = true;
    if (u.op == VuUpperOp::Opmula) {
      plan.writes_acc = true;
    } else {
      plan.writes_vf = true;
      plan.dest_vf = u.fd;
    }
    return plan;
  }
  plan.dest_mask = u.dest;
  if (u.dest == 0) {
    // Only FMAC ops clear MAC when dest == 0 (NOT MAX/MINI/ABS/ITOF/FTOI!).
    plan.updates_mac = vu_upper_is_fmac(u.op);
    return plan;
  }
  switch (u.op) {
    case VuUpperOp::Adda: case VuUpperOp::AddaBc: case VuUpperOp::AddaI: case VuUpperOp::AddaQ:
    case VuUpperOp::Suba: case VuUpperOp::SubaBc: case VuUpperOp::SubaI: case VuUpperOp::SubaQ:
    case VuUpperOp::Mula: case VuUpperOp::MulaBc: case VuUpperOp::MulaI: case VuUpperOp::MulaQ:
    case VuUpperOp::Madda: case VuUpperOp::MaddaBc: case VuUpperOp::MaddaI: case VuUpperOp::MaddaQ:
    case VuUpperOp::Msuba: case VuUpperOp::MsubaBc: case VuUpperOp::MsubaI: case VuUpperOp::MsubaQ:
      plan.writes_acc = true;
      plan.updates_mac = true;
      break;
    case VuUpperOp::Abs:
    case VuUpperOp::Itof0: case VuUpperOp::Itof4: case VuUpperOp::Itof12: case VuUpperOp::Itof15:
    case VuUpperOp::Ftoi0: case VuUpperOp::Ftoi4: case VuUpperOp::Ftoi12: case VuUpperOp::Ftoi15:
      plan.writes_vf = true;
      plan.dest_vf = u.ft;
      plan.updates_mac = false;
      break;
    case VuUpperOp::Max: case VuUpperOp::MaxBc: case VuUpperOp::MaxI:
    case VuUpperOp::Mini: case VuUpperOp::MiniBc: case VuUpperOp::MiniI:
      plan.writes_vf = true;
      plan.dest_vf = u.fd;
      plan.updates_mac = false;
      break;
    default:
      plan.writes_vf = true;
      plan.dest_vf = u.fd;
      plan.updates_mac = true;
      break;
  }
  return plan;
}

bool upper_has_self_hazard(const VuUpperInsn& u, const UpperPlan& plan) {
  if (!plan.writes_vf || plan.dest_vf == 0) return false;
  if (u.op == VuUpperOp::Opmsub) return u.fd == u.fs || u.fd == u.ft;
  if (vu_upper_is_bc(u.op) && u.fd == u.ft && lane_enabled(plan.dest_mask, u.bc) && lane_count(plan.dest_mask) > 1) {
    return true;
  }
  return false;
}

// Emit Upper directly to architectural regs when `force_stage == false` and no self-hazard / MAC capture needed.
UpperPlan emit_or_stage_upper(const VuUpperInsn& u, bool track_mac, bool force_stage, LowLevelILFunction& il) {
  UpperPlan plan = analyze_upper_plan(u);
  if (!plan.writes_vf && !plan.writes_acc && !plan.writes_clip && !(plan.updates_mac && track_mac)) {
    return plan;
  }
  // Skip dead writes to vf00 unless MAC flags are tracked!
  if (plan.writes_vf && plan.dest_vf == 0 && !(plan.updates_mac && track_mac)) {
    plan.writes_vf = false;
    return plan;
  }

  const bool need_stage =
      force_stage || (plan.updates_mac && track_mac) || upper_has_self_hazard(u, plan);
  plan.staged = need_stage;

  if (u.op == VuUpperOp::Clipw) {
    const uint32_t dst = need_stage ? kTempUpperRes : VU_REG_CLIP;
    il.AddInstruction(il.Intrinsic(
        {RegisterOrFlag::Register(dst)}, VU_INTRIN_CLIPW,
        {il.Register(4, VU_REG_CLIP), read_vf(il, u.fs, 0), read_vf(il, u.fs, 1), read_vf(il, u.fs, 2),
         read_vf(il, u.ft, 3)}));
    return plan;
  }

  if (u.op == VuUpperOp::Opmula || u.op == VuUpperOp::Opmsub) {
    static constexpr uint8_t kA[3] = {1, 2, 0};
    static constexpr uint8_t kB[3] = {2, 0, 1};
    for (uint8_t l = 0; l < 3; ++l) {
      ExprId prod = il.FloatMult(4, read_vf(il, u.fs, kA[l]), read_vf(il, u.ft, kB[l]));
      ExprId val = (u.op == VuUpperOp::Opmsub) ? il.FloatSub(4, il.Register(4, acc_reg(l)), prod) : prod;
      const uint32_t dst = need_stage ? (kTempUpperRes + l) : (plan.writes_acc ? acc_reg(l) : vf_reg(plan.dest_vf, l));
      il.AddInstruction(il.SetRegister(4, dst, val));
    }
    return plan;
  }

  if (plan.dest_mask == 0) return plan;

  const bool is_minmax =
      (u.op == VuUpperOp::Max || u.op == VuUpperOp::MaxBc || u.op == VuUpperOp::MaxI ||
       u.op == VuUpperOp::Mini || u.op == VuUpperOp::MiniBc || u.op == VuUpperOp::MiniI);
  const bool is_max = (u.op == VuUpperOp::Max || u.op == VuUpperOp::MaxBc || u.op == VuUpperOp::MaxI);

  for (uint8_t l = 0; l < 4; ++l) {
    if (!lane_enabled(plan.dest_mask, l)) continue;
    const uint32_t dst = need_stage ? (kTempUpperRes + l) : (plan.writes_acc ? acc_reg(l) : vf_reg(plan.dest_vf, l));
    if (is_minmax) {
      ExprId rhs = (u.op == VuUpperOp::Max || u.op == VuUpperOp::Mini)
                       ? read_vf(il, u.ft, l)
                       : ((u.op == VuUpperOp::MaxBc || u.op == VuUpperOp::MiniBc) ? read_vf(il, u.ft, u.bc)
                                                                                   : il.Register(4, VU_REG_I));
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(dst)}, is_max ? VU_INTRIN_MAX : VU_INTRIN_MIN,
                                     {read_vf(il, u.fs, l), rhs}));
    } else {
      il.AddInstruction(il.SetRegister(4, dst, eval_upper_lane(u, l, il)));
    }
  }
  return plan;
}

void commit_upper(const UpperPlan& up, const VuFnCtx* fn_ctx, LowLevelILFunction& il) {
  const bool track_mac = fn_ctx && (fn_ctx->uses_mac_flags || fn_ctx->uses_status_flags);
  if (up.staged) {
    if (up.writes_vf && up.dest_vf != 0) {
      for (uint8_t l = 0; l < 4; ++l) {
        if (lane_enabled(up.dest_mask, l)) {
          il.AddInstruction(il.SetRegister(4, vf_reg(up.dest_vf, l), il.Register(4, kTempUpperRes + l)));
        }
      }
    } else if (up.writes_acc) {
      for (uint8_t l = 0; l < 4; ++l) {
        if (lane_enabled(up.dest_mask, l)) {
          il.AddInstruction(il.SetRegister(4, acc_reg(l), il.Register(4, kTempUpperRes + l)));
        }
      }
    } else if (up.writes_clip) {
      il.AddInstruction(il.SetRegister(4, VU_REG_CLIP, il.Register(4, kTempUpperRes)));
    }
  }
  if (up.updates_mac && track_mac) {
    std::vector<ExprId> args;
    args.push_back(il.Const(4, up.dest_mask));
    for (uint8_t l = 0; l < 4; ++l) {
      args.push_back(lane_enabled(up.dest_mask, l) ? il.Register(4, kTempUpperRes + l) : il.FloatConstSingle(0.0f));
    }
    il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(VU_REG_MAC)}, VU_INTRIN_UPDATE_MAC, args));
    if (fn_ctx->uses_status_flags) {
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(VU_REG_STATUS)}, VU_INTRIN_UPDATE_STATUS,
                                     {il.Register(2, VU_REG_STATUS), il.Register(2, VU_REG_MAC)}));
    }
  }
}

enum class LowerCommitKind : uint8_t {
  None = 0,
  Loi,
  VfDest,
  VfDestWithViPost,
  ViPostOnly,
  StoreVf,
  StoreVfWithViPost,
  ViDest,
  StoreVi32,
  RegQ,
  RegP,
  RegR,
  RegClip,
  RegStatusSticky,
  Xgkick,
  Waitq,
  Waitp,
};

struct LowerPlan {
  LowerCommitKind kind = LowerCommitKind::None;
  uint8_t dest_vf = 0;
  uint8_t dest_vi = 0;
  uint8_t post_vi = 0;
  uint8_t dest_mask = 0;
  uint32_t loi_bits = 0;
  bool updates_div_status = false;
  bool direct_done = false;
};

// Emit Lower directly (when `direct == true`) or stage into disjoint typed temps (when `direct == false`).
LowerPlan emit_or_stage_lower(const VuLowerInsn& l, uint64_t pkt_addr, const VuFnCtx* fn_ctx, bool waw_suppress_vf,
                              bool track_status, bool direct, LowLevelILFunction& il) {
  LowerPlan plan;

  auto emit_vi = [&](uint8_t dst_vi, ExprId expr) {
    dst_vi &= 15u;
    if (dst_vi == 0) return;
    if (direct) {
      il.AddInstruction(il.SetRegister(2, vi_reg(dst_vi), expr));
      plan.direct_done = true;
    } else {
      il.AddInstruction(il.SetRegister(2, kTempLowerVi, expr));
      plan.kind = LowerCommitKind::ViDest;
      plan.dest_vi = dst_vi;
    }
  };

  auto emit_div_status = [&]() {
    if (track_status) {
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(VU_REG_STATUS)}, VU_INTRIN_UPDATE_DIV_STATUS,
                                     {il.Register(2, VU_REG_STATUS), il.Register(4, VU_REG_Q)}));
    }
  };

  switch (l.op) {
    case VuLowerOp::Nop:
    case VuLowerOp::Invalid:
    case VuLowerOp::B:
    case VuLowerOp::Bal:
    case VuLowerOp::Jr:
    case VuLowerOp::Jalr:
    case VuLowerOp::Ibeq:
    case VuLowerOp::Ibne:
    case VuLowerOp::Ibltz:
    case VuLowerOp::Ibgtz:
    case VuLowerOp::Iblez:
    case VuLowerOp::Ibgez:
      return plan;

    case VuLowerOp::Loi:
      if (direct) {
        il.AddInstruction(il.SetRegister(4, VU_REG_I, il.FloatConstRaw(4, l.uimm)));
        plan.direct_done = true;
      } else {
        plan.kind = LowerCommitKind::Loi;
        plan.loi_bits = l.uimm;
      }
      return plan;

    case VuLowerOp::Move: {
      if (waw_suppress_vf || l.it == 0 || l.dest == 0) return plan;
      for (uint8_t i = 0; i < 4; ++i) {
        if (lane_enabled(l.dest, i)) {
          il.AddInstruction(il.SetRegister(4, direct ? vf_reg(l.it, i) : (kTempLowerVf + i), read_vf(il, l.is, i)));
        }
      }
      if (direct) {
        plan.direct_done = true;
      } else {
        plan.kind = LowerCommitKind::VfDest;
        plan.dest_vf = l.it;
        plan.dest_mask = l.dest;
      }
      return plan;
    }

    case VuLowerOp::Mr32: {
      if (waw_suppress_vf || l.it == 0 || l.dest == 0) return plan;
      static constexpr uint8_t kSrc[4] = {1, 2, 3, 0};
      const bool self_alias = (l.it == l.is) && (lane_count(l.dest) > 1);
      const bool use_direct = direct && !self_alias;
      for (uint8_t i = 0; i < 4; ++i) {
        if (lane_enabled(l.dest, i)) {
          il.AddInstruction(
              il.SetRegister(4, use_direct ? vf_reg(l.it, i) : (kTempLowerVf + i), read_vf(il, l.is, kSrc[i])));
        }
      }
      if (use_direct) {
        plan.direct_done = true;
      } else if (direct) {
        for (uint8_t i = 0; i < 4; ++i) {
          if (lane_enabled(l.dest, i)) {
            il.AddInstruction(il.SetRegister(4, vf_reg(l.it, i), il.Register(4, kTempLowerVf + i)));
          }
        }
        plan.direct_done = true;
      } else {
        plan.kind = LowerCommitKind::VfDest;
        plan.dest_vf = l.it;
        plan.dest_mask = l.dest;
      }
      return plan;
    }

    case VuLowerOp::Mfir: {
      if (waw_suppress_vf || l.it == 0 || l.dest == 0) return plan;
      if (direct && lane_count(l.dest) == 1) {
        for (uint8_t i = 0; i < 4; ++i) {
          if (lane_enabled(l.dest, i)) {
            il.AddInstruction(il.SetRegister(4, vf_reg(l.it, i), il.SignExtend(4, read_vi(il, l.is))));
          }
        }
        plan.direct_done = true;
        return plan;
      }
      il.AddInstruction(il.SetRegister(4, kTempLowerF32, il.SignExtend(4, read_vi(il, l.is))));
      for (uint8_t i = 0; i < 4; ++i) {
        if (lane_enabled(l.dest, i)) {
          il.AddInstruction(
              il.SetRegister(4, direct ? vf_reg(l.it, i) : (kTempLowerVf + i), il.Register(4, kTempLowerF32)));
        }
      }
      if (direct) {
        plan.direct_done = true;
      } else {
        plan.kind = LowerCommitKind::VfDest;
        plan.dest_vf = l.it;
        plan.dest_mask = l.dest;
      }
      return plan;
    }

    case VuLowerOp::Mtir:
      emit_vi(l.it, il.LowPart(2, read_vf(il, l.is, l.fsf)));
      return plan;

    case VuLowerOp::Lq: {
      if (waw_suppress_vf || l.it == 0 || l.dest == 0) return plan;
      const int nlanes = lane_count(l.dest);
      if (direct && nlanes == 1) {
        for (uint8_t i = 0; i < 4; ++i) {
          if (lane_enabled(l.dest, i)) {
            ExprId a = vu_mem_lane_addr(il, vu_mem_addr_base(il, read_vi(il, l.is), l.simm, pkt_addr, fn_ctx), i);
            il.AddInstruction(il.SetRegister(4, vf_reg(l.it, i), il.Load(4, a)));
          }
        }
        plan.direct_done = true;
        return plan;
      }
      il.AddInstruction(il.SetRegister(4, kTempLowerAddr, vu_mem_addr_base(il, read_vi(il, l.is), l.simm, pkt_addr, fn_ctx)));
      for (uint8_t i = 0; i < 4; ++i) {
        if (lane_enabled(l.dest, i)) {
          il.AddInstruction(il.SetRegister(
              4, direct ? vf_reg(l.it, i) : (kTempLowerVf + i),
              il.Load(4, vu_mem_lane_addr(il, il.Register(4, kTempLowerAddr), i))));
        }
      }
      if (direct) {
        plan.direct_done = true;
      } else {
        plan.kind = LowerCommitKind::VfDest;
        plan.dest_vf = l.it;
        plan.dest_mask = l.dest;
      }
      return plan;
    }

    case VuLowerOp::Lqi:
    case VuLowerOp::Lqd: {
      const uint8_t base_vi = l.is & 15u;
      const bool skip_vf = waw_suppress_vf || l.it == 0 || l.dest == 0;
      if (skip_vf) {
        if (base_vi == 0) return plan;
        ExprId next_vi = (l.op == VuLowerOp::Lqi) ? il.Add(2, read_vi(il, base_vi), il.Const(2, 1))
                                                  : il.Sub(2, read_vi(il, base_vi), il.Const(2, 1));
        if (direct) {
          il.AddInstruction(il.SetRegister(2, vi_reg(base_vi), next_vi));
          plan.direct_done = true;
        } else {
          il.AddInstruction(il.SetRegister(2, kTempLowerViPost, next_vi));
          plan.kind = LowerCommitKind::ViPostOnly;
          plan.post_vi = base_vi;
        }
        return plan;
      }

      if (l.op == VuLowerOp::Lqd && base_vi != 0) {
        ExprId dec_vi = il.Sub(2, read_vi(il, base_vi), il.Const(2, 1));
        if (direct) {
          il.AddInstruction(il.SetRegister(2, vi_reg(base_vi), dec_vi));
          il.AddInstruction(il.SetRegister(4, kTempLowerAddr, vu_mem_addr_base(il, read_vi(il, base_vi), 0, pkt_addr, fn_ctx)));
        } else {
          il.AddInstruction(il.SetRegister(2, kTempLowerViPost, dec_vi));
          il.AddInstruction(
              il.SetRegister(4, kTempLowerAddr, vu_mem_addr_base(il, il.Register(2, kTempLowerViPost), 0, pkt_addr, fn_ctx)));
        }
      } else {
        il.AddInstruction(il.SetRegister(4, kTempLowerAddr, vu_mem_addr_base(il, read_vi(il, base_vi), 0, pkt_addr, fn_ctx)));
        if (!direct && base_vi != 0) {
          il.AddInstruction(il.SetRegister(2, kTempLowerViPost, il.Add(2, read_vi(il, base_vi), il.Const(2, 1))));
        }
      }
      for (uint8_t i = 0; i < 4; ++i) {
        if (lane_enabled(l.dest, i)) {
          il.AddInstruction(il.SetRegister(
              4, direct ? vf_reg(l.it, i) : (kTempLowerVf + i),
              il.Load(4, vu_mem_lane_addr(il, il.Register(4, kTempLowerAddr), i))));
        }
      }
      if (direct) {
        if (l.op == VuLowerOp::Lqi && base_vi != 0) {
          il.AddInstruction(il.SetRegister(2, vi_reg(base_vi), il.Add(2, read_vi(il, base_vi), il.Const(2, 1))));
        }
        plan.direct_done = true;
      } else {
        plan.kind = LowerCommitKind::VfDestWithViPost;
        plan.dest_vf = l.it;
        plan.post_vi = base_vi;
        plan.dest_mask = l.dest;
      }
      return plan;
    }

    case VuLowerOp::Sq: {
      if (l.dest == 0) return plan;
      if (direct && lane_count(l.dest) == 1) {
        for (uint8_t i = 0; i < 4; ++i) {
          if (lane_enabled(l.dest, i)) {
            ExprId a = vu_mem_lane_addr(il, vu_mem_addr_base(il, read_vi(il, l.it), l.simm, pkt_addr, fn_ctx), i);
            il.AddInstruction(il.Store(4, a, read_vf(il, l.is, i)));
          }
        }
        plan.direct_done = true;
        return plan;
      }
      il.AddInstruction(il.SetRegister(4, kTempLowerAddr, vu_mem_addr_base(il, read_vi(il, l.it), l.simm, pkt_addr, fn_ctx)));
      if (direct) {
        for (uint8_t i = 0; i < 4; ++i) {
          if (lane_enabled(l.dest, i)) {
            il.AddInstruction(
                il.Store(4, vu_mem_lane_addr(il, il.Register(4, kTempLowerAddr), i), read_vf(il, l.is, i)));
          }
        }
        plan.direct_done = true;
      } else {
        for (uint8_t i = 0; i < 4; ++i) {
          if (lane_enabled(l.dest, i)) {
            il.AddInstruction(il.SetRegister(4, kTempLowerVf + i, read_vf(il, l.is, i)));
          }
        }
        plan.kind = LowerCommitKind::StoreVf;
        plan.dest_mask = l.dest;
      }
      return plan;
    }

    case VuLowerOp::Sqi:
    case VuLowerOp::Sqd: {
      const uint8_t base_vi = l.it & 15u;
      if (l.op == VuLowerOp::Sqd && base_vi != 0) {
        ExprId dec_vi = il.Sub(2, read_vi(il, base_vi), il.Const(2, 1));
        if (direct) {
          il.AddInstruction(il.SetRegister(2, vi_reg(base_vi), dec_vi));
          if (l.dest != 0) {
            il.AddInstruction(il.SetRegister(4, kTempLowerAddr, vu_mem_addr_base(il, read_vi(il, base_vi), 0, pkt_addr, fn_ctx)));
          }
        } else {
          il.AddInstruction(il.SetRegister(2, kTempLowerViPost, dec_vi));
          if (l.dest != 0) {
            il.AddInstruction(
                il.SetRegister(4, kTempLowerAddr, vu_mem_addr_base(il, il.Register(2, kTempLowerViPost), 0, pkt_addr, fn_ctx)));
          }
        }
      } else {
        if (l.dest != 0) {
          il.AddInstruction(il.SetRegister(4, kTempLowerAddr, vu_mem_addr_base(il, read_vi(il, base_vi), 0, pkt_addr, fn_ctx)));
        }
        if (!direct && base_vi != 0) {
          il.AddInstruction(il.SetRegister(2, kTempLowerViPost, il.Add(2, read_vi(il, base_vi), il.Const(2, 1))));
        }
      }
      if (direct) {
        for (uint8_t i = 0; i < 4; ++i) {
          if (lane_enabled(l.dest, i)) {
            il.AddInstruction(
                il.Store(4, vu_mem_lane_addr(il, il.Register(4, kTempLowerAddr), i), read_vf(il, l.is, i)));
          }
        }
        if (l.op == VuLowerOp::Sqi && base_vi != 0) {
          il.AddInstruction(il.SetRegister(2, vi_reg(base_vi), il.Add(2, read_vi(il, base_vi), il.Const(2, 1))));
        }
        plan.direct_done = (l.dest != 0 || base_vi != 0);
      } else {
        for (uint8_t i = 0; i < 4; ++i) {
          if (lane_enabled(l.dest, i)) {
            il.AddInstruction(il.SetRegister(4, kTempLowerVf + i, read_vf(il, l.is, i)));
          }
        }
        plan.kind = LowerCommitKind::StoreVfWithViPost;
        plan.post_vi = base_vi;
        plan.dest_mask = l.dest;
      }
      return plan;
    }

    case VuLowerOp::Ilw:
    case VuLowerOp::Ilwr: {
      const uint8_t dst_vi = l.it & 15u;
      if (dst_vi == 0 || l.dest == 0) return plan;
      const int32_t off = (l.op == VuLowerOp::Ilw) ? l.simm : 0;
      uint8_t chosen = 0;
      for (uint8_t i = 0; i < 4; ++i) {
        if (lane_enabled(l.dest, i)) chosen = i;
      }
      ExprId a = vu_mem_lane_addr(il, vu_mem_addr_base(il, read_vi(il, l.is), off, pkt_addr, fn_ctx), chosen);
      emit_vi(dst_vi, il.Load(2, a));
      return plan;
    }

    case VuLowerOp::Isw:
    case VuLowerOp::Iswr: {
      if (l.dest == 0) return plan;
      const int32_t off = (l.op == VuLowerOp::Isw) ? l.simm : 0;
      if (direct && lane_count(l.dest) == 1) {
        for (uint8_t i = 0; i < 4; ++i) {
          if (lane_enabled(l.dest, i)) {
            ExprId a = vu_mem_lane_addr(il, vu_mem_addr_base(il, read_vi(il, l.is), off, pkt_addr, fn_ctx), i);
            il.AddInstruction(il.Store(4, a, il.ZeroExtend(4, read_vi(il, l.it))));
          }
        }
        plan.direct_done = true;
        return plan;
      }
      il.AddInstruction(il.SetRegister(4, kTempLowerAddr, vu_mem_addr_base(il, read_vi(il, l.is), off, pkt_addr, fn_ctx)));
      il.AddInstruction(il.SetRegister(4, kTempLowerF32, il.ZeroExtend(4, read_vi(il, l.it))));
      if (direct) {
        for (uint8_t i = 0; i < 4; ++i) {
          if (lane_enabled(l.dest, i)) {
            il.AddInstruction(
                il.Store(4, vu_mem_lane_addr(il, il.Register(4, kTempLowerAddr), i), il.Register(4, kTempLowerF32)));
          }
        }
        plan.direct_done = true;
      } else {
        plan.kind = LowerCommitKind::StoreVi32;
        plan.dest_mask = l.dest;
      }
      return plan;
    }

    case VuLowerOp::Iadd: emit_vi(l.id, il.Add(2, read_vi(il, l.is), read_vi(il, l.it))); return plan;
    case VuLowerOp::Isub: emit_vi(l.id, il.Sub(2, read_vi(il, l.is), read_vi(il, l.it))); return plan;
    case VuLowerOp::Iand: emit_vi(l.id, il.And(2, read_vi(il, l.is), read_vi(il, l.it))); return plan;
    case VuLowerOp::Ior: emit_vi(l.id, il.Or(2, read_vi(il, l.is), read_vi(il, l.it))); return plan;
    case VuLowerOp::Iaddi:
      emit_vi(l.it, il.Add(2, read_vi(il, l.is), il.Const(2, static_cast<uint16_t>(l.simm))));
      return plan;
    case VuLowerOp::Iaddiu:
      emit_vi(l.it, il.Add(2, read_vi(il, l.is), il.Const(2, static_cast<uint16_t>(l.uimm))));
      return plan;
    case VuLowerOp::Isubiu:
      emit_vi(l.it, il.Sub(2, read_vi(il, l.is), il.Const(2, static_cast<uint16_t>(l.uimm))));
      return plan;

    case VuLowerOp::Div: {
      ExprId e = il.FloatDiv(4, read_vf(il, l.is, l.fsf), read_vf(il, l.it, l.ftf));
      if (direct) {
        il.AddInstruction(il.SetRegister(4, VU_REG_Q, e));
        emit_div_status();
        plan.direct_done = true;
      } else {
        il.AddInstruction(il.SetRegister(4, kTempLowerF32, e));
        plan.kind = LowerCommitKind::RegQ;
        plan.updates_div_status = true;
      }
      return plan;
    }
    case VuLowerOp::Sqrt: {
      ExprId e = il.FloatSqrt(4, il.FloatAbs(4, read_vf(il, l.it, l.ftf)));
      if (direct) {
        il.AddInstruction(il.SetRegister(4, VU_REG_Q, e));
        emit_div_status();
        plan.direct_done = true;
      } else {
        il.AddInstruction(il.SetRegister(4, kTempLowerF32, e));
        plan.kind = LowerCommitKind::RegQ;
        plan.updates_div_status = true;
      }
      return plan;
    }
    case VuLowerOp::Rsqrt: {
      ExprId e = il.FloatDiv(4, read_vf(il, l.is, l.fsf), il.FloatSqrt(4, il.FloatAbs(4, read_vf(il, l.it, l.ftf))));
      if (direct) {
        il.AddInstruction(il.SetRegister(4, VU_REG_Q, e));
        emit_div_status();
        plan.direct_done = true;
      } else {
        il.AddInstruction(il.SetRegister(4, kTempLowerF32, e));
        plan.kind = LowerCommitKind::RegQ;
        plan.updates_div_status = true;
      }
      return plan;
    }
    case VuLowerOp::Waitq:
      if (direct) {
        il.AddInstruction(il.Intrinsic({}, VU_INTRIN_WAITQ, {}));
        plan.direct_done = true;
      } else {
        plan.kind = LowerCommitKind::Waitq;
      }
      return plan;
    case VuLowerOp::Waitp:
      if (direct) {
        il.AddInstruction(il.Intrinsic({}, VU_INTRIN_WAITP, {}));
        plan.direct_done = true;
      } else {
        plan.kind = LowerCommitKind::Waitp;
      }
      return plan;

    case VuLowerOp::Rnext:
      if (direct) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(VU_REG_R)}, VU_INTRIN_RNEXT, {il.Register(4, VU_REG_R)}));
        if (!waw_suppress_vf && l.it != 0) {
          for (uint8_t i = 0; i < 4; ++i) {
            if (lane_enabled(l.dest, i)) {
              il.AddInstruction(il.SetRegister(4, vf_reg(l.it, i), il.Register(4, VU_REG_R)));
            }
          }
        }
        plan.direct_done = true;
      } else {
        il.AddInstruction(
            il.Intrinsic({RegisterOrFlag::Register(kTempLowerF32)}, VU_INTRIN_RNEXT, {il.Register(4, VU_REG_R)}));
        if (!waw_suppress_vf && l.it != 0) {
          for (uint8_t i = 0; i < 4; ++i) {
            if (lane_enabled(l.dest, i)) {
              il.AddInstruction(il.SetRegister(4, kTempLowerVf + i, il.Register(4, kTempLowerF32)));
            }
          }
        }
        plan.kind = LowerCommitKind::VfDest;
        plan.dest_vf = l.it;
        plan.dest_mask = l.dest;
      }
      return plan;
    case VuLowerOp::Rget:
      if (waw_suppress_vf || l.it == 0 || l.dest == 0) return plan;
      for (uint8_t i = 0; i < 4; ++i) {
        if (lane_enabled(l.dest, i)) {
          il.AddInstruction(il.SetRegister(4, direct ? vf_reg(l.it, i) : (kTempLowerVf + i), il.Register(4, VU_REG_R)));
        }
      }
      if (direct) {
        plan.direct_done = true;
      } else {
        plan.kind = LowerCommitKind::VfDest;
        plan.dest_vf = l.it;
        plan.dest_mask = l.dest;
      }
      return plan;
    case VuLowerOp::Rinit:
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(direct ? VU_REG_R : kTempLowerF32)}, VU_INTRIN_RINIT,
                                     {read_vf(il, l.is, l.fsf)}));
      if (direct) plan.direct_done = true;
      else plan.kind = LowerCommitKind::RegR;
      return plan;
    case VuLowerOp::Rxor:
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(direct ? VU_REG_R : kTempLowerF32)}, VU_INTRIN_RXOR,
                                     {il.Register(4, VU_REG_R), read_vf(il, l.is, l.fsf)}));
      if (direct) plan.direct_done = true;
      else plan.kind = LowerCommitKind::RegR;
      return plan;

    // CLIP flags
    case VuLowerOp::Fcset:
      if (direct) {
        il.AddInstruction(il.SetRegister(4, VU_REG_CLIP, il.Const(4, l.uimm & 0xFFFFFFu)));
        plan.direct_done = true;
      } else {
        il.AddInstruction(il.SetRegister(4, kTempLowerF32, il.Const(4, l.uimm & 0xFFFFFFu)));
        plan.kind = LowerCommitKind::RegClip;
      }
      return plan;
    case VuLowerOp::Fcand: {
      ExprId masked =
          il.And(4, il.And(4, il.Register(4, VU_REG_CLIP), il.Const(4, 0xFFFFFFu)), il.Const(4, l.uimm & 0xFFFFFFu));
      emit_vi(1, il.BoolToInt(2, il.CompareNotEqual(4, masked, il.Const(4, 0))));
      return plan;
    }
    case VuLowerOp::Fceq: {
      ExprId clip24 = il.And(4, il.Register(4, VU_REG_CLIP), il.Const(4, 0xFFFFFFu));
      emit_vi(1, il.BoolToInt(2, il.CompareEqual(4, clip24, il.Const(4, l.uimm & 0xFFFFFFu))));
      return plan;
    }
    case VuLowerOp::Fcor: {
      ExprId ored =
          il.Or(4, il.And(4, il.Register(4, VU_REG_CLIP), il.Const(4, 0xFFFFFFu)), il.Const(4, l.uimm & 0xFFFFFFu));
      emit_vi(1, il.BoolToInt(2, il.CompareEqual(4, ored, il.Const(4, 0xFFFFFFu))));
      return plan;
    }
    case VuLowerOp::Fcget:
      emit_vi(l.it, il.LowPart(2, il.And(4, il.Register(4, VU_REG_CLIP), il.Const(4, 0xFFFu))));
      return plan;

    // Status flags (12-bit; fsset writes ONLY sticky [11:6])
    case VuLowerOp::Fsset: {
      ExprId val = il.Or(2, il.Const(2, static_cast<uint16_t>(l.uimm & 0xFC0u)),
                         il.And(2, il.Register(2, VU_REG_STATUS), il.Const(2, 0x3Fu)));
      if (direct) {
        il.AddInstruction(il.SetRegister(2, VU_REG_STATUS, val));
        plan.direct_done = true;
      } else {
        il.AddInstruction(il.SetRegister(2, kTempLowerVi, val));
        plan.kind = LowerCommitKind::RegStatusSticky;
      }
      return plan;
    }
    case VuLowerOp::Fsand:
      emit_vi(l.it, il.And(2, il.And(2, il.Register(2, VU_REG_STATUS), il.Const(2, 0xFFFu)),
                           il.Const(2, static_cast<uint16_t>(l.uimm & 0xFFFu))));
      return plan;
    case VuLowerOp::Fsor:
      emit_vi(l.it, il.Or(2, il.And(2, il.Register(2, VU_REG_STATUS), il.Const(2, 0xFFFu)),
                          il.Const(2, static_cast<uint16_t>(l.uimm & 0xFFFu))));
      return plan;
    case VuLowerOp::Fseq: {
      ExprId st12 = il.And(2, il.Register(2, VU_REG_STATUS), il.Const(2, 0xFFFu));
      emit_vi(l.it, il.BoolToInt(2, il.CompareEqual(2, st12, il.Const(2, static_cast<uint16_t>(l.uimm & 0xFFFu)))));
      return plan;
    }

    // MAC flags (16-bit)
    case VuLowerOp::Fmand: emit_vi(l.it, il.And(2, il.Register(2, VU_REG_MAC), read_vi(il, l.is))); return plan;
    case VuLowerOp::Fmor: emit_vi(l.it, il.Or(2, il.Register(2, VU_REG_MAC), read_vi(il, l.is))); return plan;
    case VuLowerOp::Fmeq:
      emit_vi(l.it, il.BoolToInt(2, il.CompareEqual(2, il.Register(2, VU_REG_MAC), read_vi(il, l.is))));
      return plan;

    // VU1 VIF / GIF / EFU
    case VuLowerOp::Mfp:
      if (waw_suppress_vf || l.it == 0 || l.dest == 0) return plan;
      for (uint8_t i = 0; i < 4; ++i) {
        if (lane_enabled(l.dest, i)) {
          il.AddInstruction(il.SetRegister(4, direct ? vf_reg(l.it, i) : (kTempLowerVf + i), il.Register(4, VU_REG_P)));
        }
      }
      if (direct) plan.direct_done = true;
      else {
        plan.kind = LowerCommitKind::VfDest;
        plan.dest_vf = l.it;
        plan.dest_mask = l.dest;
      }
      return plan;
    case VuLowerOp::Xtop: emit_vi(l.it, il.Register(2, VU_REG_TOP)); return plan;
    case VuLowerOp::Xitop: emit_vi(l.it, il.Register(2, VU_REG_ITOP)); return plan;
    case VuLowerOp::Xgkick:
      if (direct) {
        il.AddInstruction(il.Intrinsic({}, VU_INTRIN_XGKICK, {vu_mem_addr_base(il, read_vi(il, l.is), 0, pkt_addr, fn_ctx)}));
        plan.direct_done = true;
      } else {
        il.AddInstruction(il.SetRegister(4, kTempLowerAddr, vu_mem_addr_base(il, read_vi(il, l.is), 0, pkt_addr, fn_ctx)));
        plan.kind = LowerCommitKind::Xgkick;
      }
      return plan;

    case VuLowerOp::Esadd:
    case VuLowerOp::Ersadd:
    case VuLowerOp::Eleng:
    case VuLowerOp::Erleng: {
      // Fresh leaf expressions per operand (zero ExprId DAG reuse!).
      ExprId sum = il.FloatAdd(
          4,
          il.FloatAdd(4, il.FloatMult(4, read_vf(il, l.is, 0), read_vf(il, l.is, 0)),
                      il.FloatMult(4, read_vf(il, l.is, 1), read_vf(il, l.is, 1))),
          il.FloatMult(4, read_vf(il, l.is, 2), read_vf(il, l.is, 2)));
      ExprId res = sum;
      if (l.op == VuLowerOp::Ersadd) res = il.FloatDiv(4, il.FloatConstSingle(1.0f), sum);
      else if (l.op == VuLowerOp::Eleng) res = il.FloatSqrt(4, sum);
      else if (l.op == VuLowerOp::Erleng) res = il.FloatDiv(4, il.FloatConstSingle(1.0f), il.FloatSqrt(4, sum));
      il.AddInstruction(il.SetRegister(4, direct ? VU_REG_P : kTempLowerF32, res));
      if (direct) plan.direct_done = true;
      else plan.kind = LowerCommitKind::RegP;
      return plan;
    }
    case VuLowerOp::Esum: {
      ExprId sum = il.FloatAdd(4, il.FloatAdd(4, read_vf(il, l.is, 0), read_vf(il, l.is, 1)),
                               il.FloatAdd(4, read_vf(il, l.is, 2), read_vf(il, l.is, 3)));
      il.AddInstruction(il.SetRegister(4, direct ? VU_REG_P : kTempLowerF32, sum));
      if (direct) plan.direct_done = true;
      else plan.kind = LowerCommitKind::RegP;
      return plan;
    }
    case VuLowerOp::Esqrt:
      il.AddInstruction(il.SetRegister(4, direct ? VU_REG_P : kTempLowerF32, il.FloatSqrt(4, read_vf(il, l.is, l.fsf))));
      if (direct) plan.direct_done = true;
      else plan.kind = LowerCommitKind::RegP;
      return plan;
    case VuLowerOp::Ersqrt:
      il.AddInstruction(il.SetRegister(
          4, direct ? VU_REG_P : kTempLowerF32,
          il.FloatDiv(4, il.FloatConstSingle(1.0f), il.FloatSqrt(4, read_vf(il, l.is, l.fsf)))));
      if (direct) plan.direct_done = true;
      else plan.kind = LowerCommitKind::RegP;
      return plan;
    case VuLowerOp::Ercpr:
      il.AddInstruction(il.SetRegister(4, direct ? VU_REG_P : kTempLowerF32,
                                       il.FloatDiv(4, il.FloatConstSingle(1.0f), read_vf(il, l.is, l.fsf))));
      if (direct) plan.direct_done = true;
      else plan.kind = LowerCommitKind::RegP;
      return plan;
    case VuLowerOp::Esin:
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(direct ? VU_REG_P : kTempLowerF32)}, VU_INTRIN_ESIN,
                                     {read_vf(il, l.is, l.fsf)}));
      if (direct) plan.direct_done = true;
      else plan.kind = LowerCommitKind::RegP;
      return plan;
    case VuLowerOp::Eatan:
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(direct ? VU_REG_P : kTempLowerF32)}, VU_INTRIN_EATAN,
                                     {read_vf(il, l.is, l.fsf)}));
      if (direct) plan.direct_done = true;
      else plan.kind = LowerCommitKind::RegP;
      return plan;
    case VuLowerOp::Eatanxy:
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(direct ? VU_REG_P : kTempLowerF32)}, VU_INTRIN_EATAN,
                                     {il.FloatDiv(4, read_vf(il, l.is, 1), read_vf(il, l.is, 0))}));
      if (direct) plan.direct_done = true;
      else plan.kind = LowerCommitKind::RegP;
      return plan;
    case VuLowerOp::Eatanxz:
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(direct ? VU_REG_P : kTempLowerF32)}, VU_INTRIN_EATAN,
                                     {il.FloatDiv(4, read_vf(il, l.is, 2), read_vf(il, l.is, 0))}));
      if (direct) plan.direct_done = true;
      else plan.kind = LowerCommitKind::RegP;
      return plan;
    case VuLowerOp::Eexp:
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(direct ? VU_REG_P : kTempLowerF32)}, VU_INTRIN_EEXP,
                                     {read_vf(il, l.is, l.fsf)}));
      if (direct) plan.direct_done = true;
      else plan.kind = LowerCommitKind::RegP;
      return plan;
  }
  return plan;
}

void commit_staged_lower(const VuPacket& pkt, const LowerPlan& lp, bool waw_suppress_lower_vf, bool track_status,
                         LowLevelILFunction& il) {
  switch (lp.kind) {
    case LowerCommitKind::None:
      break;
    case LowerCommitKind::Loi:
      il.AddInstruction(il.SetRegister(4, VU_REG_I, il.FloatConstRaw(4, lp.loi_bits)));
      break;
    case LowerCommitKind::VfDest:
      if (pkt.lower.op == VuLowerOp::Rnext) {
        il.AddInstruction(il.SetRegister(4, VU_REG_R, il.Register(4, kTempLowerF32)));
      }
      if (!waw_suppress_lower_vf && lp.dest_vf != 0) {
        for (uint8_t l = 0; l < 4; ++l) {
          if (lane_enabled(lp.dest_mask, l)) {
            il.AddInstruction(il.SetRegister(4, vf_reg(lp.dest_vf, l), il.Register(4, kTempLowerVf + l)));
          }
        }
      }
      break;
    case LowerCommitKind::VfDestWithViPost:
      if (!waw_suppress_lower_vf && lp.dest_vf != 0) {
        for (uint8_t l = 0; l < 4; ++l) {
          if (lane_enabled(lp.dest_mask, l)) {
            il.AddInstruction(il.SetRegister(4, vf_reg(lp.dest_vf, l), il.Register(4, kTempLowerVf + l)));
          }
        }
      }
      if (lp.post_vi != 0) {
        il.AddInstruction(il.SetRegister(2, vi_reg(lp.post_vi), il.Register(2, kTempLowerViPost)));
      }
      break;
    case LowerCommitKind::ViPostOnly:
      if (lp.post_vi != 0) {
        il.AddInstruction(il.SetRegister(2, vi_reg(lp.post_vi), il.Register(2, kTempLowerViPost)));
      }
      break;
    case LowerCommitKind::StoreVf:
      for (uint8_t l = 0; l < 4; ++l) {
        if (lane_enabled(lp.dest_mask, l)) {
          il.AddInstruction(
              il.Store(4, vu_mem_lane_addr(il, il.Register(4, kTempLowerAddr), l), il.Register(4, kTempLowerVf + l)));
        }
      }
      break;
    case LowerCommitKind::StoreVfWithViPost:
      for (uint8_t l = 0; l < 4; ++l) {
        if (lane_enabled(lp.dest_mask, l)) {
          il.AddInstruction(
              il.Store(4, vu_mem_lane_addr(il, il.Register(4, kTempLowerAddr), l), il.Register(4, kTempLowerVf + l)));
        }
      }
      if (lp.post_vi != 0) {
        il.AddInstruction(il.SetRegister(2, vi_reg(lp.post_vi), il.Register(2, kTempLowerViPost)));
      }
      break;
    case LowerCommitKind::ViDest:
      if (lp.dest_vi != 0) {
        il.AddInstruction(il.SetRegister(2, vi_reg(lp.dest_vi), il.Register(2, kTempLowerVi)));
      }
      break;
    case LowerCommitKind::StoreVi32:
      for (uint8_t l = 0; l < 4; ++l) {
        if (lane_enabled(lp.dest_mask, l)) {
          il.AddInstruction(
              il.Store(4, vu_mem_lane_addr(il, il.Register(4, kTempLowerAddr), l), il.Register(4, kTempLowerF32)));
        }
      }
      break;
    case LowerCommitKind::RegQ:
      il.AddInstruction(il.SetRegister(4, VU_REG_Q, il.Register(4, kTempLowerF32)));
      if (lp.updates_div_status && track_status) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(VU_REG_STATUS)}, VU_INTRIN_UPDATE_DIV_STATUS,
                                       {il.Register(2, VU_REG_STATUS), il.Register(4, VU_REG_Q)}));
      }
      break;
    case LowerCommitKind::RegP:
      il.AddInstruction(il.SetRegister(4, VU_REG_P, il.Register(4, kTempLowerF32)));
      break;
    case LowerCommitKind::RegR:
      il.AddInstruction(il.SetRegister(4, VU_REG_R, il.Register(4, kTempLowerF32)));
      break;
    case LowerCommitKind::RegClip:
      il.AddInstruction(il.SetRegister(4, VU_REG_CLIP, il.Register(4, kTempLowerF32)));
      break;
    case LowerCommitKind::RegStatusSticky:
      il.AddInstruction(il.SetRegister(2, VU_REG_STATUS, il.Register(2, kTempLowerVi)));
      break;
    case LowerCommitKind::Xgkick:
      il.AddInstruction(il.Intrinsic({}, VU_INTRIN_XGKICK, {il.Register(4, kTempLowerAddr)}));
      break;
    case LowerCommitKind::Waitq:
      il.AddInstruction(il.Intrinsic({}, VU_INTRIN_WAITQ, {}));
      break;
    case LowerCommitKind::Waitp:
      il.AddInstruction(il.Intrinsic({}, VU_INTRIN_WAITP, {}));
      break;
  }
}

void lift_nonbranch_body(const VuPacket& pkt, const VuFnCtx* fn_ctx, LowLevelILFunction& il) {
  const size_t before = il.GetInstructionCount();

  // If this packet feeds a VI_BACKUP hazard into the branch at addr+8, save OLD viK first!
  if (fn_ctx) {
    if (auto it = fn_ctx->vi_backup_save.find(pkt.addr); it != fn_ctx->vi_backup_save.end() && it->second != 0) {
      il.AddInstruction(il.SetRegister(2, kTempViBackup, read_vi(il, it->second)));
    }
  }

  const bool track_mac = fn_ctx && (fn_ctx->uses_mac_flags || fn_ctx->uses_status_flags);
  const bool track_status = fn_ctx && fn_ctx->uses_status_flags;

  // Full-register WAW hazard: Upper writes vfN AND Lower writes same vfN -> discard Lower's vfN write!
  uint8_t upper_vf = 0, lower_vf = 0;
  const bool upper_has_vf = vu_upper_writes_vf(pkt.upper, upper_vf);
  const bool lower_has_vf = vu_lower_writes_vf(pkt.lower, lower_vf);
  const bool waw_suppress_lower_vf = upper_has_vf && lower_has_vf && (upper_vf == lower_vf);

  const UpperPlan up_info = analyze_upper_plan(pkt.upper);

  // Exact dependency analysis between Upper and Lower slots so non-conflicting packets emit zero temps!
  const bool upper_writes_for_lower =
      (upper_has_vf && vu_lower_reads_vf(pkt.lower, upper_vf)) ||
      (up_info.writes_clip && vu_lower_reads_clip(pkt.lower.op)) ||
      (up_info.updates_mac && track_mac && (vu_lower_reads_mac(pkt.lower.op) || vu_lower_reads_status(pkt.lower.op)));

  const bool lower_writes_for_upper =
      (lower_has_vf && !waw_suppress_lower_vf && vu_upper_reads_vf(pkt.upper, lower_vf)) ||
      (pkt.lower.op == VuLowerOp::Loi && vu_upper_reads_i(pkt.upper.op)) ||
      ((pkt.lower.op == VuLowerOp::Div || pkt.lower.op == VuLowerOp::Sqrt || pkt.lower.op == VuLowerOp::Rsqrt) &&
       vu_upper_reads_q(pkt.upper.op)) ||
      (pkt.lower.op == VuLowerOp::Fcset && up_info.writes_clip);

  // Special WAW status/clip ordering: if Upper FMAC updates status AND Lower is Fsset, Fsset sets sticky [11:6]
  // while Upper FMAC sets live [5:0] and ORs into sticky [11:6] — running Lower (Fsset) first handles that cleanly!
  const bool status_both = (up_info.updates_mac && track_status && pkt.lower.op == VuLowerOp::Fsset);
  const bool clip_both = (up_info.writes_clip && pkt.lower.op == VuLowerOp::Fcset);

  if (!upper_writes_for_lower && !status_both && !clip_both) {
    // Fast path A: Upper doesn't touch anything Lower reads -> emit Upper directly, then Lower directly!
    const UpperPlan up = emit_or_stage_upper(pkt.upper, track_mac, false, il);
    commit_upper(up, fn_ctx, il);
    emit_or_stage_lower(pkt.lower, pkt.addr, fn_ctx, waw_suppress_lower_vf, track_status, true, il);
  } else if (!lower_writes_for_upper && !clip_both) {
    // Fast path B: Lower doesn't touch anything Upper reads -> emit Lower directly first, then Upper directly!
    emit_or_stage_lower(pkt.lower, pkt.addr, fn_ctx, waw_suppress_lower_vf, track_status, true, il);
    const UpperPlan up = emit_or_stage_upper(pkt.upper, track_mac, false, il);
    commit_upper(up, fn_ctx, il);
  } else {
    // True cyclic Upper <-> Lower dependency: stage both before committing!
    const UpperPlan up = emit_or_stage_upper(pkt.upper, track_mac, true, il);
    const LowerPlan lp = emit_or_stage_lower(pkt.lower, pkt.addr, fn_ctx, waw_suppress_lower_vf, track_status, false, il);
    commit_upper(up, fn_ctx, il);
    commit_staged_lower(pkt, lp, waw_suppress_lower_vf, track_status, il);
  }

  // Emit an explicit Nop if no IL instruction was generated for a non-branch packet (e.g. nop | nop or vf00 write).
  if (il.GetInstructionCount() == before && pkt.effective_branch == VuBranchKind::None) {
    il.AddInstruction(il.Nop());
  }
}

ExprId vu_branch_cond(const VuLowerInsn& l, uint8_t stale_vi, LowLevelILFunction& il) {
  switch (l.op) {
    case VuLowerOp::Ibeq:
      return il.CompareEqual(2, read_vi_for_branch(il, l.it, stale_vi), read_vi_for_branch(il, l.is, stale_vi));
    case VuLowerOp::Ibne:
      return il.CompareNotEqual(2, read_vi_for_branch(il, l.it, stale_vi), read_vi_for_branch(il, l.is, stale_vi));
    case VuLowerOp::Ibltz:
      return il.CompareSignedLessThan(2, read_vi_for_branch(il, l.is, stale_vi), il.Const(2, 0));
    case VuLowerOp::Ibgtz:
      return il.CompareSignedGreaterThan(2, read_vi_for_branch(il, l.is, stale_vi), il.Const(2, 0));
    case VuLowerOp::Iblez:
      return il.CompareSignedLessEqual(2, read_vi_for_branch(il, l.is, stale_vi), il.Const(2, 0));
    case VuLowerOp::Ibgez:
      return il.CompareSignedGreaterEqual(2, read_vi_for_branch(il, l.is, stale_vi), il.Const(2, 0));
    default:
      return il.Const(1, 0);
  }
}

}  // namespace

bool lift_vu_packet(const VuPacket& pkt, const VuFnCtx* fn_ctx, LowLevelILFunction& il) {
  if (pkt.upper.e_bit || pkt.effective_branch != VuBranchKind::None) {
    return lift_vu_packet_with_delay(pkt, nullptr, fn_ctx, il);
  }
  lift_nonbranch_body(pkt, fn_ctx, il);
  return true;
}

bool lift_vu_packet_with_delay(const VuPacket& pkt, const VuPacket* delay_pkt, const VuFnCtx* fn_ctx,
                               LowLevelILFunction& il) {
  const uint64_t mask = vu_effective_mem_mask(pkt.addr, fn_ctx);
  const uint64_t fallthrough = (pkt.addr & ~mask) | ((pkt.addr + 16) & mask);
  const uint16_t link_idx = static_cast<uint16_t>((fallthrough & mask) >> 3);

  auto emit_delay = [&]() {
    if (!delay_pkt) return;
    safe_set_cur_addr(il, delay_pkt->addr);
    lift_nonbranch_body(*delay_pkt, fn_ctx, il);
    safe_set_cur_addr(il, pkt.addr);
  };

  // E-bit microprogram halt: execute current packet body, execute 1 delay packet, then return!
  if (pkt.upper.e_bit) {
    lift_nonbranch_body(pkt, fn_ctx, il);
    emit_delay();
    il.AddInstruction(il.Return(il.Const(4, 0)));
    return true;
  }

  // Lower-slot branches (Note: Upper half of branch packet executes in parallel BEFORE delay slot!)
  const uint8_t stale_vi =
      (fn_ctx && fn_ctx->vi_backup_use.count(pkt.addr)) ? fn_ctx->vi_backup_use.at(pkt.addr) : 0;

  switch (pkt.effective_branch) {
    case VuBranchKind::Unconditional:
      lift_nonbranch_body(pkt, fn_ctx, il);
      emit_delay();
      emit_jump_to_target(il, pkt.effective_target);
      return true;

    case VuBranchKind::Call: {
      lift_nonbranch_body(pkt, fn_ctx, il);
      const uint8_t link_vi = pkt.lower.it & 15u;
      if (link_vi != 0) {
        // BAL writes wrapped instruction index of packet AFTER delay slot: ((addr + 16) & mask) / 8.
        il.AddInstruction(il.SetRegister(2, vi_reg(link_vi), il.Const(2, link_idx)));
      }
      emit_delay();
      il.AddInstruction(il.Call(il.ConstPointer(4, pkt.effective_target)));
      return true;
    }

    case VuBranchKind::Return:
    case VuBranchKind::IndirectJump: {
      const bool need_snap = vu_delay_writes_vi(delay_pkt, pkt.lower.is);
      if (need_snap) {
        il.AddInstruction(il.SetRegister(4, kTempBranchTarget, vu_indirect_target(il, pkt.lower.is, pkt.addr, fn_ctx)));
      }
      lift_nonbranch_body(pkt, fn_ctx, il);
      emit_delay();
      ExprId target = need_snap ? il.Register(4, kTempBranchTarget) : vu_indirect_target(il, pkt.lower.is, pkt.addr, fn_ctx);
      if (pkt.effective_branch == VuBranchKind::Return) {
        il.AddInstruction(il.Return(target));
      } else {
        il.AddInstruction(il.Jump(target));
      }
      return true;
    }

    case VuBranchKind::IndirectCall: {
      const uint8_t link_vi = pkt.lower.it & 15u;
      const uint8_t src_vi = pkt.lower.is & 15u;
      const bool need_snap = (link_vi != 0 && link_vi == src_vi) || vu_delay_writes_vi(delay_pkt, src_vi);
      if (need_snap) {
        il.AddInstruction(il.SetRegister(4, kTempBranchTarget, vu_indirect_target(il, pkt.lower.is, pkt.addr, fn_ctx)));
      }
      lift_nonbranch_body(pkt, fn_ctx, il);
      if (link_vi != 0) {
        il.AddInstruction(il.SetRegister(2, vi_reg(link_vi), il.Const(2, link_idx)));
      }
      emit_delay();
      ExprId target = need_snap ? il.Register(4, kTempBranchTarget) : vu_indirect_target(il, pkt.lower.is, pkt.addr, fn_ctx);
      il.AddInstruction(il.Call(target));
      return true;
    }

    case VuBranchKind::Conditional: {
      const bool need_snap = (stale_vi != 0) || vu_delay_clobbers_branch_cond(pkt.lower, delay_pkt);
      if (need_snap) {
        // Snapshot condition BEFORE upper & delay-slot execute (honoring VI_BACKUP stale vi if active!).
        il.AddInstruction(il.SetRegister(1, kTempBranchCond, il.BoolToInt(1, vu_branch_cond(pkt.lower, stale_vi, il))));
      }
      lift_nonbranch_body(pkt, fn_ctx, il);
      emit_delay();
      LowLevelILLabel taken_lbl, not_taken_lbl;
      BNLowLevelILLabel* true_existing = safe_label_for_addr(il, pkt.effective_target);
      BNLowLevelILLabel* false_existing = safe_label_for_addr(il, fallthrough);
      ExprId cond = need_snap ? il.CompareNotEqual(1, il.Register(1, kTempBranchCond), il.Const(1, 0))
                              : vu_branch_cond(pkt.lower, 0, il);
      il.AddInstruction(il.If(cond, true_existing ? *true_existing : taken_lbl,
                              false_existing ? *false_existing : not_taken_lbl));
      if (!true_existing) {
        il.MarkLabel(taken_lbl);
        emit_jump_to_target(il, pkt.effective_target);
      }
      if (!false_existing) {
        il.MarkLabel(not_taken_lbl);
        emit_jump_to_target(il, fallthrough);
      }
      return true;
    }

    case VuBranchKind::None:
      break;
  }

  lift_nonbranch_body(pkt, fn_ctx, il);
  return true;
}

}  // namespace ps2psp::vu
