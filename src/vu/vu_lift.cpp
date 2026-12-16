#include <array>
#include <cstring>

#include "lowlevelilinstruction.h"
#include "vu/vu_types.hpp"

using namespace BinaryNinja;

namespace ps2psp::vu {

namespace {

// Fixed temp register layout so Upper, Lower, Branch, and VI_BACKUP never collide across delay slots.
// LLIL_TEMP(0..3)   = upper result lanes [x, y, z, w]
// LLIL_TEMP(4..7)   = lower VF result lanes [x, y, z, w]
// LLIL_TEMP(8)      = lower VI / scalar result / memory address
// LLIL_TEMP(9)      = lower Q / P / R / special result
// LLIL_TEMP(10)     = lower auto-inc/dec VI new value
// LLIL_TEMP(11)     = scratch / clip / temp
// LLIL_TEMP(20)     = branch condition snapshot (preserved across delay slot)
// LLIL_TEMP(21)     = branch target snapshot (preserved across delay slot)
// LLIL_TEMP(22)     = VI_BACKUP stale vi value (preserved from T-1 into branch at T)
constexpr uint32_t kTempUpperRes = LLIL_TEMP(0);
constexpr uint32_t kTempLowerVf = LLIL_TEMP(4);
constexpr uint32_t kTempLowerScalar = LLIL_TEMP(8);
constexpr uint32_t kTempLowerAddr = LLIL_TEMP(9);
constexpr uint32_t kTempLowerViPost = LLIL_TEMP(10);
constexpr uint32_t kTempScratch = LLIL_TEMP(11);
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

// Compute VU Data Memory byte address: vu_data_base + (((sext16(vi) + simm) * 16) & 0x3FFF) + lane * 4
ExprId vu_mem_addr_base(LowLevelILFunction& il, ExprId vi_expr, int32_t simm) {
  ExprId idx = il.SignExtend(4, vi_expr);
  if (simm != 0) {
    idx = il.Add(4, idx, il.Const(4, static_cast<uint32_t>(simm)));
  }
  ExprId off = il.And(4, il.ShiftLeft(4, idx, il.Const(4, 4)), il.Const(4, 0x3FFFu));
  return il.Add(4, il.Register(4, VU_REG_DATA_BASE), off);
}

ExprId vu_mem_lane_addr(LowLevelILFunction& il, ExprId base_expr, uint8_t lane) {
  if (lane == 0) return base_expr;
  return il.Add(4, base_expr, il.Const(4, static_cast<uint32_t>(lane) * 4u));
}

bool lane_enabled(uint8_t dest, uint8_t lane) {
  return (dest & (8u >> (lane & 3u))) != 0;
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

struct UpperPlan {
  bool writes_vf = false;
  bool writes_acc = false;
  bool writes_clip = false;
  bool updates_mac = false;
  uint8_t dest_vf = 0;
  uint8_t dest_mask = 0;
};

// Stage 1A: Evaluate ALL Upper source operands into LLIL_TEMP(0..3) before ANY register writes.
UpperPlan stage_upper(const VuUpperInsn& u, LowLevelILFunction& il) {
  UpperPlan plan;
  if (u.op == VuUpperOp::Nop || u.op == VuUpperOp::Invalid) return plan;

  if (u.op == VuUpperOp::Clipw) {
    // Compute new 24-bit CLIP value into kTempUpperRes + 0.
    il.AddInstruction(il.Intrinsic(
        {RegisterOrFlag::Register(kTempUpperRes)}, VU_INTRIN_CLIPW,
        {il.Register(4, VU_REG_CLIP), read_vf(il, u.fs, 0), read_vf(il, u.fs, 1), read_vf(il, u.fs, 2),
         read_vf(il, u.ft, 3)}));
    plan.writes_clip = true;
    return plan;
  }

  if (u.op == VuUpperOp::Opmula || u.op == VuUpperOp::Opmsub) {
    // Cross product: x = fs.y*ft.z, y = fs.z*ft.x, z = fs.x*ft.y (OPMSUB subtracts from ACC).
    static constexpr uint8_t kA[3] = {1, 2, 0};
    static constexpr uint8_t kB[3] = {2, 0, 1};
    for (uint8_t l = 0; l < 3; ++l) {
      ExprId prod = il.FloatMult(4, read_vf(il, u.fs, kA[l]), read_vf(il, u.ft, kB[l]));
      ExprId val = (u.op == VuUpperOp::Opmsub) ? il.FloatSub(4, il.Register(4, acc_reg(l)), prod) : prod;
      il.AddInstruction(il.SetRegister(4, kTempUpperRes + l, val));
    }
    plan.dest_mask = 0xEu;  // xyz
    plan.updates_mac = true;
    if (u.op == VuUpperOp::Opmula) {
      plan.writes_acc = true;
    } else {
      plan.writes_vf = true;
      plan.dest_vf = u.fd;
    }
    return plan;
  }

  const uint8_t mask = u.dest;
  if (mask == 0) {
    // Even with dest=0, FMAC ops clear MAC to 0!
    plan.dest_mask = 0;
    plan.updates_mac = true;
    return plan;
  }

  auto eval_lane = [&](uint8_t l) -> ExprId {
    ExprId fs_v = read_vf(il, u.fs, l);
    ExprId ft_v = read_vf(il, u.ft, l);
    ExprId bc_v = read_vf(il, u.ft, u.bc);
    ExprId acc_v = il.Register(4, acc_reg(l));
    ExprId reg_i = il.Register(4, VU_REG_I);
    ExprId reg_q = il.Register(4, VU_REG_Q);

    switch (u.op) {
      case VuUpperOp::Add: case VuUpperOp::Adda: return il.FloatAdd(4, fs_v, ft_v);
      case VuUpperOp::AddBc: case VuUpperOp::AddaBc: return il.FloatAdd(4, fs_v, bc_v);
      case VuUpperOp::AddI: case VuUpperOp::AddaI: return il.FloatAdd(4, fs_v, reg_i);
      case VuUpperOp::AddQ: case VuUpperOp::AddaQ: return il.FloatAdd(4, fs_v, reg_q);

      case VuUpperOp::Sub: case VuUpperOp::Suba: return il.FloatSub(4, fs_v, ft_v);
      case VuUpperOp::SubBc: case VuUpperOp::SubaBc: return il.FloatSub(4, fs_v, bc_v);
      case VuUpperOp::SubI: case VuUpperOp::SubaI: return il.FloatSub(4, fs_v, reg_i);
      case VuUpperOp::SubQ: case VuUpperOp::SubaQ: return il.FloatSub(4, fs_v, reg_q);

      case VuUpperOp::Mul: case VuUpperOp::Mula: return il.FloatMult(4, fs_v, ft_v);
      case VuUpperOp::MulBc: case VuUpperOp::MulaBc: return il.FloatMult(4, fs_v, bc_v);
      case VuUpperOp::MulI: case VuUpperOp::MulaI: return il.FloatMult(4, fs_v, reg_i);
      case VuUpperOp::MulQ: case VuUpperOp::MulaQ: return il.FloatMult(4, fs_v, reg_q);

      case VuUpperOp::Madd: case VuUpperOp::Madda: return il.FloatAdd(4, acc_v, il.FloatMult(4, fs_v, ft_v));
      case VuUpperOp::MaddBc: case VuUpperOp::MaddaBc: return il.FloatAdd(4, acc_v, il.FloatMult(4, fs_v, bc_v));
      case VuUpperOp::MaddI: case VuUpperOp::MaddaI: return il.FloatAdd(4, acc_v, il.FloatMult(4, fs_v, reg_i));
      case VuUpperOp::MaddQ: case VuUpperOp::MaddaQ: return il.FloatAdd(4, acc_v, il.FloatMult(4, fs_v, reg_q));

      case VuUpperOp::Msub: case VuUpperOp::Msuba: return il.FloatSub(4, acc_v, il.FloatMult(4, fs_v, ft_v));
      case VuUpperOp::MsubBc: case VuUpperOp::MsubaBc: return il.FloatSub(4, acc_v, il.FloatMult(4, fs_v, bc_v));
      case VuUpperOp::MsubI: case VuUpperOp::MsubaI: return il.FloatSub(4, acc_v, il.FloatMult(4, fs_v, reg_i));
      case VuUpperOp::MsubQ: case VuUpperOp::MsubaQ: return il.FloatSub(4, acc_v, il.FloatMult(4, fs_v, reg_q));

      case VuUpperOp::Abs: return il.FloatAbs(4, fs_v);

      case VuUpperOp::Itof0: return il.IntToFloat(4, fs_v);
      case VuUpperOp::Itof4: return il.FloatMult(4, il.IntToFloat(4, fs_v), il.FloatConstSingle(1.0f / 16.0f));
      case VuUpperOp::Itof12: return il.FloatMult(4, il.IntToFloat(4, fs_v), il.FloatConstSingle(1.0f / 4096.0f));
      case VuUpperOp::Itof15: return il.FloatMult(4, il.IntToFloat(4, fs_v), il.FloatConstSingle(1.0f / 32768.0f));

      case VuUpperOp::Ftoi0: return il.FloatToInt(4, fs_v);
      case VuUpperOp::Ftoi4: return il.FloatToInt(4, il.FloatMult(4, fs_v, il.FloatConstSingle(16.0f)));
      case VuUpperOp::Ftoi12: return il.FloatToInt(4, il.FloatMult(4, fs_v, il.FloatConstSingle(4096.0f)));
      case VuUpperOp::Ftoi15: return il.FloatToInt(4, il.FloatMult(4, fs_v, il.FloatConstSingle(32768.0f)));
      default:
        return il.FloatConstSingle(0.0f);
    }
  };

  const bool is_minmax =
      (u.op == VuUpperOp::Max || u.op == VuUpperOp::MaxBc || u.op == VuUpperOp::MaxI ||
       u.op == VuUpperOp::Mini || u.op == VuUpperOp::MiniBc || u.op == VuUpperOp::MiniI);
  const bool is_max = (u.op == VuUpperOp::Max || u.op == VuUpperOp::MaxBc || u.op == VuUpperOp::MaxI);

  for (uint8_t l = 0; l < 4; ++l) {
    if (!lane_enabled(mask, l)) continue;
    if (is_minmax) {
      ExprId rhs = (u.op == VuUpperOp::Max || u.op == VuUpperOp::Mini)
                       ? read_vf(il, u.ft, l)
                       : ((u.op == VuUpperOp::MaxBc || u.op == VuUpperOp::MiniBc) ? read_vf(il, u.ft, u.bc)
                                                                                   : il.Register(4, VU_REG_I));
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTempUpperRes + l)},
                                     is_max ? VU_INTRIN_MAX : VU_INTRIN_MIN, {read_vf(il, u.fs, l), rhs}));
    } else {
      il.AddInstruction(il.SetRegister(4, kTempUpperRes + l, eval_lane(l)));
    }
  }

  plan.dest_mask = mask;
  // Determine destination and whether MAC/Status update applies (MAX/MINI/ABS/ITOF/FTOI do NOT update MAC/Status!).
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

enum class LowerCommitKind : uint8_t {
  None = 0,
  Loi,
  VfDest,
  VfDestWithViPost,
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
};

// Stage 1B: Evaluate ALL Lower source operands into temps BEFORE committing Upper or Lower writes.
LowerPlan stage_lower(const VuLowerInsn& l, LowLevelILFunction& il) {
  LowerPlan plan;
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
      plan.kind = LowerCommitKind::Loi;
      plan.loi_bits = l.uimm;
      return plan;

    case VuLowerOp::Move:
      for (uint8_t i = 0; i < 4; ++i) {
        if (lane_enabled(l.dest, i)) {
          il.AddInstruction(il.SetRegister(4, kTempLowerVf + i, read_vf(il, l.is, i)));
        }
      }
      plan.kind = LowerCommitKind::VfDest;
      plan.dest_vf = l.it;
      plan.dest_mask = l.dest;
      return plan;

    case VuLowerOp::Mr32: {
      // MR32 rotates lanes right by 1 word: x <- y, y <- z, z <- w, w <- x.
      static constexpr uint8_t kSrc[4] = {1, 2, 3, 0};
      for (uint8_t i = 0; i < 4; ++i) {
        if (lane_enabled(l.dest, i)) {
          il.AddInstruction(il.SetRegister(4, kTempLowerVf + i, read_vf(il, l.is, kSrc[i])));
        }
      }
      plan.kind = LowerCommitKind::VfDest;
      plan.dest_vf = l.it;
      plan.dest_mask = l.dest;
      return plan;
    }

    case VuLowerOp::Mfir: {
      // Sign-extend 16-bit vi[is] to 32-bit int and broadcast to selected vf[it] lanes.
      ExprId sx = il.SignExtend(4, read_vi(il, l.is));
      il.AddInstruction(il.SetRegister(4, kTempLowerScalar, sx));
      for (uint8_t i = 0; i < 4; ++i) {
        if (lane_enabled(l.dest, i)) {
          il.AddInstruction(il.SetRegister(4, kTempLowerVf + i, il.Register(4, kTempLowerScalar)));
        }
      }
      plan.kind = LowerCommitKind::VfDest;
      plan.dest_vf = l.it;
      plan.dest_mask = l.dest;
      return plan;
    }

    case VuLowerOp::Mtir:
      il.AddInstruction(il.SetRegister(2, kTempLowerScalar, il.LowPart(2, read_vf(il, l.is, l.fsf))));
      plan.kind = LowerCommitKind::ViDest;
      plan.dest_vi = l.it & 15u;
      return plan;

    case VuLowerOp::Lq: {
      il.AddInstruction(il.SetRegister(4, kTempLowerAddr, vu_mem_addr_base(il, read_vi(il, l.is), l.simm)));
      for (uint8_t i = 0; i < 4; ++i) {
        if (lane_enabled(l.dest, i)) {
          il.AddInstruction(il.SetRegister(
              4, kTempLowerVf + i, il.Load(4, vu_mem_lane_addr(il, il.Register(4, kTempLowerAddr), i))));
        }
      }
      plan.kind = LowerCommitKind::VfDest;
      plan.dest_vf = l.it;
      plan.dest_mask = l.dest;
      return plan;
    }

    case VuLowerOp::Lqi:
    case VuLowerOp::Lqd: {
      const uint8_t base_vi = l.is & 15u;
      ExprId cur_vi = read_vi(il, base_vi);
      ExprId next_vi = (l.op == VuLowerOp::Lqi) ? il.Add(2, cur_vi, il.Const(2, 1))
                                                : il.Sub(2, cur_vi, il.Const(2, 1));
      il.AddInstruction(il.SetRegister(2, kTempLowerViPost, next_vi));
      ExprId eff_vi = (l.op == VuLowerOp::Lqd && base_vi != 0) ? il.Register(2, kTempLowerViPost) : cur_vi;
      il.AddInstruction(il.SetRegister(4, kTempLowerAddr, vu_mem_addr_base(il, eff_vi, 0)));
      for (uint8_t i = 0; i < 4; ++i) {
        if (lane_enabled(l.dest, i)) {
          il.AddInstruction(il.SetRegister(
              4, kTempLowerVf + i, il.Load(4, vu_mem_lane_addr(il, il.Register(4, kTempLowerAddr), i))));
        }
      }
      plan.kind = LowerCommitKind::VfDestWithViPost;
      plan.dest_vf = l.it;
      plan.post_vi = base_vi;
      plan.dest_mask = l.dest;
      return plan;
    }

    case VuLowerOp::Sq:
      il.AddInstruction(il.SetRegister(4, kTempLowerAddr, vu_mem_addr_base(il, read_vi(il, l.it), l.simm)));
      for (uint8_t i = 0; i < 4; ++i) {
        if (lane_enabled(l.dest, i)) {
          il.AddInstruction(il.SetRegister(4, kTempLowerVf + i, read_vf(il, l.is, i)));
        }
      }
      plan.kind = LowerCommitKind::StoreVf;
      plan.dest_mask = l.dest;
      return plan;

    case VuLowerOp::Sqi:
    case VuLowerOp::Sqd: {
      const uint8_t base_vi = l.it & 15u;
      ExprId cur_vi = read_vi(il, base_vi);
      ExprId next_vi = (l.op == VuLowerOp::Sqi) ? il.Add(2, cur_vi, il.Const(2, 1))
                                                : il.Sub(2, cur_vi, il.Const(2, 1));
      il.AddInstruction(il.SetRegister(2, kTempLowerViPost, next_vi));
      ExprId eff_vi = (l.op == VuLowerOp::Sqd && base_vi != 0) ? il.Register(2, kTempLowerViPost) : cur_vi;
      il.AddInstruction(il.SetRegister(4, kTempLowerAddr, vu_mem_addr_base(il, eff_vi, 0)));
      for (uint8_t i = 0; i < 4; ++i) {
        if (lane_enabled(l.dest, i)) {
          il.AddInstruction(il.SetRegister(4, kTempLowerVf + i, read_vf(il, l.is, i)));
        }
      }
      plan.kind = LowerCommitKind::StoreVfWithViPost;
      plan.post_vi = base_vi;
      plan.dest_mask = l.dest;
      return plan;
    }

    case VuLowerOp::Ilw:
    case VuLowerOp::Ilwr: {
      const int32_t off = (l.op == VuLowerOp::Ilw) ? l.simm : 0;
      il.AddInstruction(il.SetRegister(4, kTempLowerAddr, vu_mem_addr_base(il, read_vi(il, l.is), off)));
      // Hardware checks x, y, z, w in order; last enabled lane wins (typically single bit set).
      uint8_t chosen = 0;
      for (uint8_t i = 0; i < 4; ++i) {
        if (lane_enabled(l.dest, i)) chosen = i;
      }
      if (l.dest != 0) {
        il.AddInstruction(il.SetRegister(
            2, kTempLowerScalar, il.Load(2, vu_mem_lane_addr(il, il.Register(4, kTempLowerAddr), chosen))));
        plan.kind = LowerCommitKind::ViDest;
        plan.dest_vi = l.it & 15u;
      }
      return plan;
    }

    case VuLowerOp::Isw:
    case VuLowerOp::Iswr: {
      const int32_t off = (l.op == VuLowerOp::Isw) ? l.simm : 0;
      il.AddInstruction(il.SetRegister(4, kTempLowerAddr, vu_mem_addr_base(il, read_vi(il, l.is), off)));
      // ISW/ISWR zero-extends 16-bit vi[it] to 32 bits (clearing upper 16 bits of each enabled lane!).
      il.AddInstruction(il.SetRegister(4, kTempLowerScalar, il.ZeroExtend(4, read_vi(il, l.it))));
      plan.kind = LowerCommitKind::StoreVi32;
      plan.dest_mask = l.dest;
      return plan;
    }

    case VuLowerOp::Iadd:
      il.AddInstruction(il.SetRegister(2, kTempLowerScalar, il.Add(2, read_vi(il, l.is), read_vi(il, l.it))));
      plan.kind = LowerCommitKind::ViDest;
      plan.dest_vi = l.id & 15u;
      return plan;
    case VuLowerOp::Isub:
      il.AddInstruction(il.SetRegister(2, kTempLowerScalar, il.Sub(2, read_vi(il, l.is), read_vi(il, l.it))));
      plan.kind = LowerCommitKind::ViDest;
      plan.dest_vi = l.id & 15u;
      return plan;
    case VuLowerOp::Iand:
      il.AddInstruction(il.SetRegister(2, kTempLowerScalar, il.And(2, read_vi(il, l.is), read_vi(il, l.it))));
      plan.kind = LowerCommitKind::ViDest;
      plan.dest_vi = l.id & 15u;
      return plan;
    case VuLowerOp::Ior:
      il.AddInstruction(il.SetRegister(2, kTempLowerScalar, il.Or(2, read_vi(il, l.is), read_vi(il, l.it))));
      plan.kind = LowerCommitKind::ViDest;
      plan.dest_vi = l.id & 15u;
      return plan;
    case VuLowerOp::Iaddi:
      il.AddInstruction(il.SetRegister(
          2, kTempLowerScalar, il.Add(2, read_vi(il, l.is), il.Const(2, static_cast<uint16_t>(l.simm)))));
      plan.kind = LowerCommitKind::ViDest;
      plan.dest_vi = l.it & 15u;
      return plan;
    case VuLowerOp::Iaddiu:
      il.AddInstruction(il.SetRegister(
          2, kTempLowerScalar, il.Add(2, read_vi(il, l.is), il.Const(2, static_cast<uint16_t>(l.uimm)))));
      plan.kind = LowerCommitKind::ViDest;
      plan.dest_vi = l.it & 15u;
      return plan;
    case VuLowerOp::Isubiu:
      il.AddInstruction(il.SetRegister(
          2, kTempLowerScalar, il.Sub(2, read_vi(il, l.is), il.Const(2, static_cast<uint16_t>(l.uimm)))));
      plan.kind = LowerCommitKind::ViDest;
      plan.dest_vi = l.it & 15u;
      return plan;

    case VuLowerOp::Div:
      il.AddInstruction(il.SetRegister(4, kTempLowerScalar,
                                       il.FloatDiv(4, read_vf(il, l.is, l.fsf), read_vf(il, l.it, l.ftf))));
      plan.kind = LowerCommitKind::RegQ;
      plan.updates_div_status = true;
      return plan;
    case VuLowerOp::Sqrt:
      il.AddInstruction(il.SetRegister(4, kTempLowerScalar, il.FloatSqrt(4, read_vf(il, l.it, l.ftf))));
      plan.kind = LowerCommitKind::RegQ;
      plan.updates_div_status = true;
      return plan;
    case VuLowerOp::Rsqrt:
      il.AddInstruction(il.SetRegister(
          4, kTempLowerScalar, il.FloatDiv(4, read_vf(il, l.is, l.fsf), il.FloatSqrt(4, read_vf(il, l.it, l.ftf)))));
      plan.kind = LowerCommitKind::RegQ;
      plan.updates_div_status = true;
      return plan;
    case VuLowerOp::Waitq:
      plan.kind = LowerCommitKind::Waitq;
      return plan;
    case VuLowerOp::Waitp:
      plan.kind = LowerCommitKind::Waitp;
      return plan;

    case VuLowerOp::Rnext:
      il.AddInstruction(
          il.Intrinsic({RegisterOrFlag::Register(kTempLowerScalar)}, VU_INTRIN_RNEXT, {il.Register(4, VU_REG_R)}));
      for (uint8_t i = 0; i < 4; ++i) {
        if (lane_enabled(l.dest, i)) {
          il.AddInstruction(il.SetRegister(4, kTempLowerVf + i, il.Register(4, kTempLowerScalar)));
        }
      }
      plan.kind = LowerCommitKind::VfDest;
      plan.dest_vf = l.it;
      plan.dest_mask = l.dest;
      // Also write updated R in commit_lower (handled via post_vi=0xFF sentinel? No, update R cleanly below).
      il.AddInstruction(il.SetRegister(4, kTempLowerViPost, il.Register(4, kTempLowerScalar)));
      return plan;
    case VuLowerOp::Rget:
      for (uint8_t i = 0; i < 4; ++i) {
        if (lane_enabled(l.dest, i)) {
          il.AddInstruction(il.SetRegister(4, kTempLowerVf + i, il.Register(4, VU_REG_R)));
        }
      }
      plan.kind = LowerCommitKind::VfDest;
      plan.dest_vf = l.it;
      plan.dest_mask = l.dest;
      return plan;
    case VuLowerOp::Rinit:
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTempLowerScalar)}, VU_INTRIN_RINIT,
                                     {read_vf(il, l.is, l.fsf)}));
      plan.kind = LowerCommitKind::RegR;
      return plan;
    case VuLowerOp::Rxor:
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTempLowerScalar)}, VU_INTRIN_RXOR,
                                     {il.Register(4, VU_REG_R), read_vf(il, l.is, l.fsf)}));
      plan.kind = LowerCommitKind::RegR;
      return plan;

    // CLIP flags (24-bit; fcand/fcor/fceq write hardcoded vi01; fcget returns low 12 bits)
    case VuLowerOp::Fcset:
      il.AddInstruction(il.SetRegister(4, kTempLowerScalar, il.Const(4, l.uimm & 0xFFFFFFu)));
      plan.kind = LowerCommitKind::RegClip;
      return plan;
    case VuLowerOp::Fcand: {
      ExprId masked = il.And(4, il.And(4, il.Register(4, VU_REG_CLIP), il.Const(4, 0xFFFFFFu)),
                             il.Const(4, l.uimm & 0xFFFFFFu));
      il.AddInstruction(il.SetRegister(2, kTempLowerScalar,
                                       il.BoolToInt(2, il.CompareNotEqual(4, masked, il.Const(4, 0)))));
      plan.kind = LowerCommitKind::ViDest;
      plan.dest_vi = 1;
      return plan;
    }
    case VuLowerOp::Fceq: {
      ExprId clip24 = il.And(4, il.Register(4, VU_REG_CLIP), il.Const(4, 0xFFFFFFu));
      il.AddInstruction(il.SetRegister(2, kTempLowerScalar,
                                       il.BoolToInt(2, il.CompareEqual(4, clip24, il.Const(4, l.uimm & 0xFFFFFFu)))));
      plan.kind = LowerCommitKind::ViDest;
      plan.dest_vi = 1;
      return plan;
    }
    case VuLowerOp::Fcor: {
      ExprId ored = il.Or(4, il.And(4, il.Register(4, VU_REG_CLIP), il.Const(4, 0xFFFFFFu)),
                          il.Const(4, l.uimm & 0xFFFFFFu));
      il.AddInstruction(il.SetRegister(2, kTempLowerScalar,
                                       il.BoolToInt(2, il.CompareEqual(4, ored, il.Const(4, 0xFFFFFFu)))));
      plan.kind = LowerCommitKind::ViDest;
      plan.dest_vi = 1;
      return plan;
    }
    case VuLowerOp::Fcget:
      il.AddInstruction(il.SetRegister(
          2, kTempLowerScalar, il.LowPart(2, il.And(4, il.Register(4, VU_REG_CLIP), il.Const(4, 0xFFFu)))));
      plan.kind = LowerCommitKind::ViDest;
      plan.dest_vi = l.it & 15u;
      return plan;

    // Status flags (12-bit; fsset writes ONLY sticky [11:6])
    case VuLowerOp::Fsset:
      il.AddInstruction(il.SetRegister(
          2, kTempLowerScalar,
          il.Or(2, il.Const(2, static_cast<uint16_t>(l.uimm & 0xFC0u)),
                il.And(2, il.Register(2, VU_REG_STATUS), il.Const(2, 0x3Fu)))));
      plan.kind = LowerCommitKind::RegStatusSticky;
      return plan;
    case VuLowerOp::Fsand:
      il.AddInstruction(il.SetRegister(
          2, kTempLowerScalar,
          il.And(2, il.And(2, il.Register(2, VU_REG_STATUS), il.Const(2, 0xFFFu)),
                 il.Const(2, static_cast<uint16_t>(l.uimm & 0xFFFu)))));
      plan.kind = LowerCommitKind::ViDest;
      plan.dest_vi = l.it & 15u;
      return plan;
    case VuLowerOp::Fsor:
      il.AddInstruction(il.SetRegister(
          2, kTempLowerScalar,
          il.Or(2, il.And(2, il.Register(2, VU_REG_STATUS), il.Const(2, 0xFFFu)),
                il.Const(2, static_cast<uint16_t>(l.uimm & 0xFFFu)))));
      plan.kind = LowerCommitKind::ViDest;
      plan.dest_vi = l.it & 15u;
      return plan;
    case VuLowerOp::Fseq: {
      ExprId st12 = il.And(2, il.Register(2, VU_REG_STATUS), il.Const(2, 0xFFFu));
      il.AddInstruction(il.SetRegister(
          2, kTempLowerScalar,
          il.BoolToInt(2, il.CompareEqual(2, st12, il.Const(2, static_cast<uint16_t>(l.uimm & 0xFFFu))))));
      plan.kind = LowerCommitKind::ViDest;
      plan.dest_vi = l.it & 15u;
      return plan;
    }

    // MAC flags (16-bit)
    case VuLowerOp::Fmand:
      il.AddInstruction(il.SetRegister(2, kTempLowerScalar, il.And(2, il.Register(2, VU_REG_MAC), read_vi(il, l.is))));
      plan.kind = LowerCommitKind::ViDest;
      plan.dest_vi = l.it & 15u;
      return plan;
    case VuLowerOp::Fmor:
      il.AddInstruction(il.SetRegister(2, kTempLowerScalar, il.Or(2, il.Register(2, VU_REG_MAC), read_vi(il, l.is))));
      plan.kind = LowerCommitKind::ViDest;
      plan.dest_vi = l.it & 15u;
      return plan;
    case VuLowerOp::Fmeq:
      il.AddInstruction(il.SetRegister(
          2, kTempLowerScalar, il.BoolToInt(2, il.CompareEqual(2, il.Register(2, VU_REG_MAC), read_vi(il, l.is)))));
      plan.kind = LowerCommitKind::ViDest;
      plan.dest_vi = l.it & 15u;
      return plan;

    // VU1 VIF / GIF / EFU
    case VuLowerOp::Mfp:
      for (uint8_t i = 0; i < 4; ++i) {
        if (lane_enabled(l.dest, i)) {
          il.AddInstruction(il.SetRegister(4, kTempLowerVf + i, il.Register(4, VU_REG_P)));
        }
      }
      plan.kind = LowerCommitKind::VfDest;
      plan.dest_vf = l.it;
      plan.dest_mask = l.dest;
      return plan;
    case VuLowerOp::Xtop:
      il.AddInstruction(il.SetRegister(2, kTempLowerScalar, il.Register(2, VU_REG_TOP)));
      plan.kind = LowerCommitKind::ViDest;
      plan.dest_vi = l.it & 15u;
      return plan;
    case VuLowerOp::Xitop:
      il.AddInstruction(il.SetRegister(2, kTempLowerScalar, il.Register(2, VU_REG_ITOP)));
      plan.kind = LowerCommitKind::ViDest;
      plan.dest_vi = l.it & 15u;
      return plan;
    case VuLowerOp::Xgkick:
      il.AddInstruction(il.SetRegister(4, kTempLowerAddr, vu_mem_addr_base(il, read_vi(il, l.is), 0)));
      plan.kind = LowerCommitKind::Xgkick;
      return plan;

    case VuLowerOp::Esadd: {
      ExprId x = read_vf(il, l.is, 0), y = read_vf(il, l.is, 1), z = read_vf(il, l.is, 2);
      ExprId sum = il.FloatAdd(4, il.FloatAdd(4, il.FloatMult(4, x, x), il.FloatMult(4, y, y)), il.FloatMult(4, z, z));
      il.AddInstruction(il.SetRegister(4, kTempLowerScalar, sum));
      plan.kind = LowerCommitKind::RegP;
      return plan;
    }
    case VuLowerOp::Ersadd: {
      ExprId x = read_vf(il, l.is, 0), y = read_vf(il, l.is, 1), z = read_vf(il, l.is, 2);
      ExprId sum = il.FloatAdd(4, il.FloatAdd(4, il.FloatMult(4, x, x), il.FloatMult(4, y, y)), il.FloatMult(4, z, z));
      il.AddInstruction(il.SetRegister(4, kTempLowerScalar, il.FloatDiv(4, il.FloatConstSingle(1.0f), sum)));
      plan.kind = LowerCommitKind::RegP;
      return plan;
    }
    case VuLowerOp::Eleng: {
      ExprId x = read_vf(il, l.is, 0), y = read_vf(il, l.is, 1), z = read_vf(il, l.is, 2);
      ExprId sum = il.FloatAdd(4, il.FloatAdd(4, il.FloatMult(4, x, x), il.FloatMult(4, y, y)), il.FloatMult(4, z, z));
      il.AddInstruction(il.SetRegister(4, kTempLowerScalar, il.FloatSqrt(4, sum)));
      plan.kind = LowerCommitKind::RegP;
      return plan;
    }
    case VuLowerOp::Erleng: {
      ExprId x = read_vf(il, l.is, 0), y = read_vf(il, l.is, 1), z = read_vf(il, l.is, 2);
      ExprId sum = il.FloatAdd(4, il.FloatAdd(4, il.FloatMult(4, x, x), il.FloatMult(4, y, y)), il.FloatMult(4, z, z));
      il.AddInstruction(
          il.SetRegister(4, kTempLowerScalar, il.FloatDiv(4, il.FloatConstSingle(1.0f), il.FloatSqrt(4, sum))));
      plan.kind = LowerCommitKind::RegP;
      return plan;
    }
    case VuLowerOp::Esum: {
      ExprId sum = il.FloatAdd(4, il.FloatAdd(4, read_vf(il, l.is, 0), read_vf(il, l.is, 1)),
                               il.FloatAdd(4, read_vf(il, l.is, 2), read_vf(il, l.is, 3)));
      il.AddInstruction(il.SetRegister(4, kTempLowerScalar, sum));
      plan.kind = LowerCommitKind::RegP;
      return plan;
    }
    case VuLowerOp::Esqrt:
      il.AddInstruction(il.SetRegister(4, kTempLowerScalar, il.FloatSqrt(4, read_vf(il, l.is, l.fsf))));
      plan.kind = LowerCommitKind::RegP;
      return plan;
    case VuLowerOp::Ersqrt:
      il.AddInstruction(il.SetRegister(
          4, kTempLowerScalar, il.FloatDiv(4, il.FloatConstSingle(1.0f), il.FloatSqrt(4, read_vf(il, l.is, l.fsf)))));
      plan.kind = LowerCommitKind::RegP;
      return plan;
    case VuLowerOp::Ercpr:
      il.AddInstruction(
          il.SetRegister(4, kTempLowerScalar, il.FloatDiv(4, il.FloatConstSingle(1.0f), read_vf(il, l.is, l.fsf))));
      plan.kind = LowerCommitKind::RegP;
      return plan;
    case VuLowerOp::Esin:
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTempLowerScalar)}, VU_INTRIN_ESIN,
                                     {read_vf(il, l.is, l.fsf)}));
      plan.kind = LowerCommitKind::RegP;
      return plan;
    case VuLowerOp::Eatan:
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTempLowerScalar)}, VU_INTRIN_EATAN,
                                     {read_vf(il, l.is, l.fsf)}));
      plan.kind = LowerCommitKind::RegP;
      return plan;
    case VuLowerOp::Eatanxy:
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTempLowerScalar)}, VU_INTRIN_EATAN,
                                     {il.FloatDiv(4, read_vf(il, l.is, 1), read_vf(il, l.is, 0))}));
      plan.kind = LowerCommitKind::RegP;
      return plan;
    case VuLowerOp::Eatanxz:
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTempLowerScalar)}, VU_INTRIN_EATAN,
                                     {il.FloatDiv(4, read_vf(il, l.is, 2), read_vf(il, l.is, 0))}));
      plan.kind = LowerCommitKind::RegP;
      return plan;
    case VuLowerOp::Eexp:
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTempLowerScalar)}, VU_INTRIN_EEXP,
                                     {read_vf(il, l.is, l.fsf)}));
      plan.kind = LowerCommitKind::RegP;
      return plan;
  }
  return plan;
}

// Stage 2: Commit Upper + Lower writes with exact Upper > Lower full-register WAW priority.
void commit_packet_body(const VuPacket& pkt, const VuFnCtx* fn_ctx, const UpperPlan& up, const LowerPlan& lp,
                        LowLevelILFunction& il) {
  // Check full-register WAW hazard: Upper writes vfN AND Lower writes same vfN -> discard Lower's vfN write!
  uint8_t upper_vf = 0, lower_vf = 0;
  const bool waw_suppress_lower_vf =
      vu_upper_writes_vf(pkt.upper, upper_vf) && vu_lower_writes_vf(pkt.lower, lower_vf) && (upper_vf == lower_vf);

  // Commit Upper register writes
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

  // Commit MAC / Status flags when the function observes them (Note: updates EVEN when dest_vf == 0!).
  const bool track_mac = fn_ctx && (fn_ctx->uses_mac_flags || fn_ctx->uses_status_flags);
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

  // Commit Lower writes
  switch (lp.kind) {
    case LowerCommitKind::None:
      break;
    case LowerCommitKind::Loi: {
      float fval = 0.0f;
      std::memcpy(&fval, &lp.loi_bits, sizeof(fval));
      il.AddInstruction(il.SetRegister(4, VU_REG_I, il.FloatConstSingle(fval)));
      break;
    }
    case LowerCommitKind::VfDest:
      if (pkt.lower.op == VuLowerOp::Rnext) {
        il.AddInstruction(il.SetRegister(4, VU_REG_R, il.Register(4, kTempLowerViPost)));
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
    case LowerCommitKind::StoreVf:
      for (uint8_t l = 0; l < 4; ++l) {
        if (lane_enabled(lp.dest_mask, l)) {
          il.AddInstruction(il.Store(4, vu_mem_lane_addr(il, il.Register(4, kTempLowerAddr), l),
                                     il.Register(4, kTempLowerVf + l)));
        }
      }
      break;
    case LowerCommitKind::StoreVfWithViPost:
      for (uint8_t l = 0; l < 4; ++l) {
        if (lane_enabled(lp.dest_mask, l)) {
          il.AddInstruction(il.Store(4, vu_mem_lane_addr(il, il.Register(4, kTempLowerAddr), l),
                                     il.Register(4, kTempLowerVf + l)));
        }
      }
      if (lp.post_vi != 0) {
        il.AddInstruction(il.SetRegister(2, vi_reg(lp.post_vi), il.Register(2, kTempLowerViPost)));
      }
      break;
    case LowerCommitKind::ViDest:
      if (lp.dest_vi != 0) {
        il.AddInstruction(il.SetRegister(2, vi_reg(lp.dest_vi), il.Register(2, kTempLowerScalar)));
      }
      break;
    case LowerCommitKind::StoreVi32:
      for (uint8_t l = 0; l < 4; ++l) {
        if (lane_enabled(lp.dest_mask, l)) {
          il.AddInstruction(il.Store(4, vu_mem_lane_addr(il, il.Register(4, kTempLowerAddr), l),
                                     il.Register(4, kTempLowerScalar)));
        }
      }
      break;
    case LowerCommitKind::RegQ:
      il.AddInstruction(il.SetRegister(4, VU_REG_Q, il.Register(4, kTempLowerScalar)));
      break;
    case LowerCommitKind::RegP:
      il.AddInstruction(il.SetRegister(4, VU_REG_P, il.Register(4, kTempLowerScalar)));
      break;
    case LowerCommitKind::RegR:
      il.AddInstruction(il.SetRegister(4, VU_REG_R, il.Register(4, kTempLowerScalar)));
      break;
    case LowerCommitKind::RegClip:
      il.AddInstruction(il.SetRegister(4, VU_REG_CLIP, il.Register(4, kTempLowerScalar)));
      break;
    case LowerCommitKind::RegStatusSticky:
      il.AddInstruction(il.SetRegister(2, VU_REG_STATUS, il.Register(2, kTempLowerScalar)));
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

  // Emit an explicit Nop if both halves were pure NOPs so the instruction has a valid IL entry.
  if (!up.writes_vf && !up.writes_acc && !up.writes_clip && !(up.updates_mac && track_mac) &&
      lp.kind == LowerCommitKind::None && pkt.effective_branch == VuBranchKind::None) {
    il.AddInstruction(il.Nop());
  }
}

void lift_nonbranch_body(const VuPacket& pkt, const VuFnCtx* fn_ctx, LowLevelILFunction& il) {
  // If this packet feeds a VI_BACKUP hazard into the branch at addr+8, save OLD viK first!
  if (fn_ctx) {
    if (auto it = fn_ctx->vi_backup_save.find(pkt.addr); it != fn_ctx->vi_backup_save.end() && it->second != 0) {
      il.AddInstruction(il.SetRegister(2, kTempViBackup, read_vi(il, it->second)));
    }
  }
  const UpperPlan up = stage_upper(pkt.upper, il);
  const LowerPlan lp = stage_lower(pkt.lower, il);
  commit_packet_body(pkt, fn_ctx, up, lp, il);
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
  lift_nonbranch_body(pkt, fn_ctx, il);
  // Context-free branch fallback (outside LiftFunction)
  if (pkt.upper.e_bit) {
    il.AddInstruction(il.Return(il.Const(4, 0)));
  } else if (pkt.effective_branch == VuBranchKind::Return) {
    il.AddInstruction(il.Return(il.ShiftLeft(4, il.ZeroExtend(4, read_vi(il, pkt.lower.is)), il.Const(4, 3))));
  } else if (pkt.effective_branch == VuBranchKind::IndirectJump) {
    il.AddInstruction(il.Jump(il.ShiftLeft(4, il.ZeroExtend(4, read_vi(il, pkt.lower.is)), il.Const(4, 3))));
  } else if (pkt.effective_branch == VuBranchKind::Unconditional) {
    emit_jump_to_target(il, pkt.effective_target);
  } else if (pkt.effective_branch == VuBranchKind::Call) {
    il.AddInstruction(il.Call(il.ConstPointer(4, pkt.effective_target)));
  } else if (pkt.effective_branch == VuBranchKind::IndirectCall) {
    il.AddInstruction(il.Call(il.ShiftLeft(4, il.ZeroExtend(4, read_vi(il, pkt.lower.is)), il.Const(4, 3))));
  }
  return true;
}

bool lift_vu_packet_with_delay(const VuPacket& pkt, const VuPacket* delay_pkt, const VuFnCtx* fn_ctx,
                               LowLevelILFunction& il) {
  const uint64_t fallthrough = pkt.addr + 16;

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
        // BAL writes instruction index of packet AFTER delay slot: (addr + 16) / 8.
        il.AddInstruction(il.SetRegister(2, vi_reg(link_vi), il.Const(2, static_cast<uint16_t>(fallthrough >> 3))));
      }
      emit_delay();
      il.AddInstruction(il.Call(il.ConstPointer(4, pkt.effective_target)));
      return true;
    }

    case VuBranchKind::Return:
    case VuBranchKind::IndirectJump: {
      // Snapshot target byte address (vi[is] * 8) BEFORE upper/delay writes.
      ExprId tgt = il.ShiftLeft(4, il.ZeroExtend(4, read_vi(il, pkt.lower.is)), il.Const(4, 3));
      il.AddInstruction(il.SetRegister(4, kTempBranchTarget, tgt));
      lift_nonbranch_body(pkt, fn_ctx, il);
      emit_delay();
      if (pkt.effective_branch == VuBranchKind::Return) {
        il.AddInstruction(il.Return(il.Register(4, kTempBranchTarget)));
      } else {
        il.AddInstruction(il.Jump(il.Register(4, kTempBranchTarget)));
      }
      return true;
    }

    case VuBranchKind::IndirectCall: {
      ExprId tgt = il.ShiftLeft(4, il.ZeroExtend(4, read_vi(il, pkt.lower.is)), il.Const(4, 3));
      il.AddInstruction(il.SetRegister(4, kTempBranchTarget, tgt));
      lift_nonbranch_body(pkt, fn_ctx, il);
      const uint8_t link_vi = pkt.lower.it & 15u;
      if (link_vi != 0) {
        il.AddInstruction(il.SetRegister(2, vi_reg(link_vi), il.Const(2, static_cast<uint16_t>(fallthrough >> 3))));
      }
      emit_delay();
      il.AddInstruction(il.Call(il.Register(4, kTempBranchTarget)));
      return true;
    }

    case VuBranchKind::Conditional: {
      // Snapshot condition BEFORE upper & delay-slot execute (honoring VI_BACKUP stale vi if active!).
      il.AddInstruction(il.SetRegister(1, kTempBranchCond, il.BoolToInt(1, vu_branch_cond(pkt.lower, stale_vi, il))));
      lift_nonbranch_body(pkt, fn_ctx, il);
      emit_delay();
      LowLevelILLabel taken_lbl, not_taken_lbl;
      BNLowLevelILLabel* true_existing = safe_label_for_addr(il, pkt.effective_target);
      BNLowLevelILLabel* false_existing = safe_label_for_addr(il, fallthrough);
      il.AddInstruction(il.If(il.CompareNotEqual(1, il.Register(1, kTempBranchCond), il.Const(1, 0)),
                              true_existing ? *true_existing : taken_lbl,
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
