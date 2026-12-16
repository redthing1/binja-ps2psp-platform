#include <algorithm>
#include <array>
#include <cmath>

#include "lowlevelilinstruction.h"
#include "mips/vfpu_types.hpp"

using namespace BinaryNinja;

namespace ps2psp::mips {

namespace {

// Temps layout:
// LLIL_TEMP(0..15)  = source S vector/matrix snapshots (safe aliasing!)
// LLIL_TEMP(16..31) = source T vector/matrix snapshots
// LLIL_TEMP(32..47) = result vector/matrix values before writeback
// LLIL_TEMP(48..51) = auxiliary / address / scratch
constexpr uint32_t kTmpS = LLIL_TEMP(0);
constexpr uint32_t kTmpT = LLIL_TEMP(16);
constexpr uint32_t kTmpD = LLIL_TEMP(32);
constexpr uint32_t kTmpAux = LLIL_TEMP(48);

ExprId read_gpr32(LowLevelILFunction& il, uint8_t r) {
  return (r == REG_ZERO) ? il.Const(4, 0) : il.Register(4, r);
}

ExprId eff_addr(LowLevelILFunction& il, uint8_t base, int32_t simm) {
  ExprId b = read_gpr32(il, base);
  return (simm == 0) ? b : il.Add(4, b, il.Const(4, static_cast<uint32_t>(simm)));
}

// Apply 20-bit SPFX/TPFX prefix to a snapshot vector of up to 4 lanes stored in src_tmp_base..+n-1,
// writing the transformed lanes into dst_tmp_base..+n-1.
void apply_st_prefix(LowLevelILFunction& il, uint32_t pfx, uint8_t n, uint32_t src_tmp_base,
                     uint32_t dst_tmp_base) {
  static constexpr float kConsts[8] = {
      0.0f, 1.0f, 2.0f, 0.5f, 3.0f, 1.0f / 3.0f, 0.25f, 1.0f / 6.0f,
  };
  std::array<ExprId, 4> vals{};
  for (uint8_t i = 0; i < n; ++i) {
    const uint32_t swz = (pfx >> (i * 2)) & 3u;
    const bool is_abs = ((pfx >> (8 + i)) & 1u) != 0;
    const bool is_cst = ((pfx >> (12 + i)) & 1u) != 0;
    const bool is_neg = ((pfx >> (16 + i)) & 1u) != 0;
    ExprId e = 0;
    if (is_cst) {
      float c = kConsts[swz | (is_abs ? 4u : 0u)];
      if (is_neg) c = -c;
      e = il.FloatConstSingle(c);
    } else {
      const uint8_t src_lane = (swz < n) ? static_cast<uint8_t>(swz) : 0;
      e = il.Register(4, src_tmp_base + src_lane);
      if (is_abs) e = il.FloatAbs(4, e);
      if (is_neg) e = il.FloatNeg(4, e);
    }
    vals[i] = e;
  }
  for (uint8_t i = 0; i < n; ++i) {
    il.AddInstruction(il.SetRegister(4, dst_tmp_base + i, vals[i]));
  }
}

void snapshot_vec_with_prefix(LowLevelILFunction& il, uint8_t reg7, VfpuSize sz, bool pfx_known, uint32_t pfx,
                              uint32_t dst_tmp_base) {
  const uint8_t n = static_cast<uint8_t>(sz);
  const auto regs = vfpu_vec_regs(reg7, sz);
  if (pfx_known && pfx != VfpuPrefixState::kDefaultST) {
    // Load raw source lanes to scratch first, then fold swizzle/abs/const/neg cleanly.
    for (uint8_t i = 0; i < n; ++i) {
      il.AddInstruction(il.SetRegister(4, kTmpAux + i, il.Register(4, regs[i])));
    }
    apply_st_prefix(il, pfx, n, kTmpAux, dst_tmp_base);
  } else {
    for (uint8_t i = 0; i < n; ++i) {
      il.AddInstruction(il.SetRegister(4, dst_tmp_base + i, il.Register(4, regs[i])));
    }
  }
}

// Write destination vector honoring DPFX saturation & write-mask (unless ignore_sat is true).
void commit_vec_with_dpfx(LowLevelILFunction& il, uint8_t reg7, VfpuSize sz, bool dpfx_known, uint32_t dpfx,
                          uint32_t res_tmp_base, bool ignore_sat = false) {
  const uint8_t n = static_cast<uint8_t>(sz);
  const auto regs = vfpu_vec_regs(reg7, sz);
  for (uint8_t i = 0; i < n; ++i) {
    const bool msk = dpfx_known && (((dpfx >> (8 + i)) & 1u) != 0);
    if (msk) continue;
    const uint32_t sat = (dpfx_known && !ignore_sat) ? ((dpfx >> (i * 2)) & 3u) : 0;
    if (sat == 1) {
      il.AddInstruction(
          il.Intrinsic({RegisterOrFlag::Register(regs[i])}, INTRIN_VFPU_SAT0, {il.Register(4, res_tmp_base + i)}));
    } else if (sat == 3) {
      il.AddInstruction(
          il.Intrinsic({RegisterOrFlag::Register(regs[i])}, INTRIN_VFPU_SAT1, {il.Register(4, res_tmp_base + i)}));
    } else {
      il.AddInstruction(il.SetRegister(4, regs[i], il.Register(4, res_tmp_base + i)));
    }
  }
}

void emit_clear_runtime_prefixes_if_needed(LowLevelILFunction& il, const VfpuPrefixState& pfx) {
  if (!pfx.spfx_known) il.AddInstruction(il.SetRegister(4, vfpu_ctrl(0), il.Const(4, VfpuPrefixState::kDefaultST)));
  if (!pfx.tpfx_known) il.AddInstruction(il.SetRegister(4, vfpu_ctrl(1), il.Const(4, VfpuPrefixState::kDefaultST)));
  if (!pfx.dpfx_known) il.AddInstruction(il.SetRegister(4, vfpu_ctrl(2), il.Const(4, VfpuPrefixState::kDefaultD)));
}

ExprId vcmp_lane_expr(LowLevelILFunction& il, uint8_t cond, ExprId s, ExprId t) {
  switch (cond & 0xFu) {
    case 0: return il.Const(0, 0);                                       // FL
    case 1: return il.FloatCompareEqual(4, s, t);                        // EQ
    case 2: return il.FloatCompareLessThan(4, s, t);                     // LT
    case 3: return il.FloatCompareLessEqual(4, s, t);                    // LE
    case 4: return il.Const(0, 1);                                       // TR
    case 5: return il.FloatCompareNotEqual(4, s, t);                     // NE
    case 6: return il.FloatCompareGreaterEqual(4, s, t);                 // GE
    case 7: return il.FloatCompareGreaterThan(4, s, t);                  // GT
    case 8: return il.FloatCompareEqual(4, s, il.FloatConstSingle(0.0f));// EZ
    case 9: return il.FloatCompareUnordered(4, s, s);                    // EN (NaN)
    case 10: return il.FloatCompareEqual(4, il.FloatAbs(4, s), il.FloatConstSingle(INFINITY));  // EI (Inf)
    case 11:
      return il.Or(0, il.FloatCompareUnordered(4, s, s),
                   il.FloatCompareEqual(4, il.FloatAbs(4, s), il.FloatConstSingle(INFINITY)));  // ES
    case 12: return il.FloatCompareNotEqual(4, s, il.FloatConstSingle(0.0f));  // NZ
    case 13: return il.Not(0, il.FloatCompareUnordered(4, s, s));              // NN
    case 14: return il.FloatCompareNotEqual(4, il.FloatAbs(4, s), il.FloatConstSingle(INFINITY));  // NI
    case 15:
      return il.Not(0, il.Or(0, il.FloatCompareUnordered(4, s, s),
                             il.FloatCompareEqual(4, il.FloatAbs(4, s), il.FloatConstSingle(INFINITY))));  // NS
    default: return il.Const(0, 0);
  }
}

float vcst_value(uint8_t id) {
  static constexpr float kVals[20] = {
      0.0f,
      3.402823466e+38f,      // MaxFloat
      1.4142135623730951f,   // Sqrt(2)
      0.7071067811865476f,   // Sqrt(1/2)
      1.1283791670955126f,   // 2/Sqrt(PI)
      0.6366197723675814f,   // 2/PI
      0.3183098861837907f,   // 1/PI
      0.7853981633974483f,   // PI/4
      1.5707963267948966f,   // PI/2
      3.1415926535897932f,   // PI
      2.7182818284590452f,   // e
      1.4426950408889634f,   // Log2(e)
      0.4342944819032518f,   // Log10(e)
      0.6931471805599453f,   // ln(2)
      2.3025850929940457f,   // ln(10)
      6.2831853071795865f,   // 2*PI
      0.5235987755982989f,   // PI/6
      0.3010299956639812f,   // Log10(2)
      3.3219280948873623f,   // Log2(10)
      0.8660254037844386f,   // Sqrt(3)/2
  };
  return (id < 20) ? kVals[id] : 0.0f;
}

VfpuSize double_size(VfpuSize sz) { return (sz == VfpuSize::S) ? VfpuSize::P : VfpuSize::Q; }
VfpuSize half_size(VfpuSize sz) { return (sz == VfpuSize::Q) ? VfpuSize::P : VfpuSize::S; }

// Rewrite DPFX so it applies ONLY to lane `last_idx` (e.g. last-element-only ops).
uint32_t dpfx_last_lane_only(uint32_t dpfx, uint8_t last_idx) {
  const uint32_t msk0 = (dpfx & (1u << 8)) << last_idx;
  const uint32_t sat0 = (dpfx & 3u) << (last_idx * 2);
  return msk0 | sat0;
}

}  // namespace

bool lift_allegrex_vfpu(const LiftContext& ctx, const MipsInsn& insn, uint64_t addr, LowLevelILFunction& il) {
  // Handle fused 128-bit unaligned quadword loads/stores (lvl.q+lvr.q / svl.q+svr.q) first!
  if (ctx.fn_ctx) {
    if (auto it = ctx.fn_ctx->fused_pairs.find(addr); it != ctx.fn_ctx->fused_pairs.end()) {
      if (it->second.kind == FusedMemKind::Load128Q || it->second.kind == FusedMemKind::Store128Q) {
        const auto regs = vfpu_vec_regs(it->second.data_reg, VfpuSize::Q);
        il.AddInstruction(il.SetRegister(4, kTmpAux, eff_addr(il, it->second.base_reg, it->second.base_offset)));
        if (it->second.kind == FusedMemKind::Load128Q) {
          for (uint8_t i = 0; i < 4; ++i) {
            ExprId a = (i == 0) ? il.Register(4, kTmpAux) : il.Add(4, il.Register(4, kTmpAux), il.Const(4, i * 4));
            il.AddInstruction(il.SetRegister(4, regs[i], il.Load(4, a)));
          }
        } else {
          for (uint8_t i = 0; i < 4; ++i) {
            ExprId a = (i == 0) ? il.Register(4, kTmpAux) : il.Add(4, il.Register(4, kTmpAux), il.Const(4, i * 4));
            il.AddInstruction(il.Store(4, a, il.Register(4, regs[i])));
          }
        }
        return true;
      }
    }
  }

  VfpuDecoded v;
  if (!decode_vfpu_detailed(insn.word, addr, v)) {
    il.AddInstruction(il.Unimplemented());
    return true;
  }

  // Fetch active prefix state (default if not present in map or no fn_ctx).
  VfpuPrefixState pfx;
  if (ctx.fn_ctx && v.prefix_behavior == VfpuPrefixBehavior::Consumes) {
    if (auto it = ctx.fn_ctx->vfpu_prefixes.find(addr); it != ctx.fn_ctx->vfpu_prefixes.end()) {
      pfx = it->second;
    }
  }

  const uint8_t n = static_cast<uint8_t>(v.size);

  switch (v.op) {
    // Prefix setters: elide cleanly to Nop when folded into all static consumers!
    case VfpuOp::Vpfxs:
      if (ctx.fn_ctx && ctx.fn_ctx->elided_prefixes.count(addr)) {
        il.AddInstruction(il.Nop());
      } else {
        il.AddInstruction(il.SetRegister(4, vfpu_ctrl(0), il.Const(4, v.uimm)));
      }
      return true;
    case VfpuOp::Vpfxt:
      if (ctx.fn_ctx && ctx.fn_ctx->elided_prefixes.count(addr)) {
        il.AddInstruction(il.Nop());
      } else {
        il.AddInstruction(il.SetRegister(4, vfpu_ctrl(1), il.Const(4, v.uimm)));
      }
      return true;
    case VfpuOp::Vpfxd:
      if (ctx.fn_ctx && ctx.fn_ctx->elided_prefixes.count(addr)) {
        il.AddInstruction(il.Nop());
      } else {
        il.AddInstruction(il.SetRegister(4, vfpu_ctrl(2), il.Const(4, v.uimm)));
      }
      return true;

    // Scalar transfers & control moves (preserve prefixes!)
    case VfpuOp::Mfv:
      if (v.gpr != REG_ZERO) {
        const auto s = vfpu_vec_regs(v.vs, VfpuSize::S);
        il.AddInstruction(il.SetRegister(4, v.gpr, il.Register(4, s[0])));
      }
      return true;
    case VfpuOp::Mtv: {
      const auto d = vfpu_vec_regs(v.vd, VfpuSize::S);
      il.AddInstruction(il.SetRegister(4, d[0], read_gpr32(il, v.gpr)));
      return true;
    }
    case VfpuOp::Mfvc:
      if (v.gpr != REG_ZERO) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(v.gpr)}, INTRIN_VFPU_MFVC, {il.Const(4, v.ctrl)}));
      }
      return true;
    case VfpuOp::Mtvc:
      il.AddInstruction(il.Intrinsic({}, INTRIN_VFPU_MTVC, {il.Const(4, v.ctrl), read_gpr32(il, v.gpr)}));
      if (v.ctrl <= 2) {
        il.AddInstruction(il.SetRegister(4, vfpu_ctrl(v.ctrl), read_gpr32(il, v.gpr)));
      }
      return true;
    case VfpuOp::Vmfvc: {
      const auto d = vfpu_vec_regs(v.vd, VfpuSize::S);
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(d[0])}, INTRIN_VFPU_MFVC, {il.Const(4, v.ctrl)}));
      return true;
    }
    case VfpuOp::Vmtvc: {
      const auto s = vfpu_vec_regs(v.vs, VfpuSize::S);
      il.AddInstruction(il.Intrinsic({}, INTRIN_VFPU_MTVC, {il.Const(4, v.ctrl), il.Register(4, s[0])}));
      if (v.ctrl <= 2) {
        il.AddInstruction(il.SetRegister(4, vfpu_ctrl(v.ctrl), il.Register(4, s[0])));
      }
      return true;
    }

    // Loads & stores (preserve prefixes; loads ignore DPFX!)
    case VfpuOp::LvS: {
      const auto d = vfpu_vec_regs(v.vt, VfpuSize::S);
      il.AddInstruction(il.SetRegister(4, d[0], il.Load(4, eff_addr(il, v.gpr, v.simm))));
      return true;
    }
    case VfpuOp::SvS: {
      const auto s = vfpu_vec_regs(v.vt, VfpuSize::S);
      il.AddInstruction(il.Store(4, eff_addr(il, v.gpr, v.simm), il.Register(4, s[0])));
      return true;
    }
    case VfpuOp::LvQ: {
      const auto d = vfpu_vec_regs(v.vt, VfpuSize::Q);
      il.AddInstruction(il.SetRegister(4, kTmpAux, eff_addr(il, v.gpr, v.simm)));
      for (uint8_t i = 0; i < 4; ++i) {
        ExprId a = (i == 0) ? il.Register(4, kTmpAux) : il.Add(4, il.Register(4, kTmpAux), il.Const(4, i * 4));
        il.AddInstruction(il.SetRegister(4, d[i], il.Load(4, a)));
      }
      return true;
    }
    case VfpuOp::SvQ: {
      const auto s = vfpu_vec_regs(v.vt, VfpuSize::Q);
      il.AddInstruction(il.SetRegister(4, kTmpAux, eff_addr(il, v.gpr, v.simm)));
      for (uint8_t i = 0; i < 4; ++i) {
        ExprId a = (i == 0) ? il.Register(4, kTmpAux) : il.Add(4, il.Register(4, kTmpAux), il.Const(4, i * 4));
        il.AddInstruction(il.Store(4, a, il.Register(4, s[i])));
      }
      return true;
    }
    case VfpuOp::LvlQ:
    case VfpuOp::LvrQ: {
      // Unpaired fallback: load 4 words starting at addr-12 (lvl) or addr (lvr).
      const auto d = vfpu_vec_regs(v.vt, VfpuSize::Q);
      const int32_t base_off = (v.op == VfpuOp::LvlQ) ? (v.simm - 12) : v.simm;
      il.AddInstruction(il.SetRegister(4, kTmpAux, eff_addr(il, v.gpr, base_off)));
      for (uint8_t i = 0; i < 4; ++i) {
        ExprId a = (i == 0) ? il.Register(4, kTmpAux) : il.Add(4, il.Register(4, kTmpAux), il.Const(4, i * 4));
        il.AddInstruction(il.SetRegister(4, d[i], il.Load(4, a)));
      }
      return true;
    }
    case VfpuOp::SvlQ:
    case VfpuOp::SvrQ: {
      const auto s = vfpu_vec_regs(v.vt, VfpuSize::Q);
      const int32_t base_off = (v.op == VfpuOp::SvlQ) ? (v.simm - 12) : v.simm;
      il.AddInstruction(il.SetRegister(4, kTmpAux, eff_addr(il, v.gpr, base_off)));
      for (uint8_t i = 0; i < 4; ++i) {
        ExprId a = (i == 0) ? il.Register(4, kTmpAux) : il.Add(4, il.Register(4, kTmpAux), il.Const(4, i * 4));
        il.AddInstruction(il.Store(4, a, il.Register(4, s[i])));
      }
      return true;
    }

    // Immediate loads
    case VfpuOp::Viim:
      il.AddInstruction(il.SetRegister(4, kTmpD, il.FloatConstSingle(static_cast<float>(v.simm))));
      commit_vec_with_dpfx(il, v.vd, VfpuSize::S, pfx.dpfx_known, pfx.dpfx, kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    case VfpuOp::Vfim:
      il.AddInstruction(il.SetRegister(4, kTmpD, il.FloatConstSingle(vfpu_half_to_float(static_cast<uint16_t>(v.uimm)))));
      commit_vec_with_dpfx(il, v.vd, VfpuSize::S, pfx.dpfx_known, pfx.dpfx, kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;

    // Sync / nop
    case VfpuOp::Vnop:
      il.AddInstruction(il.Nop());
      return true;
    case VfpuOp::Vsync:
      il.AddInstruction(il.Intrinsic({}, INTRIN_VFPU_SYNC, {}));
      return true;
    case VfpuOp::Vflush:
      il.AddInstruction(il.Intrinsic({}, INTRIN_VFPU_FLUSH, {}));
      return true;

    // Binary lane-wise vector float ops (vadd, vsub, vmul, vmin, vmax, vscmp, vsge, vslt, vsbn)
    case VfpuOp::Vadd:
    case VfpuOp::Vsub:
    case VfpuOp::Vmul:
    case VfpuOp::Vmin:
    case VfpuOp::Vmax:
    case VfpuOp::Vscmp:
    case VfpuOp::Vsge:
    case VfpuOp::Vslt:
    case VfpuOp::Vsbn: {
      snapshot_vec_with_prefix(il, v.vs, v.size, pfx.spfx_known, pfx.spfx, kTmpS);
      snapshot_vec_with_prefix(il, v.vt, v.size, pfx.tpfx_known, pfx.tpfx, kTmpT);
      for (uint8_t i = 0; i < n; ++i) {
        ExprId s = il.Register(4, kTmpS + i);
        ExprId t = il.Register(4, kTmpT + i);
        if (v.op == VfpuOp::Vadd) {
          il.AddInstruction(il.SetRegister(4, kTmpD + i, il.FloatAdd(4, s, t)));
        } else if (v.op == VfpuOp::Vsub) {
          il.AddInstruction(il.SetRegister(4, kTmpD + i, il.FloatSub(4, s, t)));
        } else if (v.op == VfpuOp::Vmul) {
          il.AddInstruction(il.SetRegister(4, kTmpD + i, il.FloatMult(4, s, t)));
        } else if (v.op == VfpuOp::Vmin) {
          il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + i)}, INTRIN_FPU_MIN_S, {s, t}));
        } else if (v.op == VfpuOp::Vmax) {
          il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + i)}, INTRIN_FPU_MAX_S, {s, t}));
        } else if (v.op == VfpuOp::Vsbn) {
          il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + i)}, INTRIN_VFPU_SBN, {s, t}));
        } else if (v.op == VfpuOp::Vscmp) {
          il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + i)}, INTRIN_VFPU_SGN, {il.FloatSub(4, s, t)}));
        } else if (v.op == VfpuOp::Vsge) {
          il.AddInstruction(
              il.SetRegister(4, kTmpD + i, il.IntToFloat(4, il.BoolToInt(4, il.FloatCompareGreaterEqual(4, s, t)))));
        } else {
          // Vslt
          il.AddInstruction(
              il.SetRegister(4, kTmpD + i, il.IntToFloat(4, il.BoolToInt(4, il.FloatCompareLessThan(4, s, t)))));
        }
      }
      const bool d_mask_only = (v.op == VfpuOp::Vsge || v.op == VfpuOp::Vslt);
      commit_vec_with_dpfx(il, v.vd, v.size, pfx.dpfx_known, pfx.dpfx, kTmpD, d_mask_only);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }

    // vdiv: hardware applies S/T/D prefix ONLY to the last lane (n-1)!
    case VfpuOp::Vdiv: {
      snapshot_vec_with_prefix(il, v.vs, v.size, true, VfpuPrefixState::kDefaultST, kTmpS);
      snapshot_vec_with_prefix(il, v.vt, v.size, true, VfpuPrefixState::kDefaultST, kTmpT);
      if (pfx.spfx_known && pfx.spfx != VfpuPrefixState::kDefaultST) {
        apply_st_prefix(il, pfx.spfx, 1, kTmpS + (n - 1), kTmpAux);
        il.AddInstruction(il.SetRegister(4, kTmpS + (n - 1), il.Register(4, kTmpAux)));
      }
      if (pfx.tpfx_known && pfx.tpfx != VfpuPrefixState::kDefaultST) {
        apply_st_prefix(il, pfx.tpfx, 1, kTmpT + (n - 1), kTmpAux);
        il.AddInstruction(il.SetRegister(4, kTmpT + (n - 1), il.Register(4, kTmpAux)));
      }
      for (uint8_t i = 0; i < n; ++i) {
        il.AddInstruction(il.SetRegister(4, kTmpD + i, il.FloatDiv(4, il.Register(4, kTmpS + i), il.Register(4, kTmpT + i))));
      }
      const uint32_t d_last = dpfx_last_lane_only(pfx.dpfx, static_cast<uint8_t>(n - 1));
      commit_vec_with_dpfx(il, v.vd, v.size, pfx.dpfx_known, d_last, kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }

    // Vector dot / homogeneous dot / determinant / scale / cross
    case VfpuOp::Vdot: {
      snapshot_vec_with_prefix(il, v.vs, v.size, pfx.spfx_known, pfx.spfx, kTmpS);
      snapshot_vec_with_prefix(il, v.vt, v.size, pfx.tpfx_known, pfx.tpfx, kTmpT);
      ExprId acc = il.FloatMult(4, il.Register(4, kTmpS), il.Register(4, kTmpT));
      for (uint8_t i = 1; i < n; ++i) {
        acc = il.FloatAdd(4, acc, il.FloatMult(4, il.Register(4, kTmpS + i), il.Register(4, kTmpT + i)));
      }
      il.AddInstruction(il.SetRegister(4, kTmpD, acc));
      commit_vec_with_dpfx(il, v.vd, VfpuSize::S, pfx.dpfx_known, pfx.dpfx, kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }
    case VfpuOp::Vhdp: {
      // Homogeneous dot: S[n-1] forced to constant 1.0f (merging over SPFX)!
      uint32_t spfx_eff = pfx.spfx;
      const uint8_t last = static_cast<uint8_t>(n - 1);
      spfx_eff = (spfx_eff & ~(3u << (last * 2)) & ~(1u << (8 + last))) | (1u << (last * 2)) | (1u << (12 + last));
      snapshot_vec_with_prefix(il, v.vs, v.size, pfx.spfx_known, spfx_eff, kTmpS);
      snapshot_vec_with_prefix(il, v.vt, v.size, pfx.tpfx_known, pfx.tpfx, kTmpT);
      ExprId acc = il.FloatMult(4, il.Register(4, kTmpS), il.Register(4, kTmpT));
      for (uint8_t i = 1; i < n; ++i) {
        acc = il.FloatAdd(4, acc, il.FloatMult(4, il.Register(4, kTmpS + i), il.Register(4, kTmpT + i)));
      }
      il.AddInstruction(il.SetRegister(4, kTmpD, acc));
      commit_vec_with_dpfx(il, v.vd, VfpuSize::S, pfx.dpfx_known, pfx.dpfx, kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }
    case VfpuOp::Vscl: {
      snapshot_vec_with_prefix(il, v.vs, v.size, pfx.spfx_known, pfx.spfx, kTmpS);
      const auto t_reg = vfpu_vec_regs(v.vt, VfpuSize::S);
      il.AddInstruction(il.SetRegister(4, kTmpT, il.Register(4, t_reg[0])));
      if (pfx.tpfx_known && pfx.tpfx != VfpuPrefixState::kDefaultST) {
        // Hardware broadcasts scalar vt across all lanes with TPFX abs/neg/const applied.
        for (uint8_t i = 1; i < n; ++i) il.AddInstruction(il.SetRegister(4, kTmpT + i, il.Register(4, kTmpT)));
        const uint32_t tpfx_bcast = (pfx.tpfx & 0xFFF00u);  // swizzle forced to x,x,x,x
        apply_st_prefix(il, tpfx_bcast, n, kTmpT, kTmpAux);
        for (uint8_t i = 0; i < n; ++i) il.AddInstruction(il.SetRegister(4, kTmpT + i, il.Register(4, kTmpAux + i)));
      } else {
        for (uint8_t i = 1; i < n; ++i) il.AddInstruction(il.SetRegister(4, kTmpT + i, il.Register(4, kTmpT)));
      }
      for (uint8_t i = 0; i < n; ++i) {
        il.AddInstruction(il.SetRegister(4, kTmpD + i, il.FloatMult(4, il.Register(4, kTmpS + i), il.Register(4, kTmpT + i))));
      }
      commit_vec_with_dpfx(il, v.vd, v.size, pfx.dpfx_known, pfx.dpfx, kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }
    case VfpuOp::Vcrs: {
      // Half cross product: [s.y*t.z, s.z*t.x, s.x*t.y]
      snapshot_vec_with_prefix(il, v.vs, VfpuSize::T, pfx.spfx_known, pfx.spfx, kTmpS);
      snapshot_vec_with_prefix(il, v.vt, VfpuSize::T, pfx.tpfx_known, pfx.tpfx, kTmpT);
      il.AddInstruction(il.SetRegister(4, kTmpD + 0, il.FloatMult(4, il.Register(4, kTmpS + 1), il.Register(4, kTmpT + 2))));
      il.AddInstruction(il.SetRegister(4, kTmpD + 1, il.FloatMult(4, il.Register(4, kTmpS + 2), il.Register(4, kTmpT + 0))));
      il.AddInstruction(il.SetRegister(4, kTmpD + 2, il.FloatMult(4, il.Register(4, kTmpS + 0), il.Register(4, kTmpT + 1))));
      commit_vec_with_dpfx(il, v.vd, VfpuSize::T, pfx.dpfx_known, pfx.dpfx, kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }
    case VfpuOp::Vdet: {
      snapshot_vec_with_prefix(il, v.vs, VfpuSize::P, pfx.spfx_known, pfx.spfx, kTmpS);
      snapshot_vec_with_prefix(il, v.vt, VfpuSize::P, pfx.tpfx_known, pfx.tpfx, kTmpT);
      ExprId det = il.FloatSub(4, il.FloatMult(4, il.Register(4, kTmpS + 0), il.Register(4, kTmpT + 1)),
                               il.FloatMult(4, il.Register(4, kTmpS + 1), il.Register(4, kTmpT + 0)));
      il.AddInstruction(il.SetRegister(4, kTmpD, det));
      commit_vec_with_dpfx(il, v.vd, VfpuSize::S, pfx.dpfx_known, pfx.dpfx, kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }

    // vcmp: updates CC[0..n-1] (preserving CC[n..3]!), CC[4]=ANY, CC[5]=ALL; ignores DPFX!
    case VfpuOp::Vcmp: {
      snapshot_vec_with_prefix(il, v.vs, v.size, pfx.spfx_known, pfx.spfx, kTmpS);
      snapshot_vec_with_prefix(il, v.vt, v.size, pfx.tpfx_known, pfx.tpfx, kTmpT);
      for (uint8_t i = 0; i < n; ++i) {
        il.AddInstruction(il.SetFlag(FLAG_VFPU_CC0 + i,
                                     vcmp_lane_expr(il, v.imm8, il.Register(4, kTmpS + i), il.Register(4, kTmpT + i))));
      }
      ExprId any_e = il.Flag(FLAG_VFPU_CC0);
      ExprId all_e = il.Flag(FLAG_VFPU_CC0);
      for (uint8_t i = 1; i < n; ++i) {
        any_e = il.Or(0, any_e, il.Flag(FLAG_VFPU_CC0 + i));
        all_e = il.And(0, all_e, il.Flag(FLAG_VFPU_CC0 + i));
      }
      il.AddInstruction(il.SetFlag(FLAG_VFPU_CC4, any_e));
      il.AddInstruction(il.SetFlag(FLAG_VFPU_CC5, all_e));
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }

    // vcmovt / vcmovf: TPFX applies to old vd; imm8==6 selects per-lane CC[i]!
    case VfpuOp::Vcmovt:
    case VfpuOp::Vcmovf: {
      snapshot_vec_with_prefix(il, v.vs, v.size, pfx.spfx_known, pfx.spfx, kTmpS);
      snapshot_vec_with_prefix(il, v.vd, v.size, pfx.tpfx_known, pfx.tpfx, kTmpT);
      const bool move_if_true = (v.op == VfpuOp::Vcmovt);
      for (uint8_t i = 0; i < n; ++i) {
        ExprId cond = 0;
        if (v.imm8 == 6) {
          cond = il.Flag(FLAG_VFPU_CC0 + i);
        } else if (v.imm8 < 6) {
          cond = il.Flag(FLAG_VFPU_CC0 + v.imm8);
        } else {
          cond = il.Const(0, 0);
        }
        if (!move_if_true) cond = il.Not(0, cond);
        LowLevelILLabel t_lbl, f_lbl, done_lbl;
        il.AddInstruction(il.If(cond, t_lbl, f_lbl));
        il.MarkLabel(t_lbl);
        il.AddInstruction(il.SetRegister(4, kTmpD + i, il.Register(4, kTmpS + i)));
        il.AddInstruction(il.Goto(done_lbl));
        il.MarkLabel(f_lbl);
        il.AddInstruction(il.SetRegister(4, kTmpD + i, il.Register(4, kTmpT + i)));
        il.MarkLabel(done_lbl);
      }
      commit_vec_with_dpfx(il, v.vd, v.size, pfx.dpfx_known, pfx.dpfx, kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }

    // Unary & init ops (VFPU4 / VFPU9 / VCST)
    case VfpuOp::Vmov:
    case VfpuOp::Vabs:
    case VfpuOp::Vneg:
    case VfpuOp::Vsat0:
    case VfpuOp::Vsat1:
    case VfpuOp::Vocp:
    case VfpuOp::Vsgn: {
      snapshot_vec_with_prefix(il, v.vs, v.size, pfx.spfx_known, pfx.spfx, kTmpS);
      for (uint8_t i = 0; i < n; ++i) {
        ExprId s = il.Register(4, kTmpS + i);
        if (v.op == VfpuOp::Vmov) {
          il.AddInstruction(il.SetRegister(4, kTmpD + i, s));
        } else if (v.op == VfpuOp::Vabs) {
          il.AddInstruction(il.SetRegister(4, kTmpD + i, il.FloatAbs(4, s)));
        } else if (v.op == VfpuOp::Vneg) {
          il.AddInstruction(il.SetRegister(4, kTmpD + i, il.FloatNeg(4, s)));
        } else if (v.op == VfpuOp::Vsat0) {
          il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + i)}, INTRIN_VFPU_SAT0, {s}));
        } else if (v.op == VfpuOp::Vsat1) {
          il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + i)}, INTRIN_VFPU_SAT1, {s}));
        } else if (v.op == VfpuOp::Vocp) {
          il.AddInstruction(il.SetRegister(4, kTmpD + i, il.FloatSub(4, il.FloatConstSingle(1.0f), s)));
        } else {
          il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + i)}, INTRIN_VFPU_SGN, {s}));
        }
      }
      commit_vec_with_dpfx(il, v.vd, v.size, pfx.dpfx_known, pfx.dpfx, kTmpD, v.op == VfpuOp::Vsat1);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }

    case VfpuOp::Vzero:
    case VfpuOp::Vone:
    case VfpuOp::Vcst: {
      const float val = (v.op == VfpuOp::Vzero) ? 0.0f : ((v.op == VfpuOp::Vone) ? 1.0f : vcst_value(v.imm8));
      for (uint8_t i = 0; i < n; ++i) {
        il.AddInstruction(il.SetRegister(4, kTmpD + i, il.FloatConstSingle(val)));
      }
      commit_vec_with_dpfx(il, v.vd, v.size, pfx.dpfx_known, pfx.dpfx, kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }
    case VfpuOp::Vidt: {
      // Sets lane matching (vd & 3) to 1.0f, others to 0.0f.
      const uint8_t one_lane = v.vd & 3u;
      for (uint8_t i = 0; i < n; ++i) {
        il.AddInstruction(il.SetRegister(4, kTmpD + i, il.FloatConstSingle(i == one_lane ? 1.0f : 0.0f)));
      }
      commit_vec_with_dpfx(il, v.vd, v.size, pfx.dpfx_known, pfx.dpfx, kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }

    // Transcendentals: hardware applies prefixes ONLY to the last lane (n-1)!
    case VfpuOp::Vrcp: case VfpuOp::Vrsq: case VfpuOp::Vsin: case VfpuOp::Vcos:
    case VfpuOp::Vexp2: case VfpuOp::Vlog2: case VfpuOp::Vsqrt: case VfpuOp::Vasin:
    case VfpuOp::Vnrcp: case VfpuOp::Vnsin: case VfpuOp::Vrexp2: {
      snapshot_vec_with_prefix(il, v.vs, v.size, true, VfpuPrefixState::kDefaultST, kTmpS);
      if (pfx.spfx_known && pfx.spfx != VfpuPrefixState::kDefaultST) {
        apply_st_prefix(il, pfx.spfx, 1, kTmpS + (n - 1), kTmpAux);
        il.AddInstruction(il.SetRegister(4, kTmpS + (n - 1), il.Register(4, kTmpAux)));
      }
      for (uint8_t i = 0; i < n; ++i) {
        ExprId s = il.Register(4, kTmpS + i);
        switch (v.op) {
          case VfpuOp::Vsqrt:
            il.AddInstruction(il.SetRegister(4, kTmpD + i, il.FloatSqrt(4, s)));
            break;
          case VfpuOp::Vrcp:
            il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + i)}, INTRIN_VFPU_RCP, {s}));
            break;
          case VfpuOp::Vnrcp:
            il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpAux)}, INTRIN_VFPU_RCP, {s}));
            il.AddInstruction(il.SetRegister(4, kTmpD + i, il.FloatNeg(4, il.Register(4, kTmpAux))));
            break;
          case VfpuOp::Vrsq:
            il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + i)}, INTRIN_VFPU_RSQ, {s}));
            break;
          case VfpuOp::Vsin:
            il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + i)}, INTRIN_VFPU_SIN, {s}));
            break;
          case VfpuOp::Vnsin:
            il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpAux)}, INTRIN_VFPU_SIN, {s}));
            il.AddInstruction(il.SetRegister(4, kTmpD + i, il.FloatNeg(4, il.Register(4, kTmpAux))));
            break;
          case VfpuOp::Vcos:
            il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + i)}, INTRIN_VFPU_COS, {s}));
            break;
          case VfpuOp::Vexp2:
            il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + i)}, INTRIN_VFPU_EXP2, {s}));
            break;
          case VfpuOp::Vrexp2:
            il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpAux)}, INTRIN_VFPU_EXP2, {il.FloatNeg(4, s)}));
            il.AddInstruction(il.SetRegister(4, kTmpD + i, il.Register(4, kTmpAux)));
            break;
          case VfpuOp::Vlog2:
            il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + i)}, INTRIN_VFPU_LOG2, {s}));
            break;
          case VfpuOp::Vasin:
            il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + i)}, INTRIN_VFPU_ASIN, {s}));
            break;
          default:
            break;
        }
      }
      const uint32_t d_last = dpfx_last_lane_only(pfx.dpfx, static_cast<uint8_t>(n - 1));
      commit_vec_with_dpfx(il, v.vd, v.size, pfx.dpfx_known, d_last, kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }

    // Horizontal sum / average / butterfly / sort / socp
    case VfpuOp::Vfad:
    case VfpuOp::Vavg: {
      snapshot_vec_with_prefix(il, v.vs, v.size, pfx.spfx_known, pfx.spfx, kTmpS);
      ExprId sum = il.Register(4, kTmpS);
      for (uint8_t i = 1; i < n; ++i) sum = il.FloatAdd(4, sum, il.Register(4, kTmpS + i));
      if (v.op == VfpuOp::Vavg) sum = il.FloatDiv(4, sum, il.FloatConstSingle(static_cast<float>(n)));
      il.AddInstruction(il.SetRegister(4, kTmpD, sum));
      commit_vec_with_dpfx(il, v.vd, VfpuSize::S, pfx.dpfx_known, pfx.dpfx, kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }
    case VfpuOp::Vbfy1: {
      snapshot_vec_with_prefix(il, v.vs, v.size, pfx.spfx_known, pfx.spfx, kTmpS);
      il.AddInstruction(il.SetRegister(4, kTmpD + 0, il.FloatAdd(4, il.Register(4, kTmpS + 0), il.Register(4, kTmpS + 1))));
      il.AddInstruction(il.SetRegister(4, kTmpD + 1, il.FloatSub(4, il.Register(4, kTmpS + 0), il.Register(4, kTmpS + 1))));
      if (n == 4) {
        il.AddInstruction(il.SetRegister(4, kTmpD + 2, il.FloatAdd(4, il.Register(4, kTmpS + 2), il.Register(4, kTmpS + 3))));
        il.AddInstruction(il.SetRegister(4, kTmpD + 3, il.FloatSub(4, il.Register(4, kTmpS + 2), il.Register(4, kTmpS + 3))));
      }
      commit_vec_with_dpfx(il, v.vd, v.size, pfx.dpfx_known, pfx.dpfx, kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }
    case VfpuOp::Vbfy2: {
      snapshot_vec_with_prefix(il, v.vs, VfpuSize::Q, pfx.spfx_known, pfx.spfx, kTmpS);
      il.AddInstruction(il.SetRegister(4, kTmpD + 0, il.FloatAdd(4, il.Register(4, kTmpS + 0), il.Register(4, kTmpS + 2))));
      il.AddInstruction(il.SetRegister(4, kTmpD + 1, il.FloatAdd(4, il.Register(4, kTmpS + 1), il.Register(4, kTmpS + 3))));
      il.AddInstruction(il.SetRegister(4, kTmpD + 2, il.FloatSub(4, il.Register(4, kTmpS + 0), il.Register(4, kTmpS + 2))));
      il.AddInstruction(il.SetRegister(4, kTmpD + 3, il.FloatSub(4, il.Register(4, kTmpS + 1), il.Register(4, kTmpS + 3))));
      commit_vec_with_dpfx(il, v.vd, VfpuSize::Q, pfx.dpfx_known, pfx.dpfx, kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }
    case VfpuOp::Vsrt1: case VfpuOp::Vsrt2: case VfpuOp::Vsrt3: case VfpuOp::Vsrt4: {
      snapshot_vec_with_prefix(il, v.vs, VfpuSize::Q, pfx.spfx_known, pfx.spfx, kTmpS);
      // Pairwise min/max network across 4 lanes
      const bool asc = (v.op == VfpuOp::Vsrt1 || v.op == VfpuOp::Vsrt2);
      const uint32_t op_a = asc ? INTRIN_FPU_MIN_S : INTRIN_FPU_MAX_S;
      const uint32_t op_b = asc ? INTRIN_FPU_MAX_S : INTRIN_FPU_MIN_S;
      if (v.op == VfpuOp::Vsrt1 || v.op == VfpuOp::Vsrt3) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + 0)}, op_a, {il.Register(4, kTmpS + 0), il.Register(4, kTmpS + 1)}));
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + 1)}, op_b, {il.Register(4, kTmpS + 0), il.Register(4, kTmpS + 1)}));
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + 2)}, op_a, {il.Register(4, kTmpS + 2), il.Register(4, kTmpS + 3)}));
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + 3)}, op_b, {il.Register(4, kTmpS + 2), il.Register(4, kTmpS + 3)}));
      } else {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + 0)}, op_a, {il.Register(4, kTmpS + 0), il.Register(4, kTmpS + 3)}));
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + 1)}, op_a, {il.Register(4, kTmpS + 1), il.Register(4, kTmpS + 2)}));
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + 2)}, op_b, {il.Register(4, kTmpS + 1), il.Register(4, kTmpS + 2)}));
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + 3)}, op_b, {il.Register(4, kTmpS + 0), il.Register(4, kTmpS + 3)}));
      }
      commit_vec_with_dpfx(il, v.vd, VfpuSize::Q, pfx.dpfx_known, pfx.dpfx, kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }
    case VfpuOp::Vsocp: {
      snapshot_vec_with_prefix(il, v.vs, v.size, pfx.spfx_known, pfx.spfx, kTmpS);
      const VfpuSize dsz = double_size(v.size);
      for (uint8_t i = 0; i < n; ++i) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpAux)}, INTRIN_VFPU_SAT0, {il.Register(4, kTmpS + i)}));
        il.AddInstruction(il.SetRegister(4, kTmpD + i * 2 + 0, il.FloatSub(4, il.FloatConstSingle(1.0f), il.Register(4, kTmpAux))));
        il.AddInstruction(il.SetRegister(4, kTmpD + i * 2 + 1, il.Register(4, kTmpAux)));
      }
      commit_vec_with_dpfx(il, v.vd, dsz, pfx.dpfx_known, pfx.dpfx, kTmpD, true /* D-mask only */);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }

    // Float <-> Int / Half / Packed conversions & exponent ops
    case VfpuOp::Vf2in: case VfpuOp::Vf2iz: case VfpuOp::Vf2iu: case VfpuOp::Vf2id: case VfpuOp::Vi2f: {
      snapshot_vec_with_prefix(il, v.vs, v.size, pfx.spfx_known, pfx.spfx, kTmpS);
      uint32_t intrin = INTRIN_VFPU_F2IN;
      if (v.op == VfpuOp::Vf2iz) intrin = INTRIN_VFPU_F2IZ;
      else if (v.op == VfpuOp::Vf2iu) intrin = INTRIN_VFPU_F2IU;
      else if (v.op == VfpuOp::Vf2id) intrin = INTRIN_VFPU_F2ID;
      else if (v.op == VfpuOp::Vi2f) intrin = INTRIN_VFPU_I2F;
      for (uint8_t i = 0; i < n; ++i) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + i)}, intrin,
                                       {il.Register(4, kTmpS + i), il.Const(4, v.imm8)}));
      }
      commit_vec_with_dpfx(il, v.vd, v.size, pfx.dpfx_known, pfx.dpfx, kTmpD, v.op != VfpuOp::Vi2f);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }
    case VfpuOp::Vwbn: {
      snapshot_vec_with_prefix(il, v.vs, v.size, pfx.spfx_known, pfx.spfx, kTmpS);
      for (uint8_t i = 0; i < n; ++i) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + i)}, INTRIN_VFPU_WBN,
                                       {il.Register(4, kTmpS + i), il.Const(4, v.imm8)}));
      }
      commit_vec_with_dpfx(il, v.vd, v.size, pfx.dpfx_known, pfx.dpfx, kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }
    case VfpuOp::Vsbz:
    case VfpuOp::Vlgb: {
      snapshot_vec_with_prefix(il, v.vs, v.size, pfx.spfx_known, pfx.spfx, kTmpS);
      const uint32_t intrin = (v.op == VfpuOp::Vsbz) ? INTRIN_VFPU_SBZ : INTRIN_VFPU_LGB;
      for (uint8_t i = 0; i < n; ++i) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + i)}, intrin, {il.Register(4, kTmpS + i)}));
      }
      commit_vec_with_dpfx(il, v.vd, v.size, pfx.dpfx_known, pfx.dpfx, kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }
    case VfpuOp::Vf2h: {
      snapshot_vec_with_prefix(il, v.vs, v.size, pfx.spfx_known, pfx.spfx, kTmpS);
      const VfpuSize dsz = half_size(v.size);
      const uint8_t dn = static_cast<uint8_t>(dsz);
      for (uint8_t i = 0; i < dn; ++i) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + i)}, INTRIN_VFPU_F2H,
                                       {il.Register(4, kTmpS + i * 2), il.Register(4, kTmpS + i * 2 + 1)}));
      }
      commit_vec_with_dpfx(il, v.vd, dsz, pfx.dpfx_known, pfx.dpfx, kTmpD, true);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }
    case VfpuOp::Vh2f: {
      snapshot_vec_with_prefix(il, v.vs, v.size, pfx.spfx_known, pfx.spfx, kTmpS);
      const VfpuSize dsz = double_size(v.size);
      for (uint8_t i = 0; i < n; ++i) {
        il.AddInstruction(il.Intrinsic(
            {RegisterOrFlag::Register(kTmpD + i * 2), RegisterOrFlag::Register(kTmpD + i * 2 + 1)}, INTRIN_VFPU_H2F,
            {il.Register(4, kTmpS + i)}));
      }
      commit_vec_with_dpfx(il, v.vd, dsz, pfx.dpfx_known, pfx.dpfx, kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }
    case VfpuOp::Vuc2i:
    case VfpuOp::Vc2i: {
      snapshot_vec_with_prefix(il, v.vs, VfpuSize::S, pfx.spfx_known, pfx.spfx, kTmpS);
      const uint32_t intrin = (v.op == VfpuOp::Vuc2i) ? INTRIN_VFPU_UC2I : INTRIN_VFPU_C2I;
      il.AddInstruction(il.Intrinsic(
          {RegisterOrFlag::Register(kTmpD + 0), RegisterOrFlag::Register(kTmpD + 1),
           RegisterOrFlag::Register(kTmpD + 2), RegisterOrFlag::Register(kTmpD + 3)},
          intrin, {il.Register(4, kTmpS)}));
      commit_vec_with_dpfx(il, v.vd, VfpuSize::Q, pfx.dpfx_known, pfx.dpfx, kTmpD, true);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }
    case VfpuOp::Vus2i:
    case VfpuOp::Vs2i: {
      snapshot_vec_with_prefix(il, v.vs, v.size, pfx.spfx_known, pfx.spfx, kTmpS);
      const uint32_t intrin = (v.op == VfpuOp::Vus2i) ? INTRIN_VFPU_US2I : INTRIN_VFPU_S2I;
      const VfpuSize dsz = double_size(v.size);
      for (uint8_t i = 0; i < n; ++i) {
        il.AddInstruction(il.Intrinsic(
            {RegisterOrFlag::Register(kTmpD + i * 2), RegisterOrFlag::Register(kTmpD + i * 2 + 1)}, intrin,
            {il.Register(4, kTmpS + i)}));
      }
      commit_vec_with_dpfx(il, v.vd, dsz, pfx.dpfx_known, pfx.dpfx, kTmpD, true);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }
    case VfpuOp::Vi2uc:
    case VfpuOp::Vi2c: {
      snapshot_vec_with_prefix(il, v.vs, VfpuSize::Q, pfx.spfx_known, pfx.spfx, kTmpS);
      const uint32_t intrin = (v.op == VfpuOp::Vi2uc) ? INTRIN_VFPU_I2UC : INTRIN_VFPU_I2C;
      il.AddInstruction(il.Intrinsic(
          {RegisterOrFlag::Register(kTmpD)}, intrin,
          {il.Register(4, kTmpS + 0), il.Register(4, kTmpS + 1), il.Register(4, kTmpS + 2), il.Register(4, kTmpS + 3)}));
      commit_vec_with_dpfx(il, v.vd, VfpuSize::S, pfx.dpfx_known, pfx.dpfx, kTmpD, true);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }
    case VfpuOp::Vi2us:
    case VfpuOp::Vi2s: {
      snapshot_vec_with_prefix(il, v.vs, v.size, pfx.spfx_known, pfx.spfx, kTmpS);
      const uint32_t intrin = (v.op == VfpuOp::Vi2us) ? INTRIN_VFPU_I2US : INTRIN_VFPU_I2S;
      const VfpuSize dsz = half_size(v.size);
      const uint8_t dn = static_cast<uint8_t>(dsz);
      for (uint8_t i = 0; i < dn; ++i) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + i)}, intrin,
                                       {il.Register(4, kTmpS + i * 2), il.Register(4, kTmpS + i * 2 + 1)}));
      }
      commit_vec_with_dpfx(il, v.vd, dsz, pfx.dpfx_known, pfx.dpfx, kTmpD, true);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }
    case VfpuOp::Vt4444:
    case VfpuOp::Vt5551:
    case VfpuOp::Vt5650: {
      snapshot_vec_with_prefix(il, v.vs, VfpuSize::Q, pfx.spfx_known, pfx.spfx, kTmpS);
      const uint32_t intrin =
          (v.op == VfpuOp::Vt4444) ? INTRIN_VFPU_T4444 : (v.op == VfpuOp::Vt5551 ? INTRIN_VFPU_T5551 : INTRIN_VFPU_T5650);
      il.AddInstruction(il.Intrinsic(
          {RegisterOrFlag::Register(kTmpD + 0), RegisterOrFlag::Register(kTmpD + 1)}, intrin,
          {il.Register(4, kTmpS + 0), il.Register(4, kTmpS + 1), il.Register(4, kTmpS + 2), il.Register(4, kTmpS + 3)}));
      commit_vec_with_dpfx(il, v.vd, VfpuSize::P, pfx.dpfx_known, pfx.dpfx, kTmpD, true);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }

    // PRNG ops
    case VfpuOp::Vrnds: {
      const auto s = vfpu_vec_regs(v.vs, VfpuSize::S);
      il.AddInstruction(il.Intrinsic({}, INTRIN_VFPU_RNDS, {il.Register(4, s[0])}));
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }
    case VfpuOp::VrndI:
    case VfpuOp::VrndF1:
    case VfpuOp::VrndF2: {
      const uint32_t intrin =
          (v.op == VfpuOp::VrndI) ? INTRIN_VFPU_RNDI : (v.op == VfpuOp::VrndF1 ? INTRIN_VFPU_RNDF1 : INTRIN_VFPU_RNDF2);
      for (uint8_t i = 0; i < n; ++i) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpD + i)}, intrin, {}));
      }
      const uint32_t d_last = dpfx_last_lane_only(pfx.dpfx, static_cast<uint8_t>(n - 1));
      commit_vec_with_dpfx(il, v.vd, v.size, pfx.dpfx_known, d_last, kTmpD, v.op == VfpuOp::VrndI);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }

    // Cross product & Quaternion multiply (last-element-only DPFX)
    case VfpuOp::Vcrsp: {
      snapshot_vec_with_prefix(il, v.vs, VfpuSize::T, true, VfpuPrefixState::kDefaultST, kTmpS);
      snapshot_vec_with_prefix(il, v.vt, VfpuSize::T, true, VfpuPrefixState::kDefaultST, kTmpT);
      auto s = [&](uint8_t i) { return il.Register(4, kTmpS + i); };
      auto t = [&](uint8_t i) { return il.Register(4, kTmpT + i); };
      il.AddInstruction(il.SetRegister(4, kTmpD + 0, il.FloatSub(4, il.FloatMult(4, s(1), t(2)), il.FloatMult(4, s(2), t(1)))));
      il.AddInstruction(il.SetRegister(4, kTmpD + 1, il.FloatSub(4, il.FloatMult(4, s(2), t(0)), il.FloatMult(4, s(0), t(2)))));
      il.AddInstruction(il.SetRegister(4, kTmpD + 2, il.FloatSub(4, il.FloatMult(4, s(0), t(1)), il.FloatMult(4, s(1), t(0)))));
      commit_vec_with_dpfx(il, v.vd, VfpuSize::T, pfx.dpfx_known, dpfx_last_lane_only(pfx.dpfx, 2), kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }
    case VfpuOp::Vqmul: {
      snapshot_vec_with_prefix(il, v.vs, VfpuSize::Q, true, VfpuPrefixState::kDefaultST, kTmpS);
      snapshot_vec_with_prefix(il, v.vt, VfpuSize::Q, true, VfpuPrefixState::kDefaultST, kTmpT);
      auto s = [&](uint8_t i) { return il.Register(4, kTmpS + i); };
      auto t = [&](uint8_t i) { return il.Register(4, kTmpT + i); };
      // x = s.x*t.w + s.y*t.z - s.z*t.y + s.w*t.x
      il.AddInstruction(il.SetRegister(
          4, kTmpD + 0,
          il.FloatAdd(4, il.FloatSub(4, il.FloatAdd(4, il.FloatMult(4, s(0), t(3)), il.FloatMult(4, s(1), t(2))),
                                     il.FloatMult(4, s(2), t(1))),
                      il.FloatMult(4, s(3), t(0)))));
      // y = -s.x*t.z + s.y*t.w + s.z*t.x + s.w*t.y
      il.AddInstruction(il.SetRegister(
          4, kTmpD + 1,
          il.FloatAdd(4, il.FloatAdd(4, il.FloatSub(4, il.FloatMult(4, s(1), t(3)), il.FloatMult(4, s(0), t(2))),
                                     il.FloatMult(4, s(2), t(0))),
                      il.FloatMult(4, s(3), t(1)))));
      // z = s.x*t.y - s.y*t.x + s.z*t.w + s.w*t.z
      il.AddInstruction(il.SetRegister(
          4, kTmpD + 2,
          il.FloatAdd(4, il.FloatAdd(4, il.FloatSub(4, il.FloatMult(4, s(0), t(1)), il.FloatMult(4, s(1), t(0))),
                                     il.FloatMult(4, s(2), t(3))),
                      il.FloatMult(4, s(3), t(2)))));
      // w = -s.x*t.x - s.y*t.y - s.z*t.z + s.w*t.w
      il.AddInstruction(il.SetRegister(
          4, kTmpD + 3,
          il.FloatSub(4, il.FloatSub(4, il.FloatSub(4, il.FloatMult(4, s(3), t(3)), il.FloatMult(4, s(0), t(0))),
                                     il.FloatMult(4, s(1), t(1))),
                      il.FloatMult(4, s(2), t(2)))));
      commit_vec_with_dpfx(il, v.vd, VfpuSize::Q, pfx.dpfx_known, dpfx_last_lane_only(pfx.dpfx, 3), kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }

    // Matrix-vector transform: vtfm2/3/4 and vhtfm2/3/4 (does NOT transpose vs!)
    case VfpuOp::Vtfm:
    case VfpuOp::Vhtfm: {
      const auto smat = vfpu_mtx_regs(v.vs, v.size);
      const bool homog = (v.op == VfpuOp::Vhtfm);
      const uint8_t tn = homog ? static_cast<uint8_t>(n - 1) : n;
      const auto tvec = vfpu_vec_regs(v.vt, homog ? static_cast<VfpuSize>(n - 1) : v.size);
      // Snapshot matrix & vector first for full alias safety.
      for (uint8_t j = 0; j < n; ++j) {
        for (uint8_t i = 0; i < n; ++i) {
          il.AddInstruction(il.SetRegister(4, kTmpS + j * 4 + i, il.Register(4, smat[j * 4 + i])));
        }
      }
      for (uint8_t i = 0; i < n; ++i) {
        ExprId tv = (i < tn) ? il.Register(4, tvec[i]) : il.FloatConstSingle(1.0f);
        il.AddInstruction(il.SetRegister(4, kTmpT + i, tv));
      }
      for (uint8_t row = 0; row < n; ++row) {
        ExprId dot = il.FloatMult(4, il.Register(4, kTmpS + row * 4 + 0), il.Register(4, kTmpT + 0));
        for (uint8_t k = 1; k < n; ++k) {
          dot = il.FloatAdd(4, dot, il.FloatMult(4, il.Register(4, kTmpS + row * 4 + k), il.Register(4, kTmpT + k)));
        }
        il.AddInstruction(il.SetRegister(4, kTmpD + row, dot));
      }
      commit_vec_with_dpfx(il, v.vd, v.size, pfx.dpfx_known, dpfx_last_lane_only(pfx.dpfx, static_cast<uint8_t>(n - 1)),
                           kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }

    // Matrix-matrix multiply (d[a][b] = dot(s[b], t[a]); hardware encodes vs pre-transposed!)
    case VfpuOp::Vmmul: {
      const auto smat = vfpu_mtx_regs(v.vs, v.size);
      const auto tmat = vfpu_mtx_regs(v.vt, v.size);
      const auto dmat = vfpu_mtx_regs(v.vd, v.size);
      for (uint8_t j = 0; j < n; ++j) {
        for (uint8_t i = 0; i < n; ++i) {
          il.AddInstruction(il.SetRegister(4, kTmpS + j * 4 + i, il.Register(4, smat[j * 4 + i])));
          il.AddInstruction(il.SetRegister(4, kTmpT + j * 4 + i, il.Register(4, tmat[j * 4 + i])));
        }
      }
      for (uint8_t a = 0; a < n; ++a) {
        for (uint8_t b = 0; b < n; ++b) {
          ExprId dot = il.FloatMult(4, il.Register(4, kTmpS + b * 4 + 0), il.Register(4, kTmpT + a * 4 + 0));
          for (uint8_t k = 1; k < n; ++k) {
            dot = il.FloatAdd(4, dot,
                              il.FloatMult(4, il.Register(4, kTmpS + b * 4 + k), il.Register(4, kTmpT + a * 4 + k)));
          }
          il.AddInstruction(il.SetRegister(4, kTmpD + a * 4 + b, dot));
        }
      }
      for (uint8_t a = 0; a < n; ++a) {
        for (uint8_t b = 0; b < n; ++b) {
          const bool is_last = (a == n - 1 && b == n - 1);
          if (is_last && pfx.dpfx_known && ((pfx.dpfx >> 8) & 1u)) continue;
          il.AddInstruction(il.SetRegister(4, dmat[a * 4 + b], il.Register(4, kTmpD + a * 4 + b)));
        }
      }
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }

    // Matrix move / scale / identity / zero / one
    case VfpuOp::Vmmov:
    case VfpuOp::Vmscl: {
      const auto smat = vfpu_mtx_regs(v.vs, v.size);
      const auto dmat = vfpu_mtx_regs(v.vd, v.size);
      for (uint8_t j = 0; j < n; ++j) {
        for (uint8_t i = 0; i < n; ++i) {
          il.AddInstruction(il.SetRegister(4, kTmpS + j * 4 + i, il.Register(4, smat[j * 4 + i])));
        }
      }
      if (v.op == VfpuOp::Vmscl) {
        const auto sc = vfpu_vec_regs(v.vt, VfpuSize::S);
        il.AddInstruction(il.SetRegister(4, kTmpAux, il.Register(4, sc[0])));
      }
      for (uint8_t j = 0; j < n; ++j) {
        for (uint8_t i = 0; i < n; ++i) {
          ExprId val = il.Register(4, kTmpS + j * 4 + i);
          if (v.op == VfpuOp::Vmscl) val = il.FloatMult(4, val, il.Register(4, kTmpAux));
          il.AddInstruction(il.SetRegister(4, dmat[j * 4 + i], val));
        }
      }
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }
    case VfpuOp::Vmidt:
    case VfpuOp::Vmzero:
    case VfpuOp::Vmone: {
      const auto dmat = vfpu_mtx_regs(v.vd, v.size);
      for (uint8_t j = 0; j < n; ++j) {
        for (uint8_t i = 0; i < n; ++i) {
          float c = 0.0f;
          if (v.op == VfpuOp::Vmone) c = 1.0f;
          else if (v.op == VfpuOp::Vmidt) c = (i == j) ? 1.0f : 0.0f;
          il.AddInstruction(il.SetRegister(4, dmat[j * 4 + i], il.FloatConstSingle(c)));
        }
      }
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }

    // vrot: SPFX[0] (with neg stripped) applies to sin only; DPFX applies to all lanes EXCEPT cosineLane!
    case VfpuOp::Vrot: {
      const bool neg_sin = (v.imm8 & 0x10u) != 0;
      const uint8_t sin_lane = (v.imm8 >> 2) & 3u;
      const uint8_t cos_lane = v.imm8 & 3u;
      const auto s_reg = vfpu_vec_regs(v.vs, VfpuSize::S);
      il.AddInstruction(il.SetRegister(4, kTmpS, il.Register(4, s_reg[0])));
      // Cosine uses original vs (ignores SPFX)
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpAux + 1)}, INTRIN_VFPU_COS, {il.Register(4, kTmpS)}));
      // Sine uses SPFX[0] with neg stripped
      ExprId sin_in = il.Register(4, kTmpS);
      if (pfx.spfx_known && pfx.spfx != VfpuPrefixState::kDefaultST) {
        const uint32_t spfx_no_neg = pfx.spfx & ~(1u << 16);
        apply_st_prefix(il, spfx_no_neg, 1, kTmpS, kTmpAux + 2);
        sin_in = il.Register(4, kTmpAux + 2);
      }
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kTmpAux + 0)}, INTRIN_VFPU_SIN, {sin_in}));
      if (neg_sin) {
        il.AddInstruction(il.SetRegister(4, kTmpAux + 0, il.FloatNeg(4, il.Register(4, kTmpAux + 0))));
      }
      for (uint8_t i = 0; i < n; ++i) {
        ExprId val = il.FloatConstSingle(0.0f);
        if (i == cos_lane) val = il.Register(4, kTmpAux + 1);
        else if (i == sin_lane || sin_lane == cos_lane) val = il.Register(4, kTmpAux + 0);
        il.AddInstruction(il.SetRegister(4, kTmpD + i, val));
      }
      // DPFX applies to all lanes except cosineLane!
      const uint32_t dpfx_rot = pfx.dpfx & ~((3u << (cos_lane * 2)) | (1u << (8 + cos_lane)));
      commit_vec_with_dpfx(il, v.vd, v.size, pfx.dpfx_known, dpfx_rot, kTmpD);
      emit_clear_runtime_prefixes_if_needed(il, pfx);
      return true;
    }

    default:
      il.AddInstruction(il.Unimplemented());
      return true;
  }
}

}  // namespace ps2psp::mips
