#include "mips/mips_context.hpp"
#include "lowlevelilinstruction.h"

#include <cstring>

using namespace BinaryNinja;

namespace ps2psp::mips {

namespace {

inline uint64_t sext64(int32_t v) { return static_cast<uint64_t>(static_cast<int64_t>(v)); }

inline ExprId read_gpr(LowLevelILFunction& il, size_t w, uint32_t r) {
  if (r == REG_ZERO) return il.Const(w, 0);
  return il.Register(w, r);
}

inline ExprId read_gpr32(LowLevelILFunction& il, size_t w, uint32_t r) {
  if (r == REG_ZERO) return il.Const(4, 0);
  if (w == 4) return il.Register(4, r);
  return il.LowPart(4, il.Register(8, r));
}

inline void write_gpr(LowLevelILFunction& il, size_t w, uint32_t r, ExprId val) {
  if (r == REG_ZERO) {
    il.AddInstruction(il.Nop());
    return;
  }
  il.AddInstruction(il.SetRegister(w, r, val));
}

inline void write_gpr32_sext(LowLevelILFunction& il, size_t w, uint32_t r, ExprId val32) {
  if (r == REG_ZERO) {
    il.AddInstruction(il.Nop());
    return;
  }
  if (w == 4) {
    il.AddInstruction(il.SetRegister(4, r, val32));
  } else {
    il.AddInstruction(il.SetRegister(8, r, il.SignExtend(8, val32)));
  }
}

inline ExprId mem_addr_raw(LowLevelILFunction& il, size_t w, uint32_t base, int32_t off) {
  if (base == REG_ZERO) return il.ConstPointer(4, static_cast<uint32_t>(off));
  if (off == 0) return read_gpr(il, w, base);
  return il.Add(w, il.Register(w, base), il.Const(w, sext64(off)));
}

inline ExprId mem_addr(LowLevelILFunction& il, size_t w, uint32_t base, int32_t off) {
  if (base == REG_ZERO) return il.ConstPointer(4, static_cast<uint32_t>(off));
  ExprId ea = mem_addr_raw(il, w, base, off);
  // On R5900 (64-bit GPRs, 32-bit address space), keep $sp/$gp native 8-byte for StackFrameOffset
  // and $gp constant propagation, and truncate all other memory addresses to 4 bytes so KSEG0/KSEG1
  // sign-extended pointers (0xFFFFFFFF80xxxxxx) resolve cleanly in the 32-bit view.
  if (w == 8 && base != REG_SP && base != REG_GP) {
    return il.LowPart(4, ea);
  }
  return ea;
}

inline ExprId mem_addr32(LowLevelILFunction& il, size_t w, uint32_t base, int32_t off) {
  if (base == REG_ZERO) return il.ConstPointer(4, static_cast<uint32_t>(off));
  ExprId ea = mem_addr_raw(il, w, base, off);
  return (w == 8) ? il.LowPart(4, ea) : ea;
}

inline void write_load_gpr(LowLevelILFunction& il, size_t w, uint32_t rt, ExprId val) {
  // Preserve side-effecting/volatile MMIO dummy loads into $zero via kDiscardTemp.
  if (rt == REG_ZERO) {
    il.AddInstruction(il.SetRegister(w, kDiscardTemp, val));
    return;
  }
  il.AddInstruction(il.SetRegister(w, rt, val));
}

inline void write_load_gpr32_sext(LowLevelILFunction& il, size_t w, uint32_t rt, ExprId val32) {
  if (rt == REG_ZERO) {
    il.AddInstruction(il.SetRegister(4, kDiscardTemp, val32));
    return;
  }
  write_gpr32_sext(il, w, rt, val32);
}

bool delay_may_write_gpr(const MipsInsn& d, uint32_t r) {
  if (r == REG_ZERO || d.op == MipsOp::Nop) return false;
  switch (d.op) {
    case MipsOp::Sb:
    case MipsOp::Sh:
    case MipsOp::Sw:
    case MipsOp::Sd:
    case MipsOp::Sq:
    case MipsOp::Swl:
    case MipsOp::Swr:
    case MipsOp::Sdl:
    case MipsOp::Sdr:
    case MipsOp::Swc1:
    case MipsOp::Lwc1:
    case MipsOp::Sqc2:
    case MipsOp::Lqc2:
    case MipsOp::Cache:
    case MipsOp::Pref:
    case MipsOp::Sync:
    case MipsOp::Mthi:
    case MipsOp::Mtlo:
    case MipsOp::Mtsa:
    case MipsOp::Mtsab:
    case MipsOp::Mtsah:
    case MipsOp::Mtc0:
    case MipsOp::Ctc0:
    case MipsOp::Mtdr:
    case MipsOp::Mtc1:
    case MipsOp::Ctc1:
    case MipsOp::Mtic:
    case MipsOp::Wrpgpr:
    case MipsOp::Div:
    case MipsOp::Divu:
    case MipsOp::Madd:
    case MipsOp::Maddu:
    case MipsOp::Msub:
    case MipsOp::Msubu:
    case MipsOp::MmiDiv1:
    case MipsOp::MmiDivu1:
    case MipsOp::MmiMthi1:
    case MipsOp::MmiMtlo1:
    case MipsOp::Pmthl:
    case MipsOp::Qmtc2:
    case MipsOp::Ctc2:
    case MipsOp::Vcallms:
    case MipsOp::Vcallmsr:
    case MipsOp::Vnop:
    case MipsOp::AddS:
    case MipsOp::SubS:
    case MipsOp::MulS:
    case MipsOp::DivS:
    case MipsOp::SqrtS:
    case MipsOp::AbsS:
    case MipsOp::MovS:
    case MipsOp::NegS:
    case MipsOp::RsqrtS:
    case MipsOp::AddaS:
    case MipsOp::SubaS:
    case MipsOp::MulaS:
    case MipsOp::MaddS:
    case MipsOp::MsubS:
    case MipsOp::MaddaS:
    case MipsOp::MsubaS:
    case MipsOp::MaxS:
    case MipsOp::MinS:
    case MipsOp::CvtWS:
    case MipsOp::RoundWS:
    case MipsOp::TruncWS:
    case MipsOp::CeilWS:
    case MipsOp::FloorWS:
    case MipsOp::CvtSW:
    case MipsOp::CmpS:
      return false;
    case MipsOp::VfpuOp:
      // Only mfv / mfvc write a GPR (rt).
      return d.rt == r;
    default:
      if (d.op >= MipsOp::Vadd && d.op <= MipsOp::Vrxor) return false;
      if (d.rd == r || d.rt == r) return true;
      if (r == REG_RA && (d.branch_kind == BranchKind::Call || d.branch_kind == BranchKind::ConditionalCall ||
                          d.branch_kind == BranchKind::IndirectCall)) {
        return true;
      }
      return false;
  }
}

bool delay_clobbers_branch_cond(const MipsInsn& br, const MipsInsn* delay) {
  if (!delay || delay->op == MipsOp::Nop) return false;
  if (delay->op == MipsOp::Invalid) return true;
  switch (br.op) {
    case MipsOp::Beq:
    case MipsOp::Beql:
    case MipsOp::Bne:
    case MipsOp::Bnel:
      return delay_may_write_gpr(*delay, br.rs) || delay_may_write_gpr(*delay, br.rt);
    case MipsOp::Blez:
    case MipsOp::Blezl:
    case MipsOp::Bgtz:
    case MipsOp::Bgtzl:
    case MipsOp::Bltz:
    case MipsOp::Bltzl:
    case MipsOp::Bgez:
    case MipsOp::Bgezl:
    case MipsOp::Bltzal:
    case MipsOp::Bltzall:
    case MipsOp::Bgezal:
    case MipsOp::Bgezall:
      return delay_may_write_gpr(*delay, br.rs);
    case MipsOp::Bc0f:
    case MipsOp::Bc0fl:
    case MipsOp::Bc0t:
    case MipsOp::Bc0tl:
      return delay->op == MipsOp::Mtc0 || delay->op == MipsOp::Ctc0 || delay->op == MipsOp::Mtdr ||
             delay->op == MipsOp::Ei || delay->op == MipsOp::Di || delay->op == MipsOp::Syscall;
    case MipsOp::Bc1f:
    case MipsOp::Bc1fl:
    case MipsOp::Bc1t:
    case MipsOp::Bc1tl:
      return delay->op == MipsOp::CmpS || delay->op == MipsOp::Ctc1 || delay->op == MipsOp::Syscall;
    case MipsOp::Bc2f:
    case MipsOp::Bc2fl:
    case MipsOp::Bc2t:
    case MipsOp::Bc2tl:
      return (delay->op >= MipsOp::Lqc2 && delay->op <= MipsOp::Vrxor) || delay->op == MipsOp::Syscall;
    case MipsOp::VfpuOp:
      return delay->op == MipsOp::VfpuOp || delay->op == MipsOp::Syscall;
    default:
      return true;
  }
}

inline ExprId read_fpr(LowLevelILFunction& il, uint32_t f) { return il.Register(4, fpr_reg(f)); }
inline void write_fpr(LowLevelILFunction& il, uint32_t f, ExprId val) {
  il.AddInstruction(il.SetRegister(4, fpr_reg(f), val));
}

ExprId branch_cond_expr(MipsProfile profile, const MipsInsn& insn, LowLevelILFunction& il) {
  const size_t w = gpr_width(profile);
  switch (insn.op) {
    case MipsOp::Beq:
    case MipsOp::Beql:
      if (insn.rs == insn.rt) return il.Const(0, 1);
      return il.CompareEqual(w, read_gpr(il, w, insn.rs), read_gpr(il, w, insn.rt));
    case MipsOp::Bne:
    case MipsOp::Bnel:
      return il.CompareNotEqual(w, read_gpr(il, w, insn.rs), read_gpr(il, w, insn.rt));
    case MipsOp::Blez:
    case MipsOp::Blezl:
      if (insn.rs == REG_ZERO) return il.Const(0, 1);
      return il.CompareSignedLessEqual(w, read_gpr(il, w, insn.rs), il.Const(w, 0));
    case MipsOp::Bgtz:
    case MipsOp::Bgtzl:
      return il.CompareSignedGreaterThan(w, read_gpr(il, w, insn.rs), il.Const(w, 0));
    case MipsOp::Bltz:
    case MipsOp::Bltzl:
    case MipsOp::Bltzal:
    case MipsOp::Bltzall:
      return il.CompareSignedLessThan(w, read_gpr(il, w, insn.rs), il.Const(w, 0));
    case MipsOp::Bgez:
    case MipsOp::Bgezl:
    case MipsOp::Bgezal:
    case MipsOp::Bgezall:
      if (insn.rs == REG_ZERO) return il.Const(0, 1);
      return il.CompareSignedGreaterEqual(w, read_gpr(il, w, insn.rs), il.Const(w, 0));
    case MipsOp::Bc0f:
    case MipsOp::Bc0fl:
      return il.Not(0, il.Flag(FLAG_CP0_COND));
    case MipsOp::Bc0t:
    case MipsOp::Bc0tl:
      return il.Flag(FLAG_CP0_COND);
    case MipsOp::Bc1f:
    case MipsOp::Bc1fl:
      return il.Not(0, il.Flag(FLAG_FCC0));
    case MipsOp::Bc1t:
    case MipsOp::Bc1tl:
      return il.Flag(FLAG_FCC0);
    case MipsOp::Bc2f:
    case MipsOp::Bc2fl:
      return il.Not(0, il.Flag(FLAG_CP2_COND));
    case MipsOp::Bc2t:
    case MipsOp::Bc2tl:
      return il.Flag(FLAG_CP2_COND);
    case MipsOp::VfpuOp: {
      // PSP Allegrex bvf/bvt/bvfl/bvtl: insn.cond = CC bit 0..5 (6/7 always 0), insn.sel = 0(false)/1(true).
      ExprId bit = (insn.cond < 6) ? il.Flag(FLAG_VFPU_CC0 + insn.cond) : il.Const(0, 0);
      return (insn.sel & 1u) ? bit : il.Not(0, bit);
    }
    default:
      return il.Const(0, 1);
  }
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
  BNLowLevelILLabel* lbl = safe_label_for_addr(il, target);
  if (lbl) {
    il.AddInstruction(il.Goto(*lbl));
  } else {
    il.AddInstruction(il.Jump(il.ConstPointer(4, target)));
  }
}

void emit_fpu_cmp(uint8_t cond, uint8_t fs, uint8_t ft, LowLevelILFunction& il) {
  auto a = [&]() { return read_fpr(il, fs); };
  auto b = [&]() { return read_fpr(il, ft); };
  ExprId res = 0;
  // Standard MIPS IEEE predicate bits: bit 0=unordered, bit 1=equal, bit 2=less
  const bool u = (cond & 1u) != 0;
  const bool e = (cond & 2u) != 0;
  const bool l = (cond & 4u) != 0;
  if (!u && !e && !l) {
    res = il.Const(0, 0);
  } else if (!u && e && !l) {
    res = il.FloatCompareEqual(4, a(), b());
  } else if (!u && !e && l) {
    res = il.FloatCompareLessThan(4, a(), b());
  } else if (!u && e && l) {
    res = il.FloatCompareLessEqual(4, a(), b());
  } else if (u && !e && !l) {
    res = il.FloatCompareUnordered(4, a(), b());
  } else if (u && e && !l) {
    res = il.Or(0, il.FloatCompareEqual(4, a(), b()), il.FloatCompareUnordered(4, a(), b()));
  } else if (u && !e && l) {
    res = il.Or(0, il.FloatCompareLessThan(4, a(), b()), il.FloatCompareUnordered(4, a(), b()));
  } else {
    res = il.Or(0, il.FloatCompareLessEqual(4, a(), b()), il.FloatCompareUnordered(4, a(), b()));
  }
  il.AddInstruction(il.SetFlag(FLAG_FCC0, res));
}

void emit_trap_cond(LowLevelILFunction& il, ExprId cond, uint32_t code = 0) {
  LowLevelILLabel trap_lbl, ok_lbl;
  il.AddInstruction(il.If(cond, trap_lbl, ok_lbl));
  il.MarkLabel(trap_lbl);
  il.AddInstruction(il.Trap(static_cast<int64_t>(code)));
  il.MarkLabel(ok_lbl);
}

void lift_fused_mem(size_t w, const FusedMemPair& pair, LowLevelILFunction& il) {
  ExprId addr = mem_addr(il, w, pair.base_reg, pair.base_offset);
  switch (pair.kind) {
    case FusedMemKind::Load32:
      write_gpr32_sext(il, w, pair.data_reg, il.Load(4, addr));
      break;
    case FusedMemKind::Store32:
      il.AddInstruction(il.Store(4, addr, read_gpr32(il, w, pair.data_reg)));
      break;
    case FusedMemKind::Load64:
      write_gpr(il, w, pair.data_reg, il.Load(8, addr));
      break;
    case FusedMemKind::Store64:
      il.AddInstruction(il.Store(8, addr, read_gpr(il, w, pair.data_reg)));
      break;
    case FusedMemKind::Load128Q:
    case FusedMemKind::Store128Q:
      // Handled in Phase 3 VFPU lifter
      il.AddInstruction(il.Nop());
      break;
  }
}

void lift_unaligned_partial(size_t w, const MipsInsn& insn, LowLevelILFunction& il) {
  // Clean standalone fallback when LWL/LWR/SWL/SWR/LDL/LDR/SDL/SDR is not part of a fused pair.
  const bool is_load = (insn.op == MipsOp::Lwl || insn.op == MipsOp::Lwr ||
                        insn.op == MipsOp::Ldl || insn.op == MipsOp::Ldr);
  if (is_load && insn.rt == REG_ZERO) {
    il.AddInstruction(il.Nop());
    return;
  }
  const bool is_64 = (insn.op == MipsOp::Ldl || insn.op == MipsOp::Ldr ||
                      insn.op == MipsOp::Sdl || insn.op == MipsOp::Sdr);
  const size_t sz = is_64 ? 8 : 4;
  const uint64_t align_mask = is_64 ? ~7ULL : ~3ULL;
  const uint64_t byte_mask = is_64 ? 7ULL : 3ULL;
  const uint64_t all_ones = (sz == 4) ? 0xFFFFFFFFULL : ~0ULL;
  const uint32_t ea = LLIL_TEMP(2);
  const uint32_t aligned = LLIL_TEMP(3);
  const uint32_t sh = LLIL_TEMP(4);
  const uint32_t mem_tmp = LLIL_TEMP(5);
  il.AddInstruction(il.SetRegister(w, ea, mem_addr(il, w, insn.rs, insn.simm)));
  il.AddInstruction(il.SetRegister(w, aligned, il.And(w, il.Register(w, ea), il.Const(w, align_mask))));

  if (insn.op == MipsOp::Lwl || insn.op == MipsOp::Ldl) {
    // LE LWL/LDL: merges bytes from aligned word into high bytes of rt.
    il.AddInstruction(il.SetRegister(
        4, sh, il.ShiftLeft(4, il.Sub(4, il.Const(4, byte_mask), il.And(4, il.LowPart(4, il.Register(w, ea)), il.Const(4, byte_mask))), il.Const(4, 3))));
    ExprId memv = il.Load(sz, il.Register(w, aligned));
    ExprId keep_mask = il.Sub(sz, il.ShiftLeft(sz, il.Const(sz, 1), il.Register(4, sh)), il.Const(sz, 1));
    ExprId cur = (sz == 4) ? read_gpr32(il, w, insn.rt) : read_gpr(il, w, insn.rt);
    ExprId merged = il.Or(sz, il.And(sz, cur, keep_mask), il.ShiftLeft(sz, memv, il.Register(4, sh)));
    if (sz == 4) write_gpr32_sext(il, w, insn.rt, merged);
    else write_gpr(il, w, insn.rt, merged);
  } else if (insn.op == MipsOp::Lwr || insn.op == MipsOp::Ldr) {
    // LE LWR/LDR: merges bytes from aligned word into low bytes of rt.
    il.AddInstruction(il.SetRegister(
        4, sh, il.ShiftLeft(4, il.And(4, il.LowPart(4, il.Register(w, ea)), il.Const(4, byte_mask)), il.Const(4, 3))));
    il.AddInstruction(il.SetRegister(
        sz, mem_tmp, il.LogicalShiftRight(sz, il.Load(sz, il.Register(w, aligned)), il.Register(4, sh))));
    LowLevelILLabel full_lbl, partial_lbl, done_lbl;
    il.AddInstruction(il.If(il.CompareEqual(4, il.Register(4, sh), il.Const(4, 0)), full_lbl, partial_lbl));
    il.MarkLabel(full_lbl);
    if (sz == 4) write_gpr32_sext(il, w, insn.rt, il.Register(4, mem_tmp));
    else write_gpr(il, w, insn.rt, il.Register(8, mem_tmp));
    il.AddInstruction(il.Goto(done_lbl));
    il.MarkLabel(partial_lbl);
    ExprId high_shift = il.Sub(4, il.Const(4, sz * 8), il.Register(4, sh));
    ExprId cur = (sz == 4) ? read_gpr32(il, w, insn.rt) : read_gpr(il, w, insn.rt);
    ExprId keep_mask = il.ShiftLeft(sz, il.Const(sz, all_ones), high_shift);
    ExprId merged = il.Or(sz, il.And(sz, cur, keep_mask), il.Register(sz, mem_tmp));
    if (sz == 4 && w == 8) {
      // R5900 LWR preserves upper 32 bits when (ea & 3) != 0!
      il.AddInstruction(il.SetRegister(
          8, insn.rt,
          il.Or(8, il.And(8, read_gpr(il, 8, insn.rt), il.Const(8, 0xFFFFFFFF00000000ULL)),
                il.ZeroExtend(8, merged))));
    } else if (sz == 4) {
      write_gpr(il, 4, insn.rt, merged);
    } else {
      write_gpr(il, w, insn.rt, merged);
    }
    il.MarkLabel(done_lbl);
  } else if (insn.op == MipsOp::Swl || insn.op == MipsOp::Sdl) {
    il.AddInstruction(il.SetRegister(
        4, sh, il.ShiftLeft(4, il.Sub(4, il.Const(4, byte_mask), il.And(4, il.LowPart(4, il.Register(w, ea)), il.Const(4, byte_mask))), il.Const(4, 3))));
    ExprId val = (sz == 4) ? read_gpr32(il, w, insn.rt) : read_gpr(il, w, insn.rt);
    ExprId cur = il.Load(sz, il.Register(w, aligned));
    ExprId low_part = il.LogicalShiftRight(sz, val, il.Register(4, sh));
    ExprId clear_mask = il.Not(sz, il.LogicalShiftRight(sz, il.Const(sz, all_ones), il.Register(4, sh)));
    il.AddInstruction(il.Store(sz, il.Register(w, aligned), il.Or(sz, il.And(sz, cur, clear_mask), low_part)));
  } else {
    // Swr / Sdr
    il.AddInstruction(il.SetRegister(
        4, sh, il.ShiftLeft(4, il.And(4, il.LowPart(4, il.Register(w, ea)), il.Const(4, byte_mask)), il.Const(4, 3))));
    ExprId val = (sz == 4) ? read_gpr32(il, w, insn.rt) : read_gpr(il, w, insn.rt);
    ExprId cur = il.Load(sz, il.Register(w, aligned));
    ExprId high_part = il.ShiftLeft(sz, val, il.Register(4, sh));
    ExprId keep_mask = il.Sub(sz, il.ShiftLeft(sz, il.Const(sz, 1), il.Register(4, sh)), il.Const(sz, 1));
    il.AddInstruction(il.Store(sz, il.Register(w, aligned), il.Or(sz, il.And(sz, cur, keep_mask), high_part)));
  }
}

}  // namespace

bool lift_mips_insn(const LiftContext& ctx, const MipsInsn& insn, uint64_t addr, LowLevelILFunction& il) {
  const MipsProfile profile = ctx.profile;
  const size_t w = gpr_width(profile);

  // Check fused unaligned load/store pairs from MipsFnCtx first.
  if (ctx.fn_ctx) {
    if (ctx.fn_ctx->fused_skip.count(addr)) {
      il.AddInstruction(il.Nop());
      return true;
    }
    if (auto it = ctx.fn_ctx->fused_pairs.find(addr); it != ctx.fn_ctx->fused_pairs.end()) {
      if (it->second.kind != FusedMemKind::Load128Q && it->second.kind != FusedMemKind::Store128Q) {
        lift_fused_mem(w, it->second, il);
        return true;
      }
    }
  }

  // Dispatch Phase 2/3 coprocessors.
  if (insn.op >= MipsOp::MmiMadd && insn.op <= MipsOp::Pexcw) {
    return lift_r5900_mmi(insn, il);
  }
  if (insn.op >= MipsOp::Lqc2 && insn.op <= MipsOp::Vrxor && insn.branch_kind == BranchKind::None) {
    return lift_r5900_cop2(insn, addr, il);
  }
  if (insn.op == MipsOp::VfpuOp && insn.branch_kind == BranchKind::None) {
    return lift_allegrex_vfpu(ctx, insn, addr, il);
  }

  switch (insn.op) {
    case MipsOp::Nop:
      il.AddInstruction(il.Nop());
      return true;

    // 32-bit shifts (sign-extended on R5900)
    case MipsOp::Sll:
      write_gpr32_sext(il, w, insn.rd, il.ShiftLeft(4, read_gpr32(il, w, insn.rt), il.Const(4, insn.sa)));
      return true;
    case MipsOp::Srl:
      write_gpr32_sext(il, w, insn.rd, il.LogicalShiftRight(4, read_gpr32(il, w, insn.rt), il.Const(4, insn.sa)));
      return true;
    case MipsOp::Sra:
      write_gpr32_sext(il, w, insn.rd, il.ArithShiftRight(4, read_gpr32(il, w, insn.rt), il.Const(4, insn.sa)));
      return true;
    case MipsOp::Rotr:
      write_gpr(il, 4, insn.rd, il.RotateRight(4, read_gpr32(il, w, insn.rt), il.Const(4, insn.sa)));
      return true;
    case MipsOp::Sllv:
      write_gpr32_sext(
          il, w, insn.rd,
          il.ShiftLeft(4, read_gpr32(il, w, insn.rt), il.And(4, read_gpr32(il, w, insn.rs), il.Const(4, 0x1F))));
      return true;
    case MipsOp::Srlv:
      write_gpr32_sext(il, w, insn.rd,
                       il.LogicalShiftRight(4, read_gpr32(il, w, insn.rt),
                                            il.And(4, read_gpr32(il, w, insn.rs), il.Const(4, 0x1F))));
      return true;
    case MipsOp::Srav:
      write_gpr32_sext(
          il, w, insn.rd,
          il.ArithShiftRight(4, read_gpr32(il, w, insn.rt), il.And(4, read_gpr32(il, w, insn.rs), il.Const(4, 0x1F))));
      return true;
    case MipsOp::Rotrv:
      write_gpr(il, 4, insn.rd,
                il.RotateRight(4, read_gpr32(il, w, insn.rt), il.And(4, read_gpr32(il, w, insn.rs), il.Const(4, 0x1F))));
      return true;

    // 64-bit shifts (R5900)
    case MipsOp::Dsll:
      write_gpr(il, 8, insn.rd, il.ShiftLeft(8, read_gpr(il, 8, insn.rt), il.Const(4, insn.sa)));
      return true;
    case MipsOp::Dsrl:
      write_gpr(il, 8, insn.rd, il.LogicalShiftRight(8, read_gpr(il, 8, insn.rt), il.Const(4, insn.sa)));
      return true;
    case MipsOp::Dsra:
      write_gpr(il, 8, insn.rd, il.ArithShiftRight(8, read_gpr(il, 8, insn.rt), il.Const(4, insn.sa)));
      return true;
    case MipsOp::Dsll32:
      write_gpr(il, 8, insn.rd, il.ShiftLeft(8, read_gpr(il, 8, insn.rt), il.Const(4, insn.sa + 32u)));
      return true;
    case MipsOp::Dsrl32:
      write_gpr(il, 8, insn.rd, il.LogicalShiftRight(8, read_gpr(il, 8, insn.rt), il.Const(4, insn.sa + 32u)));
      return true;
    case MipsOp::Dsra32:
      write_gpr(il, 8, insn.rd, il.ArithShiftRight(8, read_gpr(il, 8, insn.rt), il.Const(4, insn.sa + 32u)));
      return true;
    case MipsOp::Dsllv:
      write_gpr(il, 8, insn.rd,
                il.ShiftLeft(8, read_gpr(il, 8, insn.rt), il.And(4, read_gpr32(il, 8, insn.rs), il.Const(4, 0x3F))));
      return true;
    case MipsOp::Dsrlv:
      write_gpr(
          il, 8, insn.rd,
          il.LogicalShiftRight(8, read_gpr(il, 8, insn.rt), il.And(4, read_gpr32(il, 8, insn.rs), il.Const(4, 0x3F))));
      return true;
    case MipsOp::Dsrav:
      write_gpr(
          il, 8, insn.rd,
          il.ArithShiftRight(8, read_gpr(il, 8, insn.rt), il.And(4, read_gpr32(il, 8, insn.rs), il.Const(4, 0x3F))));
      return true;

    // 32-bit ALU
    case MipsOp::Add:
    case MipsOp::Addu:
      if (w == 8 && (insn.rs == REG_SP || insn.rs == REG_GP) && insn.rt == REG_ZERO) {
        write_gpr(il, 8, insn.rd, read_gpr(il, 8, insn.rs));
      } else if (w == 8 && (insn.rt == REG_SP || insn.rt == REG_GP) && insn.rs == REG_ZERO) {
        write_gpr(il, 8, insn.rd, read_gpr(il, 8, insn.rt));
      } else {
        write_gpr32_sext(il, w, insn.rd, il.Add(4, read_gpr32(il, w, insn.rs), read_gpr32(il, w, insn.rt)));
      }
      return true;
    case MipsOp::Sub:
    case MipsOp::Subu:
      write_gpr32_sext(il, w, insn.rd, il.Sub(4, read_gpr32(il, w, insn.rs), read_gpr32(il, w, insn.rt)));
      return true;
    case MipsOp::Addi:
    case MipsOp::Addiu:
      if (insn.rs == REG_ZERO) {
        write_gpr(il, w, insn.rt, il.Const(w, sext64(insn.simm)));
      } else if (w == 8 && (insn.rs == REG_SP || insn.rs == REG_GP)) {
        // Keep stack/gp pointer adjustments native 8-byte so BN StackFrameOffset tracks cleanly.
        write_gpr(il, 8, insn.rt, il.Add(8, read_gpr(il, 8, insn.rs), il.Const(8, sext64(insn.simm))));
      } else {
        write_gpr32_sext(il, w, insn.rt, il.Add(4, read_gpr32(il, w, insn.rs), il.Const(4, static_cast<uint32_t>(insn.simm))));
      }
      return true;

    // 64-bit ALU (R5900)
    case MipsOp::Dadd:
    case MipsOp::Daddu:
      write_gpr(il, 8, insn.rd, il.Add(8, read_gpr(il, 8, insn.rs), read_gpr(il, 8, insn.rt)));
      return true;
    case MipsOp::Dsub:
    case MipsOp::Dsubu:
      write_gpr(il, 8, insn.rd, il.Sub(8, read_gpr(il, 8, insn.rs), read_gpr(il, 8, insn.rt)));
      return true;
    case MipsOp::Daddi:
    case MipsOp::Daddiu:
      write_gpr(il, 8, insn.rt, il.Add(8, read_gpr(il, 8, insn.rs), il.Const(8, sext64(insn.simm))));
      return true;

    // Bitwise & logical
    case MipsOp::And:
      write_gpr(il, w, insn.rd, il.And(w, read_gpr(il, w, insn.rs), read_gpr(il, w, insn.rt)));
      return true;
    case MipsOp::Or:
      if (insn.rt == REG_ZERO) {
        write_gpr(il, w, insn.rd, read_gpr(il, w, insn.rs));
      } else if (insn.rs == REG_ZERO) {
        write_gpr(il, w, insn.rd, read_gpr(il, w, insn.rt));
      } else {
        write_gpr(il, w, insn.rd, il.Or(w, read_gpr(il, w, insn.rs), read_gpr(il, w, insn.rt)));
      }
      return true;
    case MipsOp::Xor:
      write_gpr(il, w, insn.rd, il.Xor(w, read_gpr(il, w, insn.rs), read_gpr(il, w, insn.rt)));
      return true;
    case MipsOp::Nor:
      write_gpr(il, w, insn.rd, il.Not(w, il.Or(w, read_gpr(il, w, insn.rs), read_gpr(il, w, insn.rt))));
      return true;
    case MipsOp::Andi:
      write_gpr(il, w, insn.rt, il.And(w, read_gpr(il, w, insn.rs), il.Const(w, insn.uimm)));
      return true;
    case MipsOp::Ori:
      if (insn.rs == REG_ZERO) {
        write_gpr(il, w, insn.rt, il.Const(w, insn.uimm));
      } else {
        write_gpr(il, w, insn.rt, il.Or(w, read_gpr(il, w, insn.rs), il.Const(w, insn.uimm)));
      }
      return true;
    case MipsOp::Xori:
      write_gpr(il, w, insn.rt, il.Xor(w, read_gpr(il, w, insn.rs), il.Const(w, insn.uimm)));
      return true;
    case MipsOp::Lui: {
      int32_t hi = static_cast<int32_t>(insn.uimm << 16);
      write_gpr(il, w, insn.rt, il.Const(w, sext64(hi)));
      return true;
    }

    // Set-less-than
    case MipsOp::Slt:
      write_gpr(il, w, insn.rd, il.BoolToInt(w, il.CompareSignedLessThan(w, read_gpr(il, w, insn.rs), read_gpr(il, w, insn.rt))));
      return true;
    case MipsOp::Sltu:
      write_gpr(il, w, insn.rd, il.BoolToInt(w, il.CompareUnsignedLessThan(w, read_gpr(il, w, insn.rs), read_gpr(il, w, insn.rt))));
      return true;
    case MipsOp::Slti:
      write_gpr(il, w, insn.rt, il.BoolToInt(w, il.CompareSignedLessThan(w, read_gpr(il, w, insn.rs), il.Const(w, sext64(insn.simm)))));
      return true;
    case MipsOp::Sltiu:
      write_gpr(il, w, insn.rt, il.BoolToInt(w, il.CompareUnsignedLessThan(w, read_gpr(il, w, insn.rs), il.Const(w, sext64(insn.simm)))));
      return true;

    // Conditional moves
    case MipsOp::Movz:
    case MipsOp::Movn: {
      if (insn.rd == REG_ZERO) {
        il.AddInstruction(il.Nop());
        return true;
      }
      LowLevelILLabel t_lbl, f_lbl;
      ExprId cond = (insn.op == MipsOp::Movz)
                        ? il.CompareEqual(w, read_gpr(il, w, insn.rt), il.Const(w, 0))
                        : il.CompareNotEqual(w, read_gpr(il, w, insn.rt), il.Const(w, 0));
      il.AddInstruction(il.If(cond, t_lbl, f_lbl));
      il.MarkLabel(t_lbl);
      write_gpr(il, w, insn.rd, read_gpr(il, w, insn.rs));
      il.MarkLabel(f_lbl);
      return true;
    }

    // Multiply / Divide / HI / LO / SA
    case MipsOp::Mfhi:
      write_gpr(il, w, insn.rd, il.Register(w, REG_HI));
      return true;
    case MipsOp::Mflo:
      write_gpr(il, w, insn.rd, il.Register(w, REG_LO));
      return true;
    case MipsOp::Mthi:
      il.AddInstruction(il.SetRegister(w, REG_HI, read_gpr(il, w, insn.rs)));
      return true;
    case MipsOp::Mtlo:
      il.AddInstruction(il.SetRegister(w, REG_LO, read_gpr(il, w, insn.rs)));
      return true;
    case MipsOp::Mfsa:
      write_gpr(il, 8, insn.rd, il.ZeroExtend(8, il.Register(4, REG_SA)));
      return true;
    case MipsOp::Mtsa:
      il.AddInstruction(il.SetRegister(4, REG_SA, il.And(4, read_gpr32(il, 8, insn.rs), il.Const(4, 0xF))));
      return true;
    case MipsOp::Mtsab:
      il.AddInstruction(il.SetRegister(
          4, REG_SA,
          il.Xor(4, il.And(4, read_gpr32(il, 8, insn.rs), il.Const(4, 0xF)), il.Const(4, insn.uimm & 0xFu))));
      return true;
    case MipsOp::Mtsah:
      il.AddInstruction(il.SetRegister(
          4, REG_SA,
          il.ShiftLeft(4, il.Xor(4, il.And(4, read_gpr32(il, 8, insn.rs), il.Const(4, 0x7)), il.Const(4, insn.uimm & 0x7u)),
                       il.Const(4, 1))));
      return true;

    case MipsOp::Mult:
    case MipsOp::Multu: {
      const bool is_signed = (insn.op == MipsOp::Mult);
      ExprId prod = is_signed ? il.MultDoublePrecSigned(4, read_gpr32(il, w, insn.rs), read_gpr32(il, w, insn.rt))
                              : il.MultDoublePrecUnsigned(4, read_gpr32(il, w, insn.rs), read_gpr32(il, w, insn.rt));
      if (w == 4) {
        il.AddInstruction(il.SetRegisterSplit(4, REG_HI, REG_LO, prod));
      } else {
        // R5900: sign-extends both 32-bit halves into 64-bit LO/HI (even for MULTU!),
        // and if rd != 0, writes sign-extended 32-bit LO into rd!
        il.AddInstruction(il.SetRegister(8, LLIL_TEMP(0), prod));
        il.AddInstruction(il.SetRegister(8, REG_LO, il.SignExtend(8, il.LowPart(4, il.Register(8, LLIL_TEMP(0))))));
        il.AddInstruction(il.SetRegister(
            8, REG_HI,
            il.SignExtend(8, il.LowPart(4, il.LogicalShiftRight(8, il.Register(8, LLIL_TEMP(0)), il.Const(4, 32))))));
        if (insn.rd != REG_ZERO) {
          il.AddInstruction(il.SetRegister(8, insn.rd, il.Register(8, REG_LO)));
        }
      }
      return true;
    }
    case MipsOp::Div:
    case MipsOp::Divu: {
      const bool is_signed = (insn.op == MipsOp::Div);
      auto a = [&]() { return read_gpr32(il, w, insn.rs); };
      auto b = [&]() { return read_gpr32(il, w, insn.rt); };
      ExprId q = is_signed ? il.DivSigned(4, a(), b()) : il.DivUnsigned(4, a(), b());
      ExprId r = is_signed ? il.ModSigned(4, a(), b()) : il.ModUnsigned(4, a(), b());
      if (w == 4) {
        il.AddInstruction(il.SetRegister(4, REG_LO, q));
        il.AddInstruction(il.SetRegister(4, REG_HI, r));
      } else {
        il.AddInstruction(il.SetRegister(8, REG_LO, il.SignExtend(8, q)));
        il.AddInstruction(il.SetRegister(8, REG_HI, il.SignExtend(8, r)));
      }
      return true;
    }

    // Allegrex scalar extensions
    case MipsOp::Madd:
    case MipsOp::Maddu:
    case MipsOp::Msub:
    case MipsOp::Msubu: {
      const bool is_signed = (insn.op == MipsOp::Madd || insn.op == MipsOp::Msub);
      const bool is_add = (insn.op == MipsOp::Madd || insn.op == MipsOp::Maddu);
      ExprId acc = il.RegisterSplit(4, REG_HI, REG_LO);
      ExprId prod = is_signed ? il.MultDoublePrecSigned(4, read_gpr(il, 4, insn.rs), read_gpr(il, 4, insn.rt))
                              : il.MultDoublePrecUnsigned(4, read_gpr(il, 4, insn.rs), read_gpr(il, 4, insn.rt));
      ExprId res = is_add ? il.Add(8, acc, prod) : il.Sub(8, acc, prod);
      il.AddInstruction(il.SetRegisterSplit(4, REG_HI, REG_LO, res));
      return true;
    }
    case MipsOp::Max:
    case MipsOp::Min: {
      if (insn.rd == REG_ZERO) {
        il.AddInstruction(il.Nop());
        return true;
      }
      auto a = [&]() { return read_gpr(il, 4, insn.rs); };
      auto b = [&]() { return read_gpr(il, 4, insn.rt); };
      LowLevelILLabel t_lbl, f_lbl, d_lbl;
      ExprId cmp = (insn.op == MipsOp::Max) ? il.CompareSignedGreaterThan(4, a(), b())
                                            : il.CompareSignedLessThan(4, a(), b());
      il.AddInstruction(il.If(cmp, t_lbl, f_lbl));
      il.MarkLabel(t_lbl);
      write_gpr(il, 4, insn.rd, a());
      il.AddInstruction(il.Goto(d_lbl));
      il.MarkLabel(f_lbl);
      write_gpr(il, 4, insn.rd, b());
      il.MarkLabel(d_lbl);
      return true;
    }
    case MipsOp::Clz:
    case MipsOp::Clo: {
      if (insn.rd == REG_ZERO) {
        il.AddInstruction(il.Nop());
        return true;
      }
      uint32_t id = (insn.op == MipsOp::Clz) ? INTRIN_CLZ : INTRIN_CLO;
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(insn.rd)}, id, {read_gpr(il, 4, insn.rs)}));
      return true;
    }
    case MipsOp::Ext: {
      if (insn.rt == REG_ZERO) {
        il.AddInstruction(il.Nop());
        return true;
      }
      const uint32_t pos = insn.sa;
      const uint32_t size = static_cast<uint32_t>(insn.rd) + 1u;
      const uint32_t mask = (size >= 32u) ? 0xFFFFFFFFu : ((1u << size) - 1u);
      ExprId shifted = (pos == 0) ? read_gpr(il, 4, insn.rs)
                                  : il.LogicalShiftRight(4, read_gpr(il, 4, insn.rs), il.Const(4, pos));
      write_gpr(il, 4, insn.rt, (mask == 0xFFFFFFFFu) ? shifted : il.And(4, shifted, il.Const(4, mask)));
      return true;
    }
    case MipsOp::Ins: {
      if (insn.rt == REG_ZERO) {
        il.AddInstruction(il.Nop());
        return true;
      }
      const uint32_t pos = insn.sa;
      const uint32_t size = static_cast<uint32_t>(insn.rd - insn.sa) + 1u;
      const uint32_t field_mask = (size >= 32u) ? 0xFFFFFFFFu : ((1u << size) - 1u);
      const uint32_t clear_mask = ~(field_mask << pos);
      ExprId src = il.And(4, read_gpr(il, 4, insn.rs), il.Const(4, field_mask));
      if (pos != 0) src = il.ShiftLeft(4, src, il.Const(4, pos));
      ExprId dst = (clear_mask == 0) ? src : il.Or(4, il.And(4, read_gpr(il, 4, insn.rt), il.Const(4, clear_mask)), src);
      write_gpr(il, 4, insn.rt, dst);
      return true;
    }
    case MipsOp::Seb:
      write_gpr(il, 4, insn.rd, il.SignExtend(4, il.LowPart(1, read_gpr(il, 4, insn.rt))));
      return true;
    case MipsOp::Seh:
      write_gpr(il, 4, insn.rd, il.SignExtend(4, il.LowPart(2, read_gpr(il, 4, insn.rt))));
      return true;
    case MipsOp::Wsbh:
      if (insn.rd != REG_ZERO) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(insn.rd)}, INTRIN_WSBH, {read_gpr(il, 4, insn.rt)}));
      } else {
        il.AddInstruction(il.Nop());
      }
      return true;
    case MipsOp::Wsbw:
      if (insn.rd != REG_ZERO) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(insn.rd)}, INTRIN_WSBW, {read_gpr(il, 4, insn.rt)}));
      } else {
        il.AddInstruction(il.Nop());
      }
      return true;
    case MipsOp::Bitrev:
      if (insn.rd != REG_ZERO) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(insn.rd)}, INTRIN_BITREV, {read_gpr(il, 4, insn.rt)}));
      } else {
        il.AddInstruction(il.Nop());
      }
      return true;
    case MipsOp::Halt:
      il.AddInstruction(il.Intrinsic({}, INTRIN_HALT, {}));
      return true;
    case MipsOp::Mfic:
      if (insn.rt != REG_ZERO) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(insn.rt)}, INTRIN_MFIC, {}));
      } else {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kDiscardTemp)}, INTRIN_MFIC, {}));
      }
      return true;
    case MipsOp::Mtic:
      il.AddInstruction(il.Intrinsic({}, INTRIN_MTIC, {read_gpr(il, 4, insn.rt)}));
      return true;
    case MipsOp::Rdhwr:
      if (insn.rt != REG_ZERO) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(insn.rt)}, INTRIN_RDHWR, {il.Const(4, insn.rd)}));
      } else {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kDiscardTemp)}, INTRIN_RDHWR, {il.Const(4, insn.rd)}));
      }
      return true;

    // Loads & Stores
    case MipsOp::Lb:
      write_load_gpr(il, w, insn.rt, il.SignExtend(w, il.Load(1, mem_addr(il, w, insn.rs, insn.simm))));
      return true;
    case MipsOp::Lbu:
      write_load_gpr(il, w, insn.rt, il.ZeroExtend(w, il.Load(1, mem_addr(il, w, insn.rs, insn.simm))));
      return true;
    case MipsOp::Lh:
      write_load_gpr(il, w, insn.rt, il.SignExtend(w, il.Load(2, mem_addr(il, w, insn.rs, insn.simm))));
      return true;
    case MipsOp::Lhu:
      write_load_gpr(il, w, insn.rt, il.ZeroExtend(w, il.Load(2, mem_addr(il, w, insn.rs, insn.simm))));
      return true;
    case MipsOp::Lw:
      write_load_gpr32_sext(il, w, insn.rt, il.Load(4, mem_addr(il, w, insn.rs, insn.simm)));
      return true;
    case MipsOp::Lwu:
      write_load_gpr(il, 8, insn.rt, il.ZeroExtend(8, il.Load(4, mem_addr(il, 8, insn.rs, insn.simm))));
      return true;
    case MipsOp::Ld:
      write_load_gpr(il, 8, insn.rt, il.Load(8, mem_addr(il, 8, insn.rs, insn.simm)));
      return true;
    case MipsOp::Lq: {
      // R5900 LQ: silently masks address & ~0xF, loads 128b into (rt, rt_hi).
      // Keep $sp stack accesses mask-free so BN tracks StackFrameOffset cleanly.
      if (insn.rs == REG_SP) {
        const int32_t aligned_off = insn.simm & ~0xF;
        if (insn.rt == REG_ZERO) {
          il.AddInstruction(il.SetRegister(8, kDiscardTemp, il.Load(8, mem_addr(il, 8, REG_SP, aligned_off))));
        } else {
          il.AddInstruction(il.SetRegister(8, insn.rt, il.Load(8, mem_addr(il, 8, REG_SP, aligned_off))));
          il.AddInstruction(il.SetRegister(8, gpr_hi(insn.rt), il.Load(8, mem_addr(il, 8, REG_SP, aligned_off + 8))));
        }
        return true;
      }
      il.AddInstruction(il.SetRegister(4, LLIL_TEMP(0), il.And(4, mem_addr32(il, 8, insn.rs, insn.simm), il.Const(4, ~0xFu))));
      if (insn.rt == REG_ZERO) {
        il.AddInstruction(il.SetRegister(8, kDiscardTemp, il.Load(8, il.Register(4, LLIL_TEMP(0)))));
      } else {
        il.AddInstruction(il.SetRegister(8, insn.rt, il.Load(8, il.Register(4, LLIL_TEMP(0)))));
        il.AddInstruction(il.SetRegister(8, gpr_hi(insn.rt), il.Load(8, il.Add(4, il.Register(4, LLIL_TEMP(0)), il.Const(4, 8)))));
      }
      return true;
    }
    case MipsOp::Sb:
      il.AddInstruction(il.Store(1, mem_addr(il, w, insn.rs, insn.simm), il.LowPart(1, read_gpr(il, w, insn.rt))));
      return true;
    case MipsOp::Sh:
      il.AddInstruction(il.Store(2, mem_addr(il, w, insn.rs, insn.simm), il.LowPart(2, read_gpr(il, w, insn.rt))));
      return true;
    case MipsOp::Sw:
      il.AddInstruction(il.Store(4, mem_addr(il, w, insn.rs, insn.simm), read_gpr32(il, w, insn.rt)));
      return true;
    case MipsOp::Sd:
      il.AddInstruction(il.Store(8, mem_addr(il, 8, insn.rs, insn.simm), read_gpr(il, 8, insn.rt)));
      return true;
    case MipsOp::Sq: {
      // R5900 SQ: silently masks address & ~0xF, stores (rt, rt_hi).
      // Keep $sp stack accesses mask-free so BN tracks StackFrameOffset cleanly.
      ExprId hi_val = (insn.rt == REG_ZERO) ? il.Const(8, 0) : il.Register(8, gpr_hi(insn.rt));
      if (insn.rs == REG_SP) {
        const int32_t aligned_off = insn.simm & ~0xF;
        il.AddInstruction(il.Store(8, mem_addr(il, 8, REG_SP, aligned_off), read_gpr(il, 8, insn.rt)));
        il.AddInstruction(il.Store(8, mem_addr(il, 8, REG_SP, aligned_off + 8), hi_val));
        return true;
      }
      il.AddInstruction(il.SetRegister(4, LLIL_TEMP(0), il.And(4, mem_addr32(il, 8, insn.rs, insn.simm), il.Const(4, ~0xFu))));
      il.AddInstruction(il.Store(8, il.Register(4, LLIL_TEMP(0)), read_gpr(il, 8, insn.rt)));
      il.AddInstruction(il.Store(8, il.Add(4, il.Register(4, LLIL_TEMP(0)), il.Const(4, 8)), hi_val));
      return true;
    }
    case MipsOp::Lwl:
    case MipsOp::Lwr:
    case MipsOp::Swl:
    case MipsOp::Swr:
    case MipsOp::Ldl:
    case MipsOp::Ldr:
    case MipsOp::Sdl:
    case MipsOp::Sdr:
      lift_unaligned_partial(w, insn, il);
      return true;

    case MipsOp::Ll:
      if (insn.rt != REG_ZERO) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(insn.rt)}, INTRIN_LL, {mem_addr(il, 4, insn.rs, insn.simm)}));
      } else {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kDiscardTemp)}, INTRIN_LL, {mem_addr(il, 4, insn.rs, insn.simm)}));
      }
      return true;
    case MipsOp::Sc:
      if (insn.rt != REG_ZERO) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(insn.rt)}, INTRIN_SC,
                                       {mem_addr(il, 4, insn.rs, insn.simm), read_gpr(il, 4, insn.rt)}));
      } else {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kDiscardTemp)}, INTRIN_SC,
                                       {mem_addr(il, 4, insn.rs, insn.simm), il.Const(4, 0)}));
      }
      return true;
    case MipsOp::Cache:
      il.AddInstruction(il.Intrinsic({}, INTRIN_CACHE, {il.Const(4, insn.rt), mem_addr32(il, w, insn.rs, insn.simm)}));
      return true;
    case MipsOp::Pref:
      il.AddInstruction(il.Intrinsic({}, INTRIN_PREF, {il.Const(4, insn.rt), mem_addr32(il, w, insn.rs, insn.simm)}));
      return true;
    case MipsOp::Sync:
      il.AddInstruction(il.Intrinsic({}, INTRIN_SYNC, {il.Const(4, insn.sa)}));
      return true;
    case MipsOp::Synci:
      il.AddInstruction(il.Intrinsic({}, INTRIN_SYNCI, {mem_addr(il, 4, insn.rs, insn.simm)}));
      return true;

    // Syscall / Break / Traps
    case MipsOp::Syscall:
      if (profile == MipsProfile::R5900) {
        il.AddInstruction(il.SetRegister(4, REG_SYSCALL_NUM, il.LowPart(4, il.Register(8, REG_V1))));
      } else if (profile == MipsProfile::Allegrex) {
        il.AddInstruction(il.SetRegister(4, REG_SYSCALL_NUM, il.Const(4, insn.uimm)));
      }
      il.AddInstruction(il.SystemCall());
      return true;
    case MipsOp::Break:
      il.AddInstruction(il.Trap(static_cast<int64_t>(insn.uimm)));
      return true;
    case MipsOp::Tge:
      emit_trap_cond(il, il.CompareSignedGreaterEqual(w, read_gpr(il, w, insn.rs), read_gpr(il, w, insn.rt)), insn.uimm);
      return true;
    case MipsOp::Tgeu:
      emit_trap_cond(il, il.CompareUnsignedGreaterEqual(w, read_gpr(il, w, insn.rs), read_gpr(il, w, insn.rt)), insn.uimm);
      return true;
    case MipsOp::Tlt:
      emit_trap_cond(il, il.CompareSignedLessThan(w, read_gpr(il, w, insn.rs), read_gpr(il, w, insn.rt)), insn.uimm);
      return true;
    case MipsOp::Tltu:
      emit_trap_cond(il, il.CompareUnsignedLessThan(w, read_gpr(il, w, insn.rs), read_gpr(il, w, insn.rt)), insn.uimm);
      return true;
    case MipsOp::Teq:
      emit_trap_cond(il, il.CompareEqual(w, read_gpr(il, w, insn.rs), read_gpr(il, w, insn.rt)), insn.uimm);
      return true;
    case MipsOp::Tne:
      emit_trap_cond(il, il.CompareNotEqual(w, read_gpr(il, w, insn.rs), read_gpr(il, w, insn.rt)), insn.uimm);
      return true;
    case MipsOp::Tgei:
      emit_trap_cond(il, il.CompareSignedGreaterEqual(w, read_gpr(il, w, insn.rs), il.Const(w, sext64(insn.simm))));
      return true;
    case MipsOp::Tgeiu:
      emit_trap_cond(il, il.CompareUnsignedGreaterEqual(w, read_gpr(il, w, insn.rs), il.Const(w, sext64(insn.simm))));
      return true;
    case MipsOp::Tlti:
      emit_trap_cond(il, il.CompareSignedLessThan(w, read_gpr(il, w, insn.rs), il.Const(w, sext64(insn.simm))));
      return true;
    case MipsOp::Tltiu:
      emit_trap_cond(il, il.CompareUnsignedLessThan(w, read_gpr(il, w, insn.rs), il.Const(w, sext64(insn.simm))));
      return true;
    case MipsOp::Teqi:
      emit_trap_cond(il, il.CompareEqual(w, read_gpr(il, w, insn.rs), il.Const(w, sext64(insn.simm))));
      return true;
    case MipsOp::Tnei:
      emit_trap_cond(il, il.CompareNotEqual(w, read_gpr(il, w, insn.rs), il.Const(w, sext64(insn.simm))));
      return true;

    // COP0
    case MipsOp::Mfc0:
      if (insn.rt != REG_ZERO) {
        if (w == 4) {
          il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(insn.rt)}, INTRIN_MFC0,
                                         {il.Const(4, insn.rd), il.Const(4, insn.sel)}));
        } else {
          il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(LLIL_TEMP(0))}, INTRIN_MFC0,
                                         {il.Const(4, insn.rd), il.Const(4, insn.sel)}));
          il.AddInstruction(il.SetRegister(8, insn.rt, il.SignExtend(8, il.Register(4, LLIL_TEMP(0)))));
        }
      } else {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kDiscardTemp)}, INTRIN_MFC0,
                                       {il.Const(4, insn.rd), il.Const(4, insn.sel)}));
      }
      return true;
    case MipsOp::Mtc0:
      il.AddInstruction(il.Intrinsic({}, INTRIN_MTC0,
                                     {il.Const(4, insn.rd), il.Const(4, insn.sel), read_gpr32(il, w, insn.rt)}));
      return true;
    case MipsOp::Cfc0:
      if (insn.rt != REG_ZERO) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(insn.rt)}, INTRIN_CFC0, {il.Const(4, insn.rd)}));
      } else {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kDiscardTemp)}, INTRIN_CFC0, {il.Const(4, insn.rd)}));
      }
      return true;
    case MipsOp::Ctc0:
      il.AddInstruction(il.Intrinsic({}, INTRIN_CTC0, {il.Const(4, insn.rd), read_gpr(il, 4, insn.rt)}));
      return true;
    case MipsOp::Mfdr:
      if (insn.rt != REG_ZERO) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(LLIL_TEMP(0))}, INTRIN_MFDR,
                                       {il.Const(4, insn.rd), il.Const(4, insn.sel)}));
        il.AddInstruction(il.SetRegister(8, insn.rt, il.SignExtend(8, il.Register(4, LLIL_TEMP(0)))));
      } else {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kDiscardTemp)}, INTRIN_MFDR,
                                       {il.Const(4, insn.rd), il.Const(4, insn.sel)}));
      }
      return true;
    case MipsOp::Mtdr:
      il.AddInstruction(il.Intrinsic({}, INTRIN_MTDR,
                                     {il.Const(4, insn.rd), il.Const(4, insn.sel), read_gpr32(il, 8, insn.rt)}));
      return true;
    case MipsOp::Ei:
      if (profile == MipsProfile::Allegrex && insn.rt != REG_ZERO) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(insn.rt)}, INTRIN_EI, {}));
      } else {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kDiscardTemp)}, INTRIN_EI, {}));
      }
      return true;
    case MipsOp::Di:
      if (profile == MipsProfile::Allegrex && insn.rt != REG_ZERO) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(insn.rt)}, INTRIN_DI, {}));
      } else {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kDiscardTemp)}, INTRIN_DI, {}));
      }
      return true;
    case MipsOp::Tlbr: il.AddInstruction(il.Intrinsic({}, INTRIN_TLBR, {})); return true;
    case MipsOp::Tlbwi: il.AddInstruction(il.Intrinsic({}, INTRIN_TLBWI, {})); return true;
    case MipsOp::Tlbwr: il.AddInstruction(il.Intrinsic({}, INTRIN_TLBWR, {})); return true;
    case MipsOp::Tlbp: il.AddInstruction(il.Intrinsic({}, INTRIN_TLBP, {})); return true;
    case MipsOp::Eret:
      il.AddInstruction(il.Intrinsic({}, INTRIN_ERET, {}));
      il.AddInstruction(il.Return(il.ConstPointer(4, 0)));
      return true;
    case MipsOp::Deret:
      il.AddInstruction(il.Intrinsic({}, INTRIN_DERET, {}));
      il.AddInstruction(il.Return(il.ConstPointer(4, 0)));
      return true;
    case MipsOp::Rfe: il.AddInstruction(il.Intrinsic({}, INTRIN_RFE, {})); return true;
    case MipsOp::Wait: il.AddInstruction(il.Intrinsic({}, INTRIN_WAIT, {})); return true;
    case MipsOp::Iack: il.AddInstruction(il.Intrinsic({}, INTRIN_IACK, {})); return true;
    case MipsOp::Rdpgpr:
      if (insn.rd != REG_ZERO) {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(insn.rd)}, INTRIN_RDPGPR, {il.Const(4, insn.rt)}));
      } else {
        il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(kDiscardTemp)}, INTRIN_RDPGPR, {il.Const(4, insn.rt)}));
      }
      return true;
    case MipsOp::Wrpgpr:
      il.AddInstruction(il.Intrinsic({}, INTRIN_WRPGPR, {il.Const(4, insn.rd), read_gpr(il, 4, insn.rt)}));
      return true;
    case MipsOp::Me2c:
      il.AddInstruction(il.Intrinsic({}, INTRIN_ME2C, {il.Const(4, insn.word & 0x03FFFFFFu)}));
      return true;

    // COP1 single-precision FPU
    case MipsOp::Lwc1:
      write_fpr(il, insn.rt, il.Load(4, mem_addr(il, w, insn.rs, insn.simm)));
      return true;
    case MipsOp::Swc1:
      il.AddInstruction(il.Store(4, mem_addr(il, w, insn.rs, insn.simm), read_fpr(il, insn.rt)));
      return true;
    case MipsOp::Mfc1:
      write_gpr32_sext(il, w, insn.rt, read_fpr(il, insn.rd));
      return true;
    case MipsOp::Mtc1:
      write_fpr(il, insn.rd, read_gpr32(il, w, insn.rt));
      return true;
    case MipsOp::Cfc1: {
      if (insn.rd == 0) {
        write_gpr32_sext(il, w, insn.rt, il.Register(4, REG_FCR0));
      } else {
        // Reflect live FLAG_FCC0 in bit 23 of FCR31.
        ExprId cleared = il.And(4, il.Register(4, REG_FCR31), il.Const(4, ~(1u << 23)));
        ExprId cc_bit = il.ShiftLeft(4, il.BoolToInt(4, il.Flag(FLAG_FCC0)), il.Const(4, 23));
        write_gpr32_sext(il, w, insn.rt, il.Or(4, cleared, cc_bit));
      }
      return true;
    }
    case MipsOp::Ctc1: {
      if (insn.rd == 31) {
        il.AddInstruction(il.SetRegister(4, REG_FCR31, read_gpr32(il, w, insn.rt)));
        il.AddInstruction(il.SetFlag(
            FLAG_FCC0, il.CompareNotEqual(4, il.And(4, read_gpr32(il, w, insn.rt), il.Const(4, 1u << 23)), il.Const(4, 0))));
      } else {
        il.AddInstruction(il.Nop());
      }
      return true;
    }
    case MipsOp::AddS:
      write_fpr(il, insn.sa, il.FloatAdd(4, read_fpr(il, insn.rd), read_fpr(il, insn.rt)));
      return true;
    case MipsOp::SubS:
      write_fpr(il, insn.sa, il.FloatSub(4, read_fpr(il, insn.rd), read_fpr(il, insn.rt)));
      return true;
    case MipsOp::MulS:
      write_fpr(il, insn.sa, il.FloatMult(4, read_fpr(il, insn.rd), read_fpr(il, insn.rt)));
      return true;
    case MipsOp::DivS:
      write_fpr(il, insn.sa, il.FloatDiv(4, read_fpr(il, insn.rd), read_fpr(il, insn.rt)));
      return true;
    case MipsOp::SqrtS: {
      // R5900 sqrt.s reads ft (insn.rt); Allegrex reads fs (insn.rd)!
      uint8_t src = (profile == MipsProfile::R5900) ? insn.rt : insn.rd;
      write_fpr(il, insn.sa, il.FloatSqrt(4, read_fpr(il, src)));
      return true;
    }
    case MipsOp::AbsS:
      write_fpr(il, insn.sa, il.FloatAbs(4, read_fpr(il, insn.rd)));
      return true;
    case MipsOp::MovS:
      write_fpr(il, insn.sa, read_fpr(il, insn.rd));
      return true;
    case MipsOp::NegS:
      write_fpr(il, insn.sa, il.FloatNeg(4, read_fpr(il, insn.rd)));
      return true;
    case MipsOp::RsqrtS:
      // R5900 rsqrt.s fd, fs, ft => fs / sqrt(|ft|)
      write_fpr(il, insn.sa, il.FloatDiv(4, read_fpr(il, insn.rd), il.FloatSqrt(4, il.FloatAbs(4, read_fpr(il, insn.rt)))));
      return true;
    case MipsOp::AddaS:
      il.AddInstruction(il.SetRegister(4, REG_FACC, il.FloatAdd(4, read_fpr(il, insn.rd), read_fpr(il, insn.rt))));
      return true;
    case MipsOp::SubaS:
      il.AddInstruction(il.SetRegister(4, REG_FACC, il.FloatSub(4, read_fpr(il, insn.rd), read_fpr(il, insn.rt))));
      return true;
    case MipsOp::MulaS:
      il.AddInstruction(il.SetRegister(4, REG_FACC, il.FloatMult(4, read_fpr(il, insn.rd), read_fpr(il, insn.rt))));
      return true;
    case MipsOp::MaddS:
      write_fpr(il, insn.sa,
                il.FloatAdd(4, il.Register(4, REG_FACC), il.FloatMult(4, read_fpr(il, insn.rd), read_fpr(il, insn.rt))));
      return true;
    case MipsOp::MsubS:
      write_fpr(il, insn.sa,
                il.FloatSub(4, il.Register(4, REG_FACC), il.FloatMult(4, read_fpr(il, insn.rd), read_fpr(il, insn.rt))));
      return true;
    case MipsOp::MaddaS:
      il.AddInstruction(il.SetRegister(
          4, REG_FACC,
          il.FloatAdd(4, il.Register(4, REG_FACC), il.FloatMult(4, read_fpr(il, insn.rd), read_fpr(il, insn.rt)))));
      return true;
    case MipsOp::MsubaS:
      il.AddInstruction(il.SetRegister(
          4, REG_FACC,
          il.FloatSub(4, il.Register(4, REG_FACC), il.FloatMult(4, read_fpr(il, insn.rd), read_fpr(il, insn.rt)))));
      return true;
    case MipsOp::MaxS:
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(fpr_reg(insn.sa))}, INTRIN_FPU_MAX_S,
                                     {read_fpr(il, insn.rd), read_fpr(il, insn.rt)}));
      return true;
    case MipsOp::MinS:
      il.AddInstruction(il.Intrinsic({RegisterOrFlag::Register(fpr_reg(insn.sa))}, INTRIN_FPU_MIN_S,
                                     {read_fpr(il, insn.rd), read_fpr(il, insn.rt)}));
      return true;
    case MipsOp::CvtWS:
      write_fpr(il, insn.sa, il.FloatToInt(4, read_fpr(il, insn.rd)));
      return true;
    case MipsOp::RoundWS:
      il.AddInstruction(
          il.Intrinsic({RegisterOrFlag::Register(fpr_reg(insn.sa))}, INTRIN_FPU_ROUND_W_S, {read_fpr(il, insn.rd)}));
      return true;
    case MipsOp::TruncWS:
      write_fpr(il, insn.sa, il.FloatToInt(4, read_fpr(il, insn.rd)));
      return true;
    case MipsOp::CeilWS:
      il.AddInstruction(
          il.Intrinsic({RegisterOrFlag::Register(fpr_reg(insn.sa))}, INTRIN_FPU_CEIL_W_S, {read_fpr(il, insn.rd)}));
      return true;
    case MipsOp::FloorWS:
      il.AddInstruction(
          il.Intrinsic({RegisterOrFlag::Register(fpr_reg(insn.sa))}, INTRIN_FPU_FLOOR_W_S, {read_fpr(il, insn.rd)}));
      return true;
    case MipsOp::CvtSW:
      write_fpr(il, insn.sa, il.IntToFloat(4, read_fpr(il, insn.rd)));
      return true;
    case MipsOp::CmpS:
      emit_fpu_cmp(insn.cond, insn.rd, insn.rt, il);
      return true;
    case MipsOp::DisInt:
      il.AddInstruction(il.Intrinsic({}, INTRIN_DIS_INT, {}));
      return true;

    // Context-free branch fallback (when called outside LiftFunction, e.g. linear sweep / probes).
    case MipsOp::Jr:
      if (insn.rs == REG_RA) {
        il.AddInstruction(il.Return(read_gpr32(il, w, REG_RA)));
      } else {
        il.AddInstruction(il.Jump(read_gpr32(il, w, insn.rs)));
      }
      return true;
    case MipsOp::Jalr:
      if (insn.rd == REG_ZERO) {
        if (insn.rs == REG_RA) il.AddInstruction(il.Return(read_gpr32(il, w, REG_RA)));
        else il.AddInstruction(il.Jump(read_gpr32(il, w, insn.rs)));
      } else {
        il.AddInstruction(il.Call(read_gpr32(il, w, insn.rs)));
      }
      return true;
    case MipsOp::Jal:
      il.AddInstruction(il.Call(il.ConstPointer(4, insn.target)));
      return true;
    case MipsOp::J:
      emit_jump_to_target(il, insn.target);
      return true;

    default:
      if (insn.branch_kind != BranchKind::None) {
        return lift_mips_branch_with_delay(ctx, insn, addr, nullptr, addr + 4, il);
      }
      il.AddInstruction(il.Unimplemented());
      return true;
  }
}

bool lift_mips_branch_with_delay(const LiftContext& ctx, const MipsInsn& br, uint64_t branch_addr,
                                 const MipsInsn* delay, uint64_t delay_addr, LowLevelILFunction& il) {
  const MipsProfile profile = ctx.profile;
  const size_t w = gpr_width(profile);
  const uint64_t fallthrough = branch_addr + 8;

  auto emit_delay = [&]() {
    if (delay && delay->op == MipsOp::Invalid) {
      safe_set_cur_addr(il, delay_addr);
      il.AddInstruction(il.Undefined());
      safe_set_cur_addr(il, branch_addr);
    } else if (delay && delay->op != MipsOp::Nop) {
      safe_set_cur_addr(il, delay_addr);
      lift_mips_insn(ctx, *delay, delay_addr, il);
      safe_set_cur_addr(il, branch_addr);
    }
  };

  // Unconditional jump
  if (br.branch_kind == BranchKind::Unconditional) {
    emit_delay();
    emit_jump_to_target(il, br.target);
    return true;
  }

  // Unconditional call (jal, or bal = bgezal $zero)
  if (br.branch_kind == BranchKind::Call) {
    if (br.target == fallthrough) {
      // PIC get-PC idiom (`bal .+4`): sets $ra = fallthrough without creating a spurious call.
      il.AddInstruction(il.SetRegister(w, REG_RA, il.ConstPointer(w, fallthrough)));
      emit_delay();
      return true;
    }
    emit_delay();
    il.AddInstruction(il.Call(il.ConstPointer(4, br.target)));
    return true;
  }

  // Indirect jump / Return (jr, or jalr $zero, $rs)
  if (br.branch_kind == BranchKind::Return || br.branch_kind == BranchKind::IndirectJump) {
    const bool need_snap = delay && delay->op != MipsOp::Nop &&
                           (delay->op == MipsOp::Invalid || delay_may_write_gpr(*delay, br.rs));
    if (need_snap) {
      // Snapshot jump register into kBranchTemp (disjoint from all delay-slot temps!).
      il.AddInstruction(il.SetRegister(4, kBranchTemp, read_gpr32(il, w, br.rs)));
      emit_delay();
      ExprId tgt = il.Register(4, kBranchTemp);
      if (br.branch_kind == BranchKind::Return) il.AddInstruction(il.Return(tgt));
      else il.AddInstruction(il.Jump(tgt));
    } else {
      emit_delay();
      ExprId tgt = read_gpr32(il, w, br.rs);
      if (br.branch_kind == BranchKind::Return) il.AddInstruction(il.Return(tgt));
      else il.AddInstruction(il.Jump(tgt));
    }
    return true;
  }

  // Indirect call (jalr rd, rs with rd != $zero)
  if (br.branch_kind == BranchKind::IndirectCall) {
    const bool link_writes_rs = (br.rd != REG_RA && br.rd != REG_ZERO && br.rd == br.rs);
    const bool need_snap = link_writes_rs || (delay && delay->op != MipsOp::Nop &&
                                              (delay->op == MipsOp::Invalid || delay_may_write_gpr(*delay, br.rs)));
    if (need_snap) {
      // Snapshot target BEFORE link write & delay slot so `jalr $t9, $t9` jumps to OLD $t9 while delay sees NEW $t9!
      il.AddInstruction(il.SetRegister(4, kBranchTemp, read_gpr32(il, w, br.rs)));
      if (br.rd != REG_RA && br.rd != REG_ZERO) {
        il.AddInstruction(il.SetRegister(w, br.rd, il.ConstPointer(w, fallthrough)));
      }
      emit_delay();
      il.AddInstruction(il.Call(il.Register(4, kBranchTemp)));
    } else {
      if (br.rd != REG_RA && br.rd != REG_ZERO) {
        il.AddInstruction(il.SetRegister(w, br.rd, il.ConstPointer(w, fallthrough)));
      }
      emit_delay();
      il.AddInstruction(il.Call(read_gpr32(il, w, br.rs)));
    }
    return true;
  }

  // Conditional branch or conditional call
  if (br.branch_kind == BranchKind::Conditional || br.branch_kind == BranchKind::ConditionalCall) {
    const bool is_call = (br.branch_kind == BranchKind::ConditionalCall);

    if (is_call) {
      // bltzal/bgezal/bltzall/bgezall do NOT end the basic block; never emit mid-block LLIL_JUMP!
      // MIPS hardware unconditionally writes $ra = PC + 8 even when not taken (e.g. PIC `bltzal $0, .+4`).
      const bool never_taken_link =
          (br.op == MipsOp::Bltzal || br.op == MipsOp::Bltzall) && br.rs == REG_ZERO;
      if (never_taken_link) {
        il.AddInstruction(il.SetRegister(w, REG_RA, il.ConstPointer(w, fallthrough)));
        if (!br.branch_likely) emit_delay();
        return true;
      }
      if (br.target == fallthrough) {
        if (!br.branch_likely) {
          il.AddInstruction(il.SetRegister(w, REG_RA, il.ConstPointer(w, fallthrough)));
          emit_delay();
        } else {
          // Snapshot cond before writing $ra if rs == $ra!
          const bool need_ra_snap = (br.rs == REG_RA);
          if (need_ra_snap) {
            il.AddInstruction(il.SetRegister(1, kBranchTemp, il.BoolToInt(1, branch_cond_expr(profile, br, il))));
          }
          il.AddInstruction(il.SetRegister(w, REG_RA, il.ConstPointer(w, fallthrough)));
          LowLevelILLabel taken_lbl, done_lbl;
          ExprId c = need_ra_snap ? il.CompareNotEqual(1, il.Register(1, kBranchTemp), il.Const(1, 0))
                                  : branch_cond_expr(profile, br, il);
          il.AddInstruction(il.If(c, taken_lbl, done_lbl));
          il.MarkLabel(taken_lbl);
          emit_delay();
          il.AddInstruction(il.Goto(done_lbl));
          il.MarkLabel(done_lbl);
        }
        return true;
      }
      LowLevelILLabel taken_lbl, done_lbl;
      if (br.branch_likely) {
        // Snapshot cond before setting $ra when rs == $ra so `bltzall $ra, tgt` tests OLD $ra!
        const bool need_ra_snap = (br.rs == REG_RA);
        if (need_ra_snap) {
          il.AddInstruction(il.SetRegister(1, kBranchTemp, il.BoolToInt(1, branch_cond_expr(profile, br, il))));
        }
        il.AddInstruction(il.SetRegister(w, REG_RA, il.ConstPointer(w, fallthrough)));
        ExprId c = need_ra_snap ? il.CompareNotEqual(1, il.Register(1, kBranchTemp), il.Const(1, 0))
                                : branch_cond_expr(profile, br, il);
        il.AddInstruction(il.If(c, taken_lbl, done_lbl));
        il.MarkLabel(taken_lbl);
        emit_delay();
        il.AddInstruction(il.Call(il.ConstPointer(4, br.target)));
        il.AddInstruction(il.Goto(done_lbl));
        il.MarkLabel(done_lbl);
        return true;
      }
      const bool need_snap = (br.rs == REG_RA) || delay_clobbers_branch_cond(br, delay);
      if (need_snap) {
        il.AddInstruction(il.SetRegister(1, kBranchTemp, il.BoolToInt(1, branch_cond_expr(profile, br, il))));
        il.AddInstruction(il.SetRegister(w, REG_RA, il.ConstPointer(w, fallthrough)));
        emit_delay();
        il.AddInstruction(il.If(il.CompareNotEqual(1, il.Register(1, kBranchTemp), il.Const(1, 0)), taken_lbl, done_lbl));
      } else {
        il.AddInstruction(il.SetRegister(w, REG_RA, il.ConstPointer(w, fallthrough)));
        emit_delay();
        il.AddInstruction(il.If(branch_cond_expr(profile, br, il), taken_lbl, done_lbl));
      }
      il.MarkLabel(taken_lbl);
      il.AddInstruction(il.Call(il.ConstPointer(4, br.target)));
      il.AddInstruction(il.Goto(done_lbl));
      il.MarkLabel(done_lbl);
      return true;
    }

    if (br.branch_likely) {
      // Branch-likely: delay slot executes ONLY when taken, NULLIFIED when not taken!
      LowLevelILLabel taken_lbl, not_taken_lbl;
      BNLowLevelILLabel* false_existing = safe_label_for_addr(il, fallthrough);
      il.AddInstruction(il.If(branch_cond_expr(profile, br, il), taken_lbl,
                              false_existing ? *false_existing : not_taken_lbl));
      il.MarkLabel(taken_lbl);
      emit_delay();
      emit_jump_to_target(il, br.target);
      if (!false_existing) {
        il.MarkLabel(not_taken_lbl);
        emit_jump_to_target(il, fallthrough);
      }
      return true;
    }

    // Standard conditional branch: only snapshot into kBranchTemp when delay slot can clobber cond!
    LowLevelILLabel taken_lbl, not_taken_lbl;
    BNLowLevelILLabel* true_existing = safe_label_for_addr(il, br.target);
    BNLowLevelILLabel* false_existing = safe_label_for_addr(il, fallthrough);
    if (delay_clobbers_branch_cond(br, delay)) {
      il.AddInstruction(il.SetRegister(1, kBranchTemp, il.BoolToInt(1, branch_cond_expr(profile, br, il))));
      emit_delay();
      il.AddInstruction(il.If(il.CompareNotEqual(1, il.Register(1, kBranchTemp), il.Const(1, 0)),
                              true_existing ? *true_existing : taken_lbl,
                              false_existing ? *false_existing : not_taken_lbl));
    } else {
      emit_delay();
      il.AddInstruction(il.If(branch_cond_expr(profile, br, il),
                              true_existing ? *true_existing : taken_lbl,
                              false_existing ? *false_existing : not_taken_lbl));
    }
    if (!true_existing) {
      il.MarkLabel(taken_lbl);
      emit_jump_to_target(il, br.target);
    }
    if (!false_existing) {
      il.MarkLabel(not_taken_lbl);
      emit_jump_to_target(il, fallthrough);
    }
    return true;
  }

  return lift_mips_insn(ctx, br, branch_addr, il);
}

}  // namespace ps2psp::mips
