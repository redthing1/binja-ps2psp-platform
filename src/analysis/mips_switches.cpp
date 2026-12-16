#include "analysis/mips_switches.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include "mips/mips_types.hpp"
#include "util.hpp"

using namespace BinaryNinja;
using namespace ps2psp::mips;

namespace ps2psp::analysis {

namespace {

constexpr uint32_t kMaxSwitchCases = 1024;

struct SymVal {
  enum class Kind : uint8_t { Unknown, Const, Index, TablePtr, TableEntry, RelTableEntry };
  Kind kind = Kind::Unknown;
  uint32_t val = 0;       // Const value, TablePtr/TableEntry base, or RelTableEntry table_base
  uint32_t add_base = 0;  // RelTableEntry PIC base added to signed table entry
  uint8_t idx_reg = 0;    // Original pre-shift switch index GPR
  uint64_t sll_addr = 0;
  uint64_t addu_addr = 0;
  uint64_t lw_addr = 0;
  uint8_t sll_dest = 0;
};

struct TraceInsn {
  uint64_t addr = 0;
  MipsInsn insn;
};

bool read_insns(BinaryView* view, MipsProfile profile, uint64_t start, uint64_t end, std::vector<TraceInsn>& out) {
  if (end <= start || ((end - start) & 3u) != 0 || (end - start) > 0x2000u) return false;
  DataBuffer buf = view->ReadBuffer(start, static_cast<size_t>(end - start));
  if (buf.GetLength() < (end - start)) return false;
  const auto* p = static_cast<const uint8_t*>(buf.GetData());
  const size_t n = buf.GetLength() / 4;
  out.reserve(out.size() + n);
  for (size_t i = 0; i < n; ++i) {
    MipsInsn mi;
    if (!decode_mips(profile, rd_u32_le(p + i * 4), start + i * 4, mi)) return false;
    out.push_back({start + i * 4, mi});
  }
  return true;
}

// Find an unsigned upper bound `N` (`0 <= idx_reg < N`) from a dominating bounds-check predecessor block.
std::optional<uint32_t> find_bounds_from_pred(BinaryView* view, MipsProfile profile, const Ref<BasicBlock>& pred,
                                              uint64_t dispatch_start, uint8_t idx_reg) {
  if (!pred || pred->GetEnd() < pred->GetStart() + 8) return std::nullopt;
  const uint64_t scan_start = (pred->GetEnd() - pred->GetStart() > 80) ? (pred->GetEnd() - 80) : pred->GetStart();
  std::vector<TraceInsn> pins;
  if (!read_insns(view, profile, scan_start, pred->GetEnd(), pins) || pins.size() < 2) return std::nullopt;

  const MipsInsn& br = pins[pins.size() - 2].insn;
  const bool fallthrough_to_dispatch = (pred->GetEnd() == dispatch_start);
  const bool taken_to_dispatch = (br.target == dispatch_start);
  if (!fallthrough_to_dispatch && !taken_to_dispatch) return std::nullopt;

  // Determine whether dispatch runs when cmp_reg != 0 (e.g. sltiu cmp, idx, N; beq cmp, $zero, def)
  // or when cmp_reg == 0 (e.g. sltu cmp, lim, idx; bne cmp, $zero, def).
  uint8_t cmp_reg = 0;
  bool want_cmp_nonzero = false;
  if (br.op == MipsOp::Beq || br.op == MipsOp::Beql) {
    if (br.rs == REG_ZERO && br.rt != REG_ZERO)
      cmp_reg = br.rt;
    else if (br.rt == REG_ZERO && br.rs != REG_ZERO)
      cmp_reg = br.rs;
    else
      return std::nullopt;
    // beq cmp, $zero -> taken means cmp == 0; fallthrough means cmp != 0.
    want_cmp_nonzero = fallthrough_to_dispatch;
  } else if (br.op == MipsOp::Bne || br.op == MipsOp::Bnel) {
    if (br.rs == REG_ZERO && br.rt != REG_ZERO)
      cmp_reg = br.rt;
    else if (br.rt == REG_ZERO && br.rs != REG_ZERO)
      cmp_reg = br.rs;
    else
      return std::nullopt;
    // bne cmp, $zero -> taken means cmp != 0; fallthrough means cmp == 0.
    want_cmp_nonzero = taken_to_dispatch;
  } else {
    return std::nullopt;
  }

  // Track constant registers and simple moves inside `pred` up to the branch.
  std::array<std::optional<uint32_t>, 32> consts;
  consts[0] = 0;
  std::array<uint8_t, 32> alias;
  for (uint8_t r = 0; r < 32; ++r) alias[r] = r;

  std::optional<uint32_t> bound;
  // Also allow a copy of idx_reg in the delay slot of a non-likely branch (or taken branch-likely).
  const MipsInsn& delay = pins.back().insn;
  uint8_t tracked_idx = idx_reg;
  if (!br.branch_likely || taken_to_dispatch) {
    if ((delay.op == MipsOp::Addu || delay.op == MipsOp::Daddu || delay.op == MipsOp::Or) && delay.rd == idx_reg) {
      if (delay.rt == REG_ZERO)
        tracked_idx = delay.rs;
      else if (delay.rs == REG_ZERO)
        tracked_idx = delay.rt;
    } else if ((delay.op == MipsOp::Addiu || delay.op == MipsOp::Daddiu || delay.op == MipsOp::Ori) &&
               delay.rt == idx_reg && delay.simm == 0) {
      tracked_idx = delay.rs;
    }
  }

  for (size_t i = 0; i + 2 <= pins.size(); ++i) {
    if (i == pins.size() - 2) break;  // Stop before branch instruction itself.
    const MipsInsn& mi = pins[i].insn;

    if (mi.op == MipsOp::Lui && mi.rt != REG_ZERO) {
      consts[mi.rt] = mi.uimm << 16;
      alias[mi.rt] = mi.rt;
      continue;
    }
    if ((mi.op == MipsOp::Addiu || mi.op == MipsOp::Daddiu) && mi.rt != REG_ZERO) {
      if (consts[mi.rs].has_value()) {
        consts[mi.rt] = *consts[mi.rs] + static_cast<uint32_t>(mi.simm);
      } else {
        consts[mi.rt] = std::nullopt;
      }
      alias[mi.rt] = (mi.simm == 0) ? alias[mi.rs] : mi.rt;
      continue;
    }
    if (mi.op == MipsOp::Ori && mi.rt != REG_ZERO) {
      if (consts[mi.rs].has_value()) {
        consts[mi.rt] = *consts[mi.rs] | (mi.uimm & 0xFFFFu);
      } else {
        consts[mi.rt] = std::nullopt;
      }
      alias[mi.rt] = (mi.uimm == 0) ? alias[mi.rs] : mi.rt;
      continue;
    }
    if ((mi.op == MipsOp::Addu || mi.op == MipsOp::Daddu || mi.op == MipsOp::Or) && mi.rd != REG_ZERO) {
      if (mi.rt == REG_ZERO) {
        consts[mi.rd] = consts[mi.rs];
        alias[mi.rd] = alias[mi.rs];
        continue;
      }
      if (mi.rs == REG_ZERO) {
        consts[mi.rd] = consts[mi.rt];
        alias[mi.rd] = alias[mi.rt];
        continue;
      }
    }

    if (mi.op == MipsOp::Sltiu && mi.rt == cmp_reg && want_cmp_nonzero) {
      if (mi.rs == tracked_idx || alias[mi.rs] == tracked_idx || alias[mi.rs] == alias[tracked_idx]) {
        const uint32_t lim = static_cast<uint32_t>(mi.simm);
        if (lim >= 2 && lim <= kMaxSwitchCases) bound = lim;
      } else {
        bound = std::nullopt;
      }
      consts[mi.rt] = std::nullopt;
      alias[mi.rt] = mi.rt;
      continue;
    }
    if (mi.op == MipsOp::Sltu && mi.rd == cmp_reg) {
      if (want_cmp_nonzero) {
        // sltu cmp, idx, lim -> dispatch when idx < lim (count = lim).
        if ((mi.rs == tracked_idx || alias[mi.rs] == tracked_idx) && consts[mi.rt].has_value()) {
          const uint32_t lim = *consts[mi.rt];
          if (lim >= 2 && lim <= kMaxSwitchCases) bound = lim;
        } else {
          bound = std::nullopt;
        }
      } else {
        // sltu cmp, lim, idx -> dispatch when !(lim < idx), i.e. idx <= lim (count = lim + 1).
        if ((mi.rt == tracked_idx || alias[mi.rt] == tracked_idx) && consts[mi.rs].has_value()) {
          const uint32_t lim = *consts[mi.rs];
          if (lim >= 1 && lim < kMaxSwitchCases) bound = lim + 1u;
        } else {
          bound = std::nullopt;
        }
      }
      consts[mi.rd] = std::nullopt;
      alias[mi.rd] = mi.rd;
      continue;
    }

    // Invalidate overwritten GPRs.
    for (uint8_t r = 1; r < 32; ++r) {
      if (mips_writes_gpr(mi, r)) {
        consts[r] = std::nullopt;
        alias[r] = r;
        if (r == cmp_reg) bound = std::nullopt;
      }
    }
  }
  return bound;
}

}  // namespace

std::optional<MipsSwitchMatch> match_mips_switch_in_block(BinaryView* view, Platform* plat, uint64_t fn_start,
                                                          MipsProfile profile, BasicBlock* bb,
                                                          const std::vector<Ref<BasicBlock>>& preds,
                                                          std::optional<uint32_t> gp_val) {
  if (!view || !plat || !bb || bb->GetEnd() < bb->GetStart() + 8) return std::nullopt;
  const uint64_t jr_addr = bb->GetEnd() - 8;
  uint8_t jr_bytes[8];
  if (view->Read(jr_bytes, jr_addr, 8) < 8) return std::nullopt;
  MipsInsn jr_insn;
  if (!decode_mips(profile, rd_u32_le(jr_bytes), jr_addr, jr_insn)) return std::nullopt;
  if (jr_insn.op != MipsOp::Jr || jr_insn.rs == REG_RA || jr_insn.rs == REG_ZERO) return std::nullopt;

  MipsInsn jr_delay;
  const bool have_delay = decode_mips(profile, rd_u32_le(jr_bytes + 4), jr_addr + 4, jr_delay);

  // Collect optional hoisted delay-slot instruction from a unique predecessor ending in a branch to `bb`.
  std::vector<TraceInsn> trace;
  if (preds.size() == 1 && preds[0]) {
    const Ref<BasicBlock>& unique_pred = preds[0];
    if (unique_pred->GetEnd() >= unique_pred->GetStart() + 8) {
      uint8_t pbytes[8];
      if (view->Read(pbytes, unique_pred->GetEnd() - 8, 8) == 8) {
        MipsInsn pbr, pdel;
        if (decode_mips(profile, rd_u32_le(pbytes), unique_pred->GetEnd() - 8, pbr) &&
            decode_mips(profile, rd_u32_le(pbytes + 4), unique_pred->GetEnd() - 4, pdel) && pbr.has_delay_slot &&
            (!pbr.branch_likely || pbr.target == bb->GetStart()) && pdel.op != MipsOp::Nop) {
          trace.push_back({unique_pred->GetEnd() - 4, pdel});
        }
      }
    }
  }

  const uint64_t scan_start = (jr_addr - bb->GetStart() > 96) ? (jr_addr - 96) : bb->GetStart();
  if (!read_insns(view, profile, scan_start, jr_addr, trace)) return std::nullopt;

  // Forward symbolic trace of jump-table address calculation.
  std::array<SymVal, 32> regs;
  regs[0] = {SymVal::Kind::Const, 0, 0, 0, 0, 0, 0, 0};
  if (gp_val.has_value()) {
    regs[REG_GP] = {SymVal::Kind::Const, *gp_val, 0, 0, 0, 0, 0, 0};
  }

  for (const auto& ti : trace) {
    const MipsInsn& mi = ti.insn;
    auto reset_dst = [&](uint8_t r) {
      if (r != REG_ZERO) regs[r] = SymVal{};
    };

    if (mi.op == MipsOp::Lui && mi.rt != REG_ZERO) {
      regs[mi.rt] = {SymVal::Kind::Const, mi.uimm << 16, 0, 0, 0, 0, 0, 0};
      continue;
    }
    if ((mi.op == MipsOp::Addiu || mi.op == MipsOp::Daddiu) && mi.rt != REG_ZERO) {
      const SymVal& s = regs[mi.rs];
      if (s.kind == SymVal::Kind::Const) {
        regs[mi.rt] = {SymVal::Kind::Const, s.val + static_cast<uint32_t>(mi.simm), 0, 0, 0, 0, 0, 0};
      } else if (s.kind == SymVal::Kind::TablePtr) {
        SymVal n = s;
        n.val += static_cast<uint32_t>(mi.simm);
        regs[mi.rt] = n;
      } else if (mi.simm == 0) {
        regs[mi.rt] = s;
      } else {
        reset_dst(mi.rt);
      }
      continue;
    }
    if (mi.op == MipsOp::Ori && mi.rt != REG_ZERO) {
      const SymVal& s = regs[mi.rs];
      if (s.kind == SymVal::Kind::Const) {
        regs[mi.rt] = {SymVal::Kind::Const, s.val | (mi.uimm & 0xFFFFu), 0, 0, 0, 0, 0, 0};
      } else if (mi.uimm == 0) {
        regs[mi.rt] = s;
      } else {
        reset_dst(mi.rt);
      }
      continue;
    }
    if ((mi.op == MipsOp::Sll || mi.op == MipsOp::Dsll) && mi.sa == 2 && mi.rd != REG_ZERO && mi.rt != REG_ZERO) {
      regs[mi.rd] = {SymVal::Kind::Index, 0, 0, mi.rt, ti.addr, 0, 0, mi.rd};
      continue;
    }
    if ((mi.op == MipsOp::Addu || mi.op == MipsOp::Daddu || mi.op == MipsOp::Or) && mi.rd != REG_ZERO) {
      if (mi.rt == REG_ZERO) {
        regs[mi.rd] = regs[mi.rs];
        continue;
      }
      if (mi.rs == REG_ZERO) {
        regs[mi.rd] = regs[mi.rt];
        continue;
      }
    }
    if ((mi.op == MipsOp::Addu || mi.op == MipsOp::Daddu) && mi.rd != REG_ZERO) {
      const SymVal& a = regs[mi.rs];
      const SymVal& b = regs[mi.rt];
      if (a.kind == SymVal::Kind::Const && b.kind == SymVal::Kind::Index) {
        regs[mi.rd] = {SymVal::Kind::TablePtr, a.val, 0, b.idx_reg, b.sll_addr, ti.addr, 0, b.sll_dest};
      } else if (b.kind == SymVal::Kind::Const && a.kind == SymVal::Kind::Index) {
        regs[mi.rd] = {SymVal::Kind::TablePtr, b.val, 0, a.idx_reg, a.sll_addr, ti.addr, 0, a.sll_dest};
      } else if (a.kind == SymVal::Kind::TableEntry && b.kind == SymVal::Kind::Const) {
        SymVal n = a;
        n.kind = SymVal::Kind::RelTableEntry;
        n.add_base = b.val;
        regs[mi.rd] = n;
      } else if (b.kind == SymVal::Kind::TableEntry && a.kind == SymVal::Kind::Const) {
        SymVal n = b;
        n.kind = SymVal::Kind::RelTableEntry;
        n.add_base = a.val;
        regs[mi.rd] = n;
      } else {
        reset_dst(mi.rd);
      }
      continue;
    }
    if ((mi.op == MipsOp::Lw || mi.op == MipsOp::Lwu) && mi.rt != REG_ZERO) {
      const SymVal& b = regs[mi.rs];
      if (b.kind == SymVal::Kind::TablePtr) {
        regs[mi.rt] = {SymVal::Kind::TableEntry,
                       b.val + static_cast<uint32_t>(mi.simm),
                       0,
                       b.idx_reg,
                       b.sll_addr,
                       b.addu_addr,
                       ti.addr,
                       b.sll_dest};
      } else {
        reset_dst(mi.rt);
      }
      continue;
    }
    for (uint8_t r = 1; r < 32; ++r) {
      if (mips_writes_gpr(mi, r)) reset_dst(r);
    }
  }

  const SymVal& tgt = regs[jr_insn.rs];
  if (tgt.kind != SymVal::Kind::TableEntry && tgt.kind != SymVal::Kind::RelTableEntry) return std::nullopt;
  const uint64_t table_base = tgt.val;
  if ((table_base & 3u) != 0 || !view->IsValidOffset(table_base) || !view->IsOffsetBackedByFile(table_base)) {
    return std::nullopt;
  }

  // Only recover tables in writable segments (read-only .rodata tables are handled natively by BN).
  Ref<Segment> tbl_seg = view->GetSegmentAt(table_base);
  if (!tbl_seg || !(tbl_seg->GetFlags() & SegmentWritable)) return std::nullopt;

  // Recover exact case count from a dominating bounds-check predecessor block.
  std::optional<uint32_t> case_count;
  for (const auto& pred : preds) {
    if (!pred) continue;
    if (auto c = find_bounds_from_pred(view, profile, pred, bb->GetStart(), tgt.idx_reg)) {
      case_count = c;
      break;
    }
  }
  if (!case_count.has_value() || *case_count < 2 || *case_count > kMaxSwitchCases) return std::nullopt;

  const uint32_t ncases = *case_count;
  const size_t tbytes = static_cast<size_t>(ncases) * 4u;
  DataBuffer tbuf = view->ReadBuffer(table_base, tbytes);
  if (tbuf.GetLength() < tbytes) return std::nullopt;
  const auto* tp = static_cast<const uint8_t*>(tbuf.GetData());

  std::vector<uint64_t> targets;
  targets.reserve(ncases);
  for (uint32_t i = 0; i < ncases; ++i) {
    const uint32_t raw_ent = rd_u32_le(tp + i * 4u);
    const uint64_t target =
        (tgt.kind == SymVal::Kind::RelTableEntry) ? static_cast<uint32_t>(tgt.add_base + raw_ent) : raw_ent;
    if ((target & 3u) != 0 || !view->IsValidOffset(target) || !view->IsOffsetExecutable(target)) return std::nullopt;
    // Switch case labels belong to this function (never another function's entry point or wildly distant code).
    if (target < fn_start || target >= fn_start + 0x40000ull) return std::nullopt;
    if (target != fn_start) {
      if (auto other = view->GetAnalysisFunction(plat, target); other && other->GetStart() == target) {
        return std::nullopt;
      }
    }
    targets.push_back(target);
  }

  MipsSwitchMatch out;
  out.jr_addr = jr_addr;
  out.sll_addr = tgt.sll_addr;
  out.addu_addr = tgt.addu_addr;
  out.lw_addr = tgt.lw_addr;
  out.table_base = table_base;
  out.idx_reg = tgt.idx_reg;
  out.sll_dest = tgt.sll_dest;
  out.tgt_reg = jr_insn.rs;
  out.rel_table = (tgt.kind == SymVal::Kind::RelTableEntry);
  out.sll_in_block = (tgt.sll_addr >= bb->GetStart() && tgt.sll_addr < jr_addr);
  out.targets = std::move(targets);

  // Check whether rewriting `jr` directly into `JumpTo(idx, {0..N-1})` is completely side-effect-safe.
  bool idx_clobbered = false;
  bool sll_dest_used_outside_calc = false;
  bool after_sll = false;
  for (const auto& ti : trace) {
    if (ti.addr == out.sll_addr) {
      after_sll = true;
      if (out.sll_dest == out.idx_reg) idx_clobbered = true;
      continue;
    }
    if (!after_sll) continue;
    if (mips_writes_gpr(ti.insn, out.idx_reg)) idx_clobbered = true;
    if (ti.addr != out.addu_addr && ti.addr != out.lw_addr) {
      if (ti.insn.rs == out.sll_dest || ti.insn.rt == out.sll_dest || ti.insn.rs == out.tgt_reg ||
          ti.insn.rt == out.tgt_reg) {
        sll_dest_used_outside_calc = true;
      }
    }
  }
  const bool delay_reads_tgt = have_delay && jr_delay.op != MipsOp::Nop &&
                               (jr_delay.rs == out.tgt_reg || jr_delay.rt == out.tgt_reg ||
                                (idx_clobbered && (jr_delay.rs == out.sll_dest || jr_delay.rt == out.sll_dest)));

  out.idx_clobbered_before_jr = idx_clobbered;
  out.can_rewrite_index =
      !out.rel_table && !delay_reads_tgt && !sll_dest_used_outside_calc && (!idx_clobbered || out.sll_in_block);
  return out;
}

void define_mips_switch_table(BinaryView* view, const MipsSwitchMatch& sw) {
  if (!view || sw.targets.empty()) return;
  DataVariable existing;
  if (view->GetDataVariableAtAddress(sw.table_base, existing) && !existing.autoDiscovered) return;
  Ref<Type> elem = sw.rel_table ? Type::IntegerType(4, true) : Type::PointerType(4, Type::VoidType(), true);
  view->DefineDataVariable(sw.table_base,
                           Confidence<Ref<Type>>(Type::ArrayType(elem, sw.targets.size()), BN_DEFAULT_CONFIDENCE));
}

}  // namespace ps2psp::analysis
