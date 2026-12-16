#include <algorithm>
#include <array>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "mips/vfpu_types.hpp"

using namespace BinaryNinja;

namespace ps2psp::mips {

namespace {

uint32_t read_u32_le(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

void merge_single_pfx(bool& dst_known, uint32_t& dst_val, bool src_known, uint32_t src_val) {
  if (!dst_known) return;
  if (!src_known || dst_val != src_val) {
    dst_known = false;
  }
}

bool merge_prefix_state(VfpuPrefixState& dst, const VfpuPrefixState& src) {
  const VfpuPrefixState before = dst;
  merge_single_pfx(dst.spfx_known, dst.spfx, src.spfx_known, src.spfx);
  merge_single_pfx(dst.tpfx_known, dst.tpfx, src.tpfx_known, src.tpfx);
  merge_single_pfx(dst.dpfx_known, dst.dpfx, src.dpfx_known, src.dpfx);
  return !(dst == before);
}

VfpuPrefixState unknown_prefix_state() {
  VfpuPrefixState st;
  st.spfx_known = false;
  st.tpfx_known = false;
  st.dpfx_known = false;
  st.spfx_dirty = true;
  st.tpfx_dirty = true;
  st.dpfx_dirty = true;
  return st;
}

using DirtyFlags = std::array<bool, 3>;

struct BlockOutDirty {
  DirtyFlags taken{false, false, false};
  DirtyFlags fallthrough{false, false, false};
  bool operator==(const BlockOutDirty& o) const { return taken == o.taken && fallthrough == o.fallthrough; }
};

bool merge_dirty_flags(DirtyFlags& dst, const DirtyFlags& src) {
  bool changed = false;
  for (size_t k = 0; k < 3; ++k) {
    if (src[k] && !dst[k]) {
      dst[k] = true;
      changed = true;
    }
  }
  return changed;
}

bool is_never_taken_link(const MipsInsn& mi) {
  return (mi.op == MipsOp::Bltzal || mi.op == MipsOp::Bltzall) && mi.rs == REG_ZERO;
}

bool is_pic_get_pc_link(const MipsInsn& mi, uint64_t addr) {
  return (mi.branch_kind == BranchKind::Call || mi.branch_kind == BranchKind::ConditionalCall) &&
         mi.target == addr + 8;
}

// Exact whitelist of Allegrex instructions writing a GPR (no catch-all default!).
bool insn_writes_gpr(const MipsInsn& insn, uint8_t gpr) {
  if (gpr == REG_ZERO) return false;
  if (insn.op == MipsOp::VfpuOp) {
    VfpuDecoded v;
    if (decode_vfpu_detailed(insn.word, 0, v)) {
      return (v.op == VfpuOp::Mfv || v.op == VfpuOp::Mfvc) && v.gpr == gpr;
    }
    return false;
  }
  switch (insn.op) {
    case MipsOp::Jal: case MipsOp::Bltzal: case MipsOp::Bgezal: case MipsOp::Bltzall: case MipsOp::Bgezall:
      return gpr == REG_RA;
    case MipsOp::Sll: case MipsOp::Srl: case MipsOp::Sra: case MipsOp::Sllv: case MipsOp::Srlv: case MipsOp::Srav:
    case MipsOp::Rotr: case MipsOp::Rotrv: case MipsOp::Jalr: case MipsOp::Movz: case MipsOp::Movn:
    case MipsOp::Mfhi: case MipsOp::Mflo: case MipsOp::Clz: case MipsOp::Clo:
    case MipsOp::Add: case MipsOp::Addu: case MipsOp::Sub: case MipsOp::Subu:
    case MipsOp::And: case MipsOp::Or: case MipsOp::Xor: case MipsOp::Nor:
    case MipsOp::Slt: case MipsOp::Sltu: case MipsOp::Max: case MipsOp::Min:
    case MipsOp::Wsbh: case MipsOp::Wsbw: case MipsOp::Seb: case MipsOp::Seh: case MipsOp::Bitrev:
    case MipsOp::Rdpgpr:
      return insn.rd == gpr;
    case MipsOp::Addi: case MipsOp::Addiu: case MipsOp::Slti: case MipsOp::Sltiu:
    case MipsOp::Andi: case MipsOp::Ori: case MipsOp::Xori: case MipsOp::Lui:
    case MipsOp::Lb: case MipsOp::Lbu: case MipsOp::Lh: case MipsOp::Lhu:
    case MipsOp::Lw: case MipsOp::Lwl: case MipsOp::Lwr: case MipsOp::Ll: case MipsOp::Sc:
    case MipsOp::Mfc0: case MipsOp::Cfc0: case MipsOp::Mfc1: case MipsOp::Cfc1:
    case MipsOp::Mfic: case MipsOp::Ext: case MipsOp::Ins: case MipsOp::Rdhwr:
    case MipsOp::Ei: case MipsOp::Di:
      return insn.rt == gpr;
    default:
      return false;
  }
}

bool insn_is_mem_store(const MipsInsn& mi, bool is_v, const VfpuDecoded& vi) {
  if (is_v) {
    return vi.op == VfpuOp::SvS || vi.op == VfpuOp::SvQ || vi.op == VfpuOp::SvlQ || vi.op == VfpuOp::SvrQ;
  }
  switch (mi.op) {
    case MipsOp::Sb: case MipsOp::Sh: case MipsOp::Sw: case MipsOp::Swl: case MipsOp::Swr:
    case MipsOp::Sc: case MipsOp::Swc1: case MipsOp::Cache: case MipsOp::Sync: case MipsOp::Synci:
      return true;
    default:
      return false;
  }
}

bool insn_is_mem_load(const MipsInsn& mi, bool is_v, const VfpuDecoded& vi) {
  if (is_v) {
    return vi.op == VfpuOp::LvS || vi.op == VfpuOp::LvQ || vi.op == VfpuOp::LvlQ || vi.op == VfpuOp::LvrQ;
  }
  switch (mi.op) {
    case MipsOp::Lb: case MipsOp::Lbu: case MipsOp::Lh: case MipsOp::Lhu:
    case MipsOp::Lw: case MipsOp::Lwl: case MipsOp::Lwr: case MipsOp::Ll:
    case MipsOp::Lwc1: case MipsOp::Sync: case MipsOp::Synci:
      return true;
    default:
      return false;
  }
}

bool vfpu_regs_overlap(uint8_t reg_a, VfpuSize sz_a, uint8_t reg_b, VfpuSize sz_b) {
  const auto ra = vfpu_vec_regs(reg_a, sz_a);
  const auto rb = vfpu_vec_regs(reg_b, sz_b);
  const uint8_t na = static_cast<uint8_t>(sz_a);
  const uint8_t nb = static_cast<uint8_t>(sz_b);
  for (uint8_t i = 0; i < na; ++i) {
    for (uint8_t j = 0; j < nb; ++j) {
      if (ra[i] == rb[j]) return true;
    }
  }
  return false;
}

void detect_vfpu_quad_pairs_in_block(uint64_t start, const uint8_t* bytes, size_t len, MipsFnCtx& ctx) {
  const size_t count = len / 4;
  std::vector<MipsInsn> mins(count);
  std::vector<VfpuDecoded> vins(count);
  std::vector<bool> is_vfpu(count, false);

  for (size_t i = 0; i < count; ++i) {
    const uint32_t w = read_u32_le(bytes + i * 4);
    const uint64_t a = start + i * 4;
    if (decode_mips(MipsProfile::Allegrex, w, a, mins[i]) && mins[i].op == MipsOp::VfpuOp) {
      is_vfpu[i] = decode_vfpu_detailed(w, a, vins[i]);
    }
  }

  for (size_t i = 0; i < count; ++i) {
    // Never pair starting at a branch or its delay slot!
    if (mins[i].has_delay_slot) {
      ++i;
      continue;
    }
    if (!is_vfpu[i]) continue;
    const uint64_t a1 = start + i * 4;
    if (ctx.fused_skip.count(a1) || ctx.fused_pairs.count(a1)) continue;

    const VfpuOp op1 = vins[i].op;
    if (op1 != VfpuOp::LvlQ && op1 != VfpuOp::LvrQ && op1 != VfpuOp::SvlQ && op1 != VfpuOp::SvrQ) continue;

    const bool is_load = (op1 == VfpuOp::LvlQ || op1 == VfpuOp::LvrQ);
    const VfpuOp want = is_load ? ((op1 == VfpuOp::LvlQ) ? VfpuOp::LvrQ : VfpuOp::LvlQ)
                                : ((op1 == VfpuOp::SvlQ) ? VfpuOp::SvrQ : VfpuOp::SvlQ);

    const size_t limit = std::min(count, i + 9);
    for (size_t j = i + 1; j < limit; ++j) {
      const uint64_t a2 = start + j * 4;
      if (mins[j].has_delay_slot || mins[j].branch_kind != BranchKind::None) break;

      if (is_vfpu[j] && vins[j].op == want && vins[j].gpr == vins[i].gpr && vins[j].vt == vins[i].vt &&
          !ctx.fused_skip.count(a2) && !ctx.fused_pairs.count(a2)) {
        const int32_t left_off = (op1 == VfpuOp::LvlQ || op1 == VfpuOp::SvlQ) ? vins[i].simm : vins[j].simm;
        const int32_t right_off = (op1 == VfpuOp::LvrQ || op1 == VfpuOp::SvrQ) ? vins[i].simm : vins[j].simm;
        if (left_off - right_off == 12) {
          ctx.fused_pairs[a1] = FusedMemPair{
              is_load ? FusedMemKind::Load128Q : FusedMemKind::Store128Q,
              a2,
              vins[i].gpr,
              vins[i].vt,
              right_off,
          };
          ctx.fused_skip.insert(a2);
          break;
        }
      }

      // Abort pairing on base GPR clobber, memory aliasing, or overlapping VFPU register use.
      if (insn_writes_gpr(mins[j], vins[i].gpr)) break;
      if (is_load) {
        if (insn_is_mem_store(mins[j], is_vfpu[j], vins[j])) break;
      } else {
        if (insn_is_mem_load(mins[j], is_vfpu[j], vins[j]) || insn_is_mem_store(mins[j], is_vfpu[j], vins[j])) break;
      }
      if (is_vfpu[j]) {
        const VfpuOp opj = vins[j].op;
        if (opj == VfpuOp::Vpfxs || opj == VfpuOp::Vpfxt || opj == VfpuOp::Vpfxd || opj == VfpuOp::Vnop) {
          continue;
        }
        if (opj == VfpuOp::LvlQ || opj == VfpuOp::LvrQ || opj == VfpuOp::SvlQ || opj == VfpuOp::SvrQ ||
            opj == VfpuOp::LvQ || opj == VfpuOp::SvQ || opj == VfpuOp::LvS || opj == VfpuOp::SvS) {
          if (vfpu_regs_overlap(vins[i].vt, VfpuSize::Q, vins[j].vt, vins[j].size)) break;
          continue;
        }
        break;
      }
    }
  }
}

struct EdgeInfo {
  uint64_t target = 0;
  BNBranchType type = UnconditionalBranch;
};

struct BlockWords {
  uint64_t start = 0;
  std::vector<uint32_t> words;
  std::vector<EdgeInfo> edges;
  bool has_unresolved_exit = false;
};

struct BlockOutStates {
  VfpuPrefixState taken;
  VfpuPrefixState fallthrough;
  bool operator==(const BlockOutStates& o) const { return taken == o.taken && fallthrough == o.fallthrough; }
};

using DefSets = std::array<std::unordered_set<uint64_t>, 3>;

struct BlockOutDefs {
  DefSets taken;
  DefSets fallthrough;
  bool operator==(const BlockOutDefs& o) const { return taken == o.taken && fallthrough == o.fallthrough; }
};

bool union_def_sets(DefSets& dst, const DefSets& src) {
  bool changed = false;
  for (size_t k = 0; k < 3; ++k) {
    for (uint64_t a : src[k]) {
      if (dst[k].insert(a).second) changed = true;
    }
  }
  return changed;
}

void apply_single_vfpu_state(uint32_t w, uint64_t addr, VfpuPrefixState& st) {
  VfpuDecoded v;
  if (!decode_vfpu_detailed(w, addr, v)) return;
  switch (v.prefix_behavior) {
    case VfpuPrefixBehavior::Preserves:
      break;
    case VfpuPrefixBehavior::SetsSpfx:
      st.spfx_known = true;
      st.spfx = v.uimm;
      break;
    case VfpuPrefixBehavior::SetsTpfx:
      st.tpfx_known = true;
      st.tpfx = v.uimm;
      break;
    case VfpuPrefixBehavior::SetsDpfx:
      st.dpfx_known = true;
      st.dpfx = v.uimm;
      break;
    case VfpuPrefixBehavior::WritesCtrlReg:
      if (v.ctrl == 0) st.spfx_known = false;
      else if (v.ctrl == 1) st.tpfx_known = false;
      else if (v.ctrl == 2) st.dpfx_known = false;
      break;
    case VfpuPrefixBehavior::Consumes:
      st = VfpuPrefixState{};
      break;
  }
}

void apply_single_vfpu_defs(uint32_t w, uint64_t addr, VfpuPrefixState& st, DefSets& defs,
                            std::unordered_set<uint64_t>* all_defs, std::unordered_set<uint64_t>* non_elidable,
                            MipsFnCtx* record_ctx) {
  VfpuDecoded v;
  if (!decode_vfpu_detailed(w, addr, v)) return;
  if ((v.op == VfpuOp::Mfvc || v.op == VfpuOp::Vmfvc) && v.ctrl <= 2) {
    if (non_elidable) {
      for (uint64_t d : defs[v.ctrl]) non_elidable->insert(d);
    }
  }
  switch (v.prefix_behavior) {
    case VfpuPrefixBehavior::Preserves:
      break;
    case VfpuPrefixBehavior::SetsSpfx:
      st.spfx_known = true;
      st.spfx = v.uimm;
      defs[0].clear();
      defs[0].insert(addr);
      if (all_defs) all_defs->insert(addr);
      break;
    case VfpuPrefixBehavior::SetsTpfx:
      st.tpfx_known = true;
      st.tpfx = v.uimm;
      defs[1].clear();
      defs[1].insert(addr);
      if (all_defs) all_defs->insert(addr);
      break;
    case VfpuPrefixBehavior::SetsDpfx:
      st.dpfx_known = true;
      st.dpfx = v.uimm;
      defs[2].clear();
      defs[2].insert(addr);
      if (all_defs) all_defs->insert(addr);
      break;
    case VfpuPrefixBehavior::WritesCtrlReg:
      if (v.ctrl == 0) { st.spfx_known = false; defs[0].clear(); }
      else if (v.ctrl == 1) { st.tpfx_known = false; defs[1].clear(); }
      else if (v.ctrl == 2) { st.dpfx_known = false; defs[2].clear(); }
      break;
    case VfpuPrefixBehavior::Consumes:
      if (record_ctx && !st.is_default()) {
        record_ctx->vfpu_prefixes[addr] = st;
      }
      if (non_elidable) {
        if (!st.spfx_known) for (uint64_t d : defs[0]) non_elidable->insert(d);
        if (!st.tpfx_known) for (uint64_t d : defs[1]) non_elidable->insert(d);
        if (!st.dpfx_known) for (uint64_t d : defs[2]) non_elidable->insert(d);
      }
      st = VfpuPrefixState{};
      defs[0].clear();
      defs[1].clear();
      defs[2].clear();
      break;
  }
}

BlockOutStates simulate_block_states(const BlockWords& bw, const VfpuPrefixState& entry_st) {
  VfpuPrefixState st = entry_st;
  BlockOutStates out{st, st};
  bool split_likely = false;

  for (size_t i = 0; i < bw.words.size(); ++i) {
    const uint64_t addr = bw.start + i * 4;
    const uint32_t w = bw.words[i];
    MipsInsn mi;
    if (decode_mips(MipsProfile::Allegrex, w, addr, mi) && mi.has_delay_slot) {
      if (mi.branch_kind == BranchKind::Call || mi.branch_kind == BranchKind::IndirectCall) {
        if (is_pic_get_pc_link(mi, addr)) {
          // PIC get-PC idiom (jal .+8): no external callee runs; delay slot runs on next iteration.
          continue;
        }
        if (i + 1 < bw.words.size()) {
          apply_single_vfpu_state(bw.words[i + 1], addr + 4, st);
          ++i;
        }
        // Callee returns with clean default prefixes per PSP ABI.
        st = VfpuPrefixState{};
        continue;
      }
      if (mi.branch_kind == BranchKind::ConditionalCall) {
        if (is_never_taken_link(mi)) {
          // bltzal $zero -> delay executes, no call; bltzall $zero -> delay nullified, no call.
          if (mi.branch_likely && i + 1 < bw.words.size()) ++i;
          continue;
        }
        if (is_pic_get_pc_link(mi, addr)) {
          if (!mi.branch_likely || (mi.op == MipsOp::Bgezall && mi.rs == REG_ZERO)) {
            continue;
          }
          VfpuPrefixState before_delay = st;
          if (i + 1 < bw.words.size()) {
            apply_single_vfpu_state(bw.words[i + 1], addr + 4, st);
            ++i;
          }
          merge_prefix_state(st, before_delay);
          continue;
        }
        VfpuPrefixState before_delay = st;
        if (i + 1 < bw.words.size()) {
          apply_single_vfpu_state(bw.words[i + 1], addr + 4, st);
          ++i;
        }
        VfpuPrefixState not_taken = mi.branch_likely ? before_delay : st;
        VfpuPrefixState taken = VfpuPrefixState{};
        st = taken;
        merge_prefix_state(st, not_taken);
        continue;
      }
      if (mi.branch_likely && mi.branch_kind == BranchKind::Conditional && i + 1 < bw.words.size()) {
        // Fallthrough nullifies the delay slot; taken executes it!
        out.fallthrough = st;
        apply_single_vfpu_state(bw.words[i + 1], addr + 4, st);
        out.taken = st;
        split_likely = true;
        ++i;
        continue;
      }
      // Non-likely conditional/unconditional branch: delay slot executes on both paths on next iteration.
      continue;
    }
    apply_single_vfpu_state(w, addr, st);
  }

  if (!split_likely) {
    out.taken = st;
    out.fallthrough = st;
  }
  return out;
}

BlockOutDefs simulate_block_defs(const BlockWords& bw, const VfpuPrefixState& entry_st, const DefSets& entry_defs,
                                 std::unordered_set<uint64_t>* all_defs, std::unordered_set<uint64_t>* non_elidable,
                                 MipsFnCtx* record_ctx) {
  VfpuPrefixState st = entry_st;
  DefSets defs = entry_defs;
  BlockOutDefs out{defs, defs};
  bool split_likely = false;

  auto mark_all_non_elidable = [&](const DefSets& ds) {
    if (!non_elidable) return;
    for (size_t k = 0; k < 3; ++k) {
      for (uint64_t d : ds[k]) non_elidable->insert(d);
    }
  };

  for (size_t i = 0; i < bw.words.size(); ++i) {
    const uint64_t addr = bw.start + i * 4;
    const uint32_t w = bw.words[i];
    MipsInsn mi;
    if (decode_mips(MipsProfile::Allegrex, w, addr, mi) && mi.has_delay_slot) {
      if (mi.branch_kind == BranchKind::Call || mi.branch_kind == BranchKind::IndirectCall) {
        if (is_pic_get_pc_link(mi, addr)) {
          continue;
        }
        if (i + 1 < bw.words.size()) {
          apply_single_vfpu_defs(bw.words[i + 1], addr + 4, st, defs, all_defs, non_elidable, record_ctx);
          ++i;
        }
        // Any prefix still live entering a call cannot be elided!
        mark_all_non_elidable(defs);
        st = VfpuPrefixState{};
        defs[0].clear();
        defs[1].clear();
        defs[2].clear();
        continue;
      }
      if (mi.branch_kind == BranchKind::ConditionalCall) {
        if (is_never_taken_link(mi)) {
          if (mi.branch_likely && i + 1 < bw.words.size()) ++i;
          continue;
        }
        if (is_pic_get_pc_link(mi, addr)) {
          if (!mi.branch_likely || (mi.op == MipsOp::Bgezall && mi.rs == REG_ZERO)) {
            continue;
          }
          VfpuPrefixState before_st = st;
          DefSets before_defs = defs;
          if (i + 1 < bw.words.size()) {
            apply_single_vfpu_defs(bw.words[i + 1], addr + 4, st, defs, all_defs, non_elidable, record_ctx);
            ++i;
          }
          merge_prefix_state(st, before_st);
          union_def_sets(defs, before_defs);
          continue;
        }
        VfpuPrefixState before_st = st;
        DefSets before_defs = defs;
        if (i + 1 < bw.words.size()) {
          apply_single_vfpu_defs(bw.words[i + 1], addr + 4, st, defs, all_defs, non_elidable, record_ctx);
          ++i;
        }
        mark_all_non_elidable(defs);
        VfpuPrefixState not_taken_st = mi.branch_likely ? before_st : st;
        DefSets not_taken_defs = mi.branch_likely ? before_defs : defs;
        st = VfpuPrefixState{};
        merge_prefix_state(st, not_taken_st);
        defs = not_taken_defs;
        continue;
      }
      if (mi.branch_likely && mi.branch_kind == BranchKind::Conditional && i + 1 < bw.words.size()) {
        out.fallthrough = defs;
        apply_single_vfpu_defs(bw.words[i + 1], addr + 4, st, defs, all_defs, non_elidable, record_ctx);
        out.taken = defs;
        split_likely = true;
        ++i;
        continue;
      }
      continue;
    }
    apply_single_vfpu_defs(w, addr, st, defs, all_defs, non_elidable, record_ctx);
  }

  if (!split_likely) {
    out.taken = defs;
    out.fallthrough = defs;
  }
  return out;
}

void apply_single_vfpu_dirty(uint32_t w, uint64_t addr, DirtyFlags& dirty,
                             const std::unordered_set<uint64_t>& elided_prefixes, MipsFnCtx* record_ctx) {
  VfpuDecoded v;
  if (!decode_vfpu_detailed(w, addr, v)) return;
  switch (v.prefix_behavior) {
    case VfpuPrefixBehavior::Preserves:
      break;
    case VfpuPrefixBehavior::SetsSpfx:
      if (!elided_prefixes.count(addr)) dirty[0] = true;
      break;
    case VfpuPrefixBehavior::SetsTpfx:
      if (!elided_prefixes.count(addr)) dirty[1] = true;
      break;
    case VfpuPrefixBehavior::SetsDpfx:
      if (!elided_prefixes.count(addr)) dirty[2] = true;
      break;
    case VfpuPrefixBehavior::WritesCtrlReg:
      if (v.ctrl <= 2) dirty[v.ctrl] = true;
      break;
    case VfpuPrefixBehavior::Consumes:
      if (record_ctx && (dirty[0] || dirty[1] || dirty[2])) {
        VfpuPrefixState& st = record_ctx->vfpu_prefixes[addr];
        st.spfx_dirty = st.spfx_dirty || dirty[0];
        st.tpfx_dirty = st.tpfx_dirty || dirty[1];
        st.dpfx_dirty = st.dpfx_dirty || dirty[2];
      }
      dirty = {false, false, false};
      break;
  }
}

BlockOutDirty simulate_block_dirty(const BlockWords& bw, const DirtyFlags& entry_dirty,
                                   const std::unordered_set<uint64_t>& elided_prefixes, MipsFnCtx* record_ctx) {
  DirtyFlags dirty = entry_dirty;
  BlockOutDirty out{dirty, dirty};
  bool split_likely = false;

  for (size_t i = 0; i < bw.words.size(); ++i) {
    const uint64_t addr = bw.start + i * 4;
    const uint32_t w = bw.words[i];
    MipsInsn mi;
    if (decode_mips(MipsProfile::Allegrex, w, addr, mi) && mi.has_delay_slot) {
      if (mi.branch_kind == BranchKind::Call || mi.branch_kind == BranchKind::IndirectCall) {
        if (is_pic_get_pc_link(mi, addr)) {
          continue;
        }
        if (i + 1 < bw.words.size()) {
          apply_single_vfpu_dirty(bw.words[i + 1], addr + 4, dirty, elided_prefixes, record_ctx);
          ++i;
        }
        dirty = {false, false, false};
        continue;
      }
      if (mi.branch_kind == BranchKind::ConditionalCall) {
        if (is_never_taken_link(mi)) {
          if (mi.branch_likely && i + 1 < bw.words.size()) ++i;
          continue;
        }
        if (is_pic_get_pc_link(mi, addr)) {
          if (!mi.branch_likely || (mi.op == MipsOp::Bgezall && mi.rs == REG_ZERO)) {
            continue;
          }
          DirtyFlags before_dirty = dirty;
          if (i + 1 < bw.words.size()) {
            apply_single_vfpu_dirty(bw.words[i + 1], addr + 4, dirty, elided_prefixes, record_ctx);
            ++i;
          }
          merge_dirty_flags(dirty, before_dirty);
          continue;
        }
        DirtyFlags before_dirty = dirty;
        if (i + 1 < bw.words.size()) {
          apply_single_vfpu_dirty(bw.words[i + 1], addr + 4, dirty, elided_prefixes, record_ctx);
          ++i;
        }
        dirty = mi.branch_likely ? before_dirty : dirty;
        continue;
      }
      if (mi.branch_likely && mi.branch_kind == BranchKind::Conditional && i + 1 < bw.words.size()) {
        out.fallthrough = dirty;
        apply_single_vfpu_dirty(bw.words[i + 1], addr + 4, dirty, elided_prefixes, record_ctx);
        out.taken = dirty;
        split_likely = true;
        ++i;
        continue;
      }
      continue;
    }
    apply_single_vfpu_dirty(w, addr, dirty, elided_prefixes, record_ctx);
  }

  if (!split_likely) {
    out.taken = dirty;
    out.fallthrough = dirty;
  }
  return out;
}

}  // namespace

void analyze_vfpu_prefixes(BinaryView* view, const std::vector<Ref<BasicBlock>>& blocks, uint64_t entry_addr,
                           MipsFnCtx& fn_ctx) {
  if (!view || blocks.empty()) return;

  std::unordered_map<uint64_t, BlockWords> bmap;
  std::vector<uint64_t> order;
  order.reserve(blocks.size());

  for (const auto& blk : blocks) {
    const uint64_t start = blk->GetStart();
    const uint64_t end = blk->GetEnd();
    if (end <= start) continue;
    const size_t len = static_cast<size_t>(end - start);
    DataBuffer buf = view->ReadBuffer(start, len);
    if (buf.GetLength() < len) continue;
    const uint8_t* raw = static_cast<const uint8_t*>(buf.GetData());

    // First detect non-adjacent lvl.q/lvr.q and svl.q/svr.q pairs within this block.
    detect_vfpu_quad_pairs_in_block(start, raw, len, fn_ctx);

    BlockWords bw;
    bw.start = start;
    bw.words.resize(len / 4);
    for (size_t i = 0; i < bw.words.size(); ++i) {
      bw.words[i] = read_u32_le(raw + i * 4);
    }
    // During AnalyzeBasicBlocks (before context.Finalize()), finalized outgoing edges are empty
    // and CFG successors live in PendingOutgoingEdges — read whichever is populated!
    const auto edges = blk->GetOutgoingEdges();
    if (!edges.empty()) {
      for (const auto& e : edges) {
        if (e.target) {
          bw.edges.push_back(EdgeInfo{e.target->GetStart(), e.type});
        } else {
          bw.has_unresolved_exit = true;
        }
      }
    } else {
      const auto pending = blk->GetPendingOutgoingEdges();
      if (pending.empty()) {
        bw.has_unresolved_exit = true;
      }
      for (const auto& pe : pending) {
        bw.edges.push_back(EdgeInfo{pe.target, pe.type});
      }
    }
    if (blk->HasUndeterminedOutgoingEdges() || blk->IsFallThroughToFunction()) {
      bw.has_unresolved_exit = true;
    }
    order.push_back(start);
    bmap.emplace(start, std::move(bw));
  }

  if (order.empty()) return;

  // Pass 1: Worklist forward dataflow over (spfx, tpfx, dpfx), starting from explicit entry_addr.
  std::unordered_map<uint64_t, VfpuPrefixState> in_state;
  std::unordered_map<uint64_t, BlockOutStates> out_state;
  std::deque<uint64_t> worklist;
  std::unordered_set<uint64_t> in_queue;

  auto run_state_worklist = [&]() {
    while (!worklist.empty()) {
      const uint64_t bstart = worklist.front();
      worklist.pop_front();
      in_queue.erase(bstart);

      auto bit = bmap.find(bstart);
      if (bit == bmap.end()) continue;
      const BlockWords& bw = bit->second;

      const BlockOutStates out = simulate_block_states(bw, in_state[bstart]);
      auto oit = out_state.find(bstart);
      if (oit != out_state.end() && oit->second == out) continue;
      out_state[bstart] = out;

      for (const auto& edge : bw.edges) {
        if (bmap.find(edge.target) == bmap.end()) continue;
        const VfpuPrefixState& edge_st = (edge.type == FalseBranch) ? out.fallthrough : out.taken;
        auto sit = in_state.find(edge.target);
        bool changed = false;
        if (sit == in_state.end()) {
          in_state[edge.target] = edge_st;
          changed = true;
        } else {
          changed = merge_prefix_state(sit->second, edge_st);
        }
        if (changed && in_queue.insert(edge.target).second) {
          worklist.push_back(edge.target);
        }
      }
    }
  };

  const uint64_t entry = bmap.count(entry_addr) ? entry_addr : order[0];
  in_state[entry] = VfpuPrefixState{};
  worklist.push_back(entry);
  in_queue.insert(entry);
  run_state_worklist();

  // Seed any blocks unreachable from entry (e.g. indirect-jump islands) conservatively with Unknown!
  std::unordered_set<uint64_t> unreachable_seeds;
  for (uint64_t bstart : order) {
    if (in_state.find(bstart) == in_state.end()) {
      unreachable_seeds.insert(bstart);
      in_state[bstart] = unknown_prefix_state();
      if (in_queue.insert(bstart).second) worklist.push_back(bstart);
    }
  }
  run_state_worklist();

  // Pass 2: Multi-hop reaching-definitions dataflow for exact elision soundness.
  std::unordered_map<uint64_t, DefSets> reach_in;
  std::unordered_map<uint64_t, BlockOutDefs> reach_out;
  for (uint64_t bstart : order) {
    reach_in[bstart] = DefSets{};
    if (in_queue.insert(bstart).second) worklist.push_back(bstart);
  }
  while (!worklist.empty()) {
    const uint64_t bstart = worklist.front();
    worklist.pop_front();
    in_queue.erase(bstart);

    const BlockWords& bw = bmap[bstart];
    const BlockOutDefs out = simulate_block_defs(bw, in_state[bstart], reach_in[bstart], nullptr, nullptr, nullptr);
    auto oit = reach_out.find(bstart);
    if (oit != reach_out.end() && oit->second == out) continue;
    reach_out[bstart] = out;

    for (const auto& edge : bw.edges) {
      if (bmap.find(edge.target) == bmap.end()) continue;
      const DefSets& edge_defs = (edge.type == FalseBranch) ? out.fallthrough : out.taken;
      if (union_def_sets(reach_in[edge.target], edge_defs) && in_queue.insert(edge.target).second) {
        worklist.push_back(edge.target);
      }
    }
  }

  // Pass 3: Record prefix states at Consumes sites and identify every non-elidable vpfx* def.
  std::unordered_set<uint64_t> all_pfx_defs;
  std::unordered_set<uint64_t> non_elidable_defs;

  for (uint64_t bstart : order) {
    const BlockWords& bw = bmap[bstart];
    const BlockOutDefs out =
        simulate_block_defs(bw, in_state[bstart], reach_in[bstart], &all_pfx_defs, &non_elidable_defs, &fn_ctx);

    if (bw.has_unresolved_exit) {
      for (size_t k = 0; k < 3; ++k) {
        for (uint64_t d : out.taken[k]) non_elidable_defs.insert(d);
        for (uint64_t d : out.fallthrough[k]) non_elidable_defs.insert(d);
      }
    }
    for (const auto& edge : bw.edges) {
      if (bmap.find(edge.target) == bmap.end()) {
        const DefSets& edge_defs = (edge.type == FalseBranch) ? out.fallthrough : out.taken;
        for (size_t k = 0; k < 3; ++k) {
          for (uint64_t d : edge_defs[k]) non_elidable_defs.insert(d);
        }
      }
    }
  }

  for (uint64_t def : all_pfx_defs) {
    if (non_elidable_defs.find(def) == non_elidable_defs.end()) {
      fn_ctx.elided_prefixes.insert(def);
    }
  }

  // Pass 4: Forward dirty-register propagation for runtime SPFX/TPFX/DPFX clearing!
  // Any non-elided vpfx* or mtvc/vmtvc write (or unreachable seed) leaves vfpu_ctrl(0..2) non-default at runtime;
  // every reachable Consumes site must reset any dirty channel even when the consumer itself folds a known static prefix.
  std::unordered_map<uint64_t, DirtyFlags> dirty_in;
  std::unordered_map<uint64_t, BlockOutDirty> dirty_out;
  for (uint64_t bstart : order) {
    dirty_in[bstart] = unreachable_seeds.count(bstart) ? DirtyFlags{true, true, true} : DirtyFlags{false, false, false};
    if (in_queue.insert(bstart).second) worklist.push_back(bstart);
  }
  while (!worklist.empty()) {
    const uint64_t bstart = worklist.front();
    worklist.pop_front();
    in_queue.erase(bstart);

    const BlockWords& bw = bmap[bstart];
    const BlockOutDirty out = simulate_block_dirty(bw, dirty_in[bstart], fn_ctx.elided_prefixes, nullptr);
    auto oit = dirty_out.find(bstart);
    if (oit != dirty_out.end() && oit->second == out) continue;
    dirty_out[bstart] = out;

    for (const auto& edge : bw.edges) {
      if (bmap.find(edge.target) == bmap.end()) continue;
      const DirtyFlags& edge_dirty = (edge.type == FalseBranch) ? out.fallthrough : out.taken;
      if (merge_dirty_flags(dirty_in[edge.target], edge_dirty) && in_queue.insert(edge.target).second) {
        worklist.push_back(edge.target);
      }
    }
  }
  for (uint64_t bstart : order) {
    simulate_block_dirty(bmap[bstart], dirty_in[bstart], fn_ctx.elided_prefixes, &fn_ctx);
  }
}

}  // namespace ps2psp::mips
