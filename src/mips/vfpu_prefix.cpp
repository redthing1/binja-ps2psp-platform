#include <deque>
#include <unordered_map>
#include <unordered_set>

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

// Track whether a scalar MIPS instruction writes a specific GPR (for safe lvl.q/lvr.q window fusion).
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
    case MipsOp::Nop:
    case MipsOp::Sb: case MipsOp::Sh: case MipsOp::Sw: case MipsOp::Swl: case MipsOp::Swr:
    case MipsOp::Swc1: case MipsOp::Cache: case MipsOp::Pref: case MipsOp::Sync: case MipsOp::Synci:
    case MipsOp::Mthi: case MipsOp::Mtlo: case MipsOp::Mult: case MipsOp::Multu: case MipsOp::Div: case MipsOp::Divu:
    case MipsOp::Madd: case MipsOp::Maddu: case MipsOp::Msub: case MipsOp::Msubu:
    case MipsOp::Mtc0: case MipsOp::Ctc0: case MipsOp::Mtc1: case MipsOp::Ctc1: case MipsOp::Mtic:
    case MipsOp::Beq: case MipsOp::Bne: case MipsOp::Blez: case MipsOp::Bgtz: case MipsOp::Bltz: case MipsOp::Bgez:
    case MipsOp::Beql: case MipsOp::Bnel: case MipsOp::Blezl: case MipsOp::Bgtzl: case MipsOp::Bltzl: case MipsOp::Bgezl:
    case MipsOp::Bc1f: case MipsOp::Bc1t: case MipsOp::Bc1fl: case MipsOp::Bc1tl:
    case MipsOp::J: case MipsOp::Jr: case MipsOp::Syscall: case MipsOp::Break:
      return false;
    case MipsOp::Jal: case MipsOp::Bltzal: case MipsOp::Bgezal: case MipsOp::Bltzall: case MipsOp::Bgezall:
      return gpr == REG_RA;
    case MipsOp::Sll: case MipsOp::Srl: case MipsOp::Sra: case MipsOp::Sllv: case MipsOp::Srlv: case MipsOp::Srav:
    case MipsOp::Rotr: case MipsOp::Rotrv: case MipsOp::Jalr: case MipsOp::Movz: case MipsOp::Movn:
    case MipsOp::Mfhi: case MipsOp::Mflo: case MipsOp::Clz: case MipsOp::Clo:
    case MipsOp::Add: case MipsOp::Addu: case MipsOp::Sub: case MipsOp::Subu:
    case MipsOp::And: case MipsOp::Or: case MipsOp::Xor: case MipsOp::Nor:
    case MipsOp::Slt: case MipsOp::Sltu: case MipsOp::Max: case MipsOp::Min:
    case MipsOp::Wsbh: case MipsOp::Wsbw: case MipsOp::Seb: case MipsOp::Seh: case MipsOp::Bitrev:
      return insn.rd == gpr;
    default:
      // I-type ALU, loads, mfc0/mfc1, ext/ins write rt
      return insn.rt == gpr;
  }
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
      // Abort pairing if an intervening instruction clobbers base GPR or overlaps with VFPU ops/branches.
      if (insn_writes_gpr(mins[j], vins[i].gpr)) break;
      if (mins[j].branch_kind != BranchKind::None) break;
      if (is_vfpu[j] && vins[j].op != VfpuOp::Vpfxs && vins[j].op != VfpuOp::Vpfxt && vins[j].op != VfpuOp::Vpfxd &&
          vins[j].op != VfpuOp::LvlQ && vins[j].op != VfpuOp::LvrQ && vins[j].op != VfpuOp::SvlQ &&
          vins[j].op != VfpuOp::SvrQ && vins[j].op != VfpuOp::LvQ && vins[j].op != VfpuOp::SvQ &&
          vins[j].op != VfpuOp::LvS && vins[j].op != VfpuOp::SvS) {
        break;
      }
    }
  }
}

struct BlockWords {
  uint64_t start = 0;
  std::vector<uint32_t> words;
  std::vector<uint64_t> succs;
  bool has_call_or_exit = false;
};

}  // namespace

void analyze_vfpu_prefixes(BinaryView* view, const std::vector<Ref<BasicBlock>>& blocks, MipsFnCtx& fn_ctx) {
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
    const auto edges = blk->GetOutgoingEdges();
    if (edges.empty()) {
      bw.has_call_or_exit = true;
    }
    for (const auto& e : edges) {
      if (e.target) {
        bw.succs.push_back(e.target->GetStart());
      } else {
        bw.has_call_or_exit = true;
      }
    }
    order.push_back(start);
    bmap.emplace(start, std::move(bw));
  }

  if (order.empty()) return;

  // Worklist forward dataflow over (spfx, tpfx, dpfx).
  std::unordered_map<uint64_t, VfpuPrefixState> in_state;
  std::unordered_map<uint64_t, VfpuPrefixState> out_state;
  std::deque<uint64_t> worklist;
  std::unordered_set<uint64_t> in_queue;

  // Seed entry block (first block in list, or lowest address).
  const uint64_t entry = order[0];
  in_state[entry] = VfpuPrefixState{};
  worklist.push_back(entry);
  in_queue.insert(entry);

  while (!worklist.empty()) {
    const uint64_t bstart = worklist.front();
    worklist.pop_front();
    in_queue.erase(bstart);

    auto bit = bmap.find(bstart);
    if (bit == bmap.end()) continue;
    const BlockWords& bw = bit->second;

    VfpuPrefixState st = in_state[bstart];
    for (size_t i = 0; i < bw.words.size(); ++i) {
      const uint64_t addr = bw.start + i * 4;
      const uint32_t w = bw.words[i];
      VfpuDecoded v;
      if (decode_vfpu_detailed(w, addr, v)) {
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
      } else {
        // Scalar MIPS instructions preserve prefixes!
        // Only reset to unknown-safe default across function calls (jal/jalr) whose callee may use VFPU.
        MipsInsn mi;
        if (decode_mips(MipsProfile::Allegrex, w, addr, mi)) {
          if (mi.branch_kind == BranchKind::Call || mi.branch_kind == BranchKind::IndirectCall ||
              mi.branch_kind == BranchKind::ConditionalCall) {
            // Note: delay slot at i+1 executes BEFORE the call; wait until after delay slot!
            if (i + 1 < bw.words.size()) {
              VfpuDecoded dv;
              if (decode_vfpu_detailed(bw.words[i + 1], addr + 4, dv)) {
                if (dv.prefix_behavior == VfpuPrefixBehavior::SetsSpfx) {
                  st.spfx_known = true;
                  st.spfx = dv.uimm;
                } else if (dv.prefix_behavior == VfpuPrefixBehavior::SetsTpfx) {
                  st.tpfx_known = true;
                  st.tpfx = dv.uimm;
                } else if (dv.prefix_behavior == VfpuPrefixBehavior::SetsDpfx) {
                  st.dpfx_known = true;
                  st.dpfx = dv.uimm;
                } else if (dv.prefix_behavior == VfpuPrefixBehavior::Consumes) {
                  st = VfpuPrefixState{};
                }
              }
              ++i;
            }
            // Callee returns with clean default prefixes per PSP ABI.
            st = VfpuPrefixState{};
          }
        }
      }
    }

    auto oit = out_state.find(bstart);
    if (oit != out_state.end() && oit->second == st) continue;
    out_state[bstart] = st;

    for (uint64_t succ : bw.succs) {
      if (bmap.find(succ) == bmap.end()) continue;
      auto sit = in_state.find(succ);
      bool changed = false;
      if (sit == in_state.end()) {
        in_state[succ] = st;
        changed = true;
      } else {
        changed = merge_prefix_state(sit->second, st);
      }
      if (changed && in_queue.insert(succ).second) {
        worklist.push_back(succ);
      }
    }
  }

  // Final pass: record exact prefix states at every Consumes site, and mark vpfxs/vpfxt/vpfxd
  // instructions eligible for elision when their value is consumed locally with static knowledge.
  std::unordered_set<uint64_t> all_pfx_defs;
  std::unordered_set<uint64_t> non_elidable_defs;

  for (uint64_t bstart : order) {
    auto it = in_state.find(bstart);
    if (it == in_state.end()) continue;
    const BlockWords& bw = bmap[bstart];
    VfpuPrefixState st = it->second;

    uint64_t cur_s_def = 0;
    uint64_t cur_t_def = 0;
    uint64_t cur_d_def = 0;

    for (size_t i = 0; i < bw.words.size(); ++i) {
      const uint64_t addr = bw.start + i * 4;
      const uint32_t w = bw.words[i];
      VfpuDecoded v;
      if (decode_vfpu_detailed(w, addr, v)) {
        switch (v.prefix_behavior) {
          case VfpuPrefixBehavior::Preserves:
            break;
          case VfpuPrefixBehavior::SetsSpfx:
            st.spfx_known = true;
            st.spfx = v.uimm;
            cur_s_def = addr;
            all_pfx_defs.insert(addr);
            break;
          case VfpuPrefixBehavior::SetsTpfx:
            st.tpfx_known = true;
            st.tpfx = v.uimm;
            cur_t_def = addr;
            all_pfx_defs.insert(addr);
            break;
          case VfpuPrefixBehavior::SetsDpfx:
            st.dpfx_known = true;
            st.dpfx = v.uimm;
            cur_d_def = addr;
            all_pfx_defs.insert(addr);
            break;
          case VfpuPrefixBehavior::WritesCtrlReg:
            if (v.ctrl == 0) { st.spfx_known = false; cur_s_def = 0; }
            else if (v.ctrl == 1) { st.tpfx_known = false; cur_t_def = 0; }
            else if (v.ctrl == 2) { st.dpfx_known = false; cur_d_def = 0; }
            break;
          case VfpuPrefixBehavior::Consumes:
            if (!st.is_default()) {
              fn_ctx.vfpu_prefixes[addr] = st;
            }
            if (!st.spfx_known && cur_s_def) non_elidable_defs.insert(cur_s_def);
            if (!st.tpfx_known && cur_t_def) non_elidable_defs.insert(cur_t_def);
            if (!st.dpfx_known && cur_d_def) non_elidable_defs.insert(cur_d_def);
            st = VfpuPrefixState{};
            cur_s_def = cur_t_def = cur_d_def = 0;
            break;
        }
      } else {
        MipsInsn mi;
        if (decode_mips(MipsProfile::Allegrex, w, addr, mi) &&
            (mi.branch_kind == BranchKind::Call || mi.branch_kind == BranchKind::IndirectCall ||
             mi.branch_kind == BranchKind::ConditionalCall)) {
          // A prefix active across a function call cannot be elided.
          if (cur_s_def) non_elidable_defs.insert(cur_s_def);
          if (cur_t_def) non_elidable_defs.insert(cur_t_def);
          if (cur_d_def) non_elidable_defs.insert(cur_d_def);
          st = VfpuPrefixState{};
          cur_s_def = cur_t_def = cur_d_def = 0;
        }
      }
    }

    // If a prefix definition is still live leaving a block that exits the function or branches to a block
    // with Unknown incoming prefix, do NOT elide it!
    auto check_live_out = [&](uint64_t def_addr, int which) {
      if (!def_addr) return;
      if (bw.has_call_or_exit) {
        non_elidable_defs.insert(def_addr);
        return;
      }
      for (uint64_t succ : bw.succs) {
        auto sit = in_state.find(succ);
        if (sit == in_state.end()) {
          non_elidable_defs.insert(def_addr);
          return;
        }
        const bool known = (which == 0) ? sit->second.spfx_known
                                        : ((which == 1) ? sit->second.tpfx_known : sit->second.dpfx_known);
        if (!known) {
          non_elidable_defs.insert(def_addr);
          return;
        }
      }
    };
    check_live_out(cur_s_def, 0);
    check_live_out(cur_t_def, 1);
    check_live_out(cur_d_def, 2);
  }

  for (uint64_t def : all_pfx_defs) {
    if (non_elidable_defs.find(def) == non_elidable_defs.end()) {
      fn_ctx.elided_prefixes.insert(def);
    }
  }
}

}  // namespace ps2psp::mips
