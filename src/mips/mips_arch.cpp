#include "mips/mips_arch.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <queue>
#include <set>

#include "analysis/mips_switches.hpp"
#include "lowlevelilinstruction.h"
#include "mips/vfpu_types.hpp"
#include "util.hpp"

using namespace BinaryNinja;

namespace ps2psp::mips {

namespace {

bool insn_reads_gpr(const MipsInsn& insn, uint8_t reg) {
  if (reg == REG_ZERO) return false;
  // Conservative check: either rs or rt matches for scalar/mem instructions.
  return insn.rs == reg || insn.rt == reg;
}

void detect_unaligned_pairs_in_block(MipsProfile profile, uint64_t start, const uint8_t* bytes, size_t len,
                                     MipsFnCtx& fn_ctx) {
  const size_t count = len / 4;
  if (count < 2) return;
  std::vector<MipsInsn> insns(count);
  for (size_t i = 0; i < count; ++i) {
    decode_mips(profile, rd_u32_le(bytes + i * 4), start + i * 4, insns[i]);
  }

  for (size_t i = 0; i < count; ++i) {
    const uint64_t addr_i = start + i * 4;
    if (fn_ctx.fused_skip.count(addr_i)) continue;
    const MipsInsn& a = insns[i];

    // Never fuse across a branch or its delay slot.
    if (a.has_delay_slot) {
      ++i;
      continue;
    }

    MipsOp want_partner = MipsOp::Invalid;
    FusedMemKind kind = FusedMemKind::Load32;
    int32_t expected_delta = 0;  // partner.simm - a.simm
    bool is_store_pair = false;

    switch (a.op) {
      case MipsOp::Lwl:
        want_partner = MipsOp::Lwr;
        kind = FusedMemKind::Load32;
        expected_delta = -3;
        break;
      case MipsOp::Lwr:
        want_partner = MipsOp::Lwl;
        kind = FusedMemKind::Load32;
        expected_delta = +3;
        break;
      case MipsOp::Swl:
        want_partner = MipsOp::Swr;
        kind = FusedMemKind::Store32;
        expected_delta = -3;
        is_store_pair = true;
        break;
      case MipsOp::Swr:
        want_partner = MipsOp::Swl;
        kind = FusedMemKind::Store32;
        expected_delta = +3;
        is_store_pair = true;
        break;
      case MipsOp::Ldl:
        want_partner = MipsOp::Ldr;
        kind = FusedMemKind::Load64;
        expected_delta = -7;
        break;
      case MipsOp::Ldr:
        want_partner = MipsOp::Ldl;
        kind = FusedMemKind::Load64;
        expected_delta = +7;
        break;
      case MipsOp::Sdl:
        want_partner = MipsOp::Sdr;
        kind = FusedMemKind::Store64;
        expected_delta = -7;
        is_store_pair = true;
        break;
      case MipsOp::Sdr:
        want_partner = MipsOp::Sdl;
        kind = FusedMemKind::Store64;
        expected_delta = +7;
        is_store_pair = true;
        break;
      default:
        continue;
    }

    // Reject self-clobbering base loads like `lwl $t0, 3($t0); lwr $t0, 0($t0)`.
    if (!is_store_pair && a.rs == a.rt) continue;

    // Search up to 8 instructions forward inside the same basic block.
    const size_t limit = std::min(count, i + 9);
    for (size_t j = i + 1; j < limit; ++j) {
      const uint64_t addr_j = start + j * 4;
      const MipsInsn& b = insns[j];
      if (b.has_delay_slot || b.branch_kind != BranchKind::None) break;

      if (b.op == want_partner && b.rs == a.rs && b.rt == a.rt && (b.simm - a.simm) == expected_delta) {
        if (!fn_ctx.fused_skip.count(addr_j) && !fn_ctx.fused_pairs.count(addr_j)) {
          FusedMemPair pair;
          pair.kind = kind;
          pair.partner_addr = addr_j;
          pair.base_reg = a.rs;
          pair.data_reg = a.rt;
          pair.base_offset = std::min(a.simm, b.simm);
          fn_ctx.fused_pairs[addr_i] = pair;
          fn_ctx.fused_skip.insert(addr_j);
        }
        break;
      }

      // Check intervening hazards: clobber of base or data reg, or memory aliasing.
      if (mips_writes_gpr(b, a.rs) || mips_writes_gpr(b, a.rt)) break;
      if (!is_store_pair) {
        // Load pair: stop if intervening instruction reads the half-loaded dest reg or writes memory.
        if (insn_reads_gpr(b, a.rt) || mips_is_store(b)) break;
      } else {
        // Store pair: stop if intervening instruction loads or stores memory (potential aliasing).
        if (mips_is_load(b) || mips_is_store(b)) break;
      }
    }
  }
}

// Helper matching Binary Ninja's DefaultLiftFunction for external relocation patching.
void apply_extern_pointer_for_relocation(int64_t operand, LowLevelILFunction& il, size_t start, size_t end,
                                         Ref<Relocation> relocation) {
  ExprId id = static_cast<ExprId>(-1);
  size_t size = 0;
  uint64_t offset = 0;
  const uint64_t reloc_start = relocation->GetAddress();
  const uint64_t reloc_end = reloc_start + relocation->GetInfo().size;

  if (operand == BN_AUTOCOERCE_EXTERN_PTR) {
    bool ambiguous = false;
    for (size_t i = start; i < end && !ambiguous; ++i) {
      auto instr = il.GetInstruction(i);
      if (instr.address < reloc_start || instr.address >= reloc_end) continue;
      instr.VisitExprs([&](const LowLevelILInstruction& expr) {
        if (expr.operation == LLIL_CONST || expr.operation == LLIL_CONST_PTR) {
          if (id != static_cast<ExprId>(-1)) {
            ambiguous = true;
            return false;
          }
          id = expr.exprIndex;
          size = expr.size;
          offset = expr.GetConstant();
        }
        return true;
      });
    }
    if (ambiguous) return;
  } else {
    for (size_t i = start; i < end; ++i) {
      auto instr = il.GetInstruction(i);
      if (instr.address < reloc_start || instr.address >= reloc_end) continue;
      instr.VisitExprs([&](const LowLevelILInstruction& expr) {
        if ((expr.operation == LLIL_CONST || expr.operation == LLIL_CONST_PTR) &&
            expr.sourceOperand == static_cast<uint32_t>(operand)) {
          id = expr.exprIndex;
          size = expr.size;
          offset = expr.GetConstant();
          return false;
        }
        return true;
      });
      if (id != static_cast<ExprId>(-1)) break;
    }
  }
  if (id == static_cast<ExprId>(-1)) return;
  offset = offset - relocation->GetTarget();
  il.ReplaceExpr(id, il.ExternPointer(size, relocation->GetTarget(), offset));
}

bool get_next_function_after(BinaryView* data, Platform* platform, uint64_t addr, Ref<Function>& out) {
  const uint64_t nextAddr = data->GetNextFunctionStartAfterAddress(addr);
  if (!nextAddr) {
    out = nullptr;
    return false;
  }
  out = data->GetAnalysisFunction(platform, nextAddr);
  if (!out) {
    auto funcs = data->GetAnalysisFunctionsForAddress(nextAddr);
    if (!funcs.empty()) out = funcs[0];
  }
  return out != nullptr;
}

std::optional<uint32_t> query_view_gp(BinaryView* view) {
  if (!view) return std::nullopt;
  if (auto md = view->QueryMetadata("ps2psp.gp"); md && md->IsUnsignedInteger()) {
    return static_cast<uint32_t>(md->GetUnsignedInteger());
  }
  return std::nullopt;
}

std::unique_ptr<MipsFnCtx> build_mips_fn_context(
    MipsProfile profile, BinaryView* view, Platform* platform, const std::vector<Ref<BasicBlock>>& blocks,
    uint64_t entry_addr, LifterInstructionData* instr_data,
    std::unordered_map<uint64_t, MipsSwitchMatch>* precomputed_switches = nullptr) {
  auto ctx = std::make_unique<MipsFnCtx>();
  for (const auto& blk : blocks) {
    if (!blk || blk->GetEnd() <= blk->GetStart()) continue;
    const uint64_t start = blk->GetStart();
    const size_t len = static_cast<size_t>(blk->GetEnd() - start);
    std::span<const uint8_t> span;
    if (instr_data) span = instr_data->Get(blk, start);
    if (span.size() >= len) {
      detect_unaligned_pairs_in_block(profile, start, span.data(), len, *ctx);
    } else if (view) {
      DataBuffer buf = view->ReadBuffer(start, len);
      if (buf.GetLength() >= len) {
        detect_unaligned_pairs_in_block(profile, start, static_cast<const uint8_t*>(buf.GetData()), len, *ctx);
      }
    }
  }
  if (profile == MipsProfile::Allegrex) {
    analyze_vfpu_prefixes(view, blocks, entry_addr, *ctx);
  }
  if (precomputed_switches) {
    ctx->switches_by_jr = std::move(*precomputed_switches);
  } else if (view && platform) {
    // Lazily reconstruct writable-section switches on .bndb reopen without reanalysis.
    std::optional<uint32_t> gp_val;
    bool gp_queried = false;
    for (const auto& blk : blocks) {
      if (!blk || blk->GetEnd() < blk->GetStart() + 8) continue;
      const auto out = blk->GetOutgoingEdges();
      if (out.size() < 2) continue;
      bool has_indirect = false;
      for (const auto& e : out) {
        if (e.type == IndirectBranch) {
          has_indirect = true;
          break;
        }
      }
      if (!has_indirect) continue;
      if (!gp_queried) {
        gp_queried = true;
        gp_val = query_view_gp(view);
      }
      std::vector<Ref<BasicBlock>> preds;
      for (const auto& e : blk->GetIncomingEdges()) {
        if (e.target) preds.push_back(e.target);
      }
      if (auto sw =
              ps2psp::analysis::match_mips_switch_in_block(view, platform, entry_addr, profile, blk, preds, gp_val)) {
        ctx->switches_by_jr.emplace(sw->jr_addr, std::move(*sw));
      }
    }
  }
  return ctx;
}

}  // namespace

MipsArchitecture::MipsArchitecture(MipsProfile profile)
    : ArchitectureWithFunctionContext<MipsFnCtx>(arch_name_for_profile(profile)), m_profile(profile) {}

std::vector<uint32_t> MipsArchitecture::GetGlobalRegisters() {
  if (m_profile == MipsProfile::Allegrex) {
    return {REG_GP, REG_K1};
  }
  return {REG_GP};
}

std::vector<uint32_t> MipsArchitecture::GetSystemRegisters() {
  std::vector<uint32_t> regs;
  if (m_profile == MipsProfile::R5900) {
    regs.push_back(REG_FCR0);
    regs.push_back(REG_FCR31);
    for (uint32_t c = REG_VSTATUS; c <= REG_VCMSAR1; ++c) regs.push_back(c);
  } else if (m_profile == MipsProfile::Allegrex) {
    regs.push_back(REG_FCR0);
    regs.push_back(REG_FCR31);
    for (uint32_t c = REG_VFPU_CTRL_BASE; c <= REG_VFPU_CTRL_LAST; ++c) regs.push_back(c);
  }
  return regs;
}

std::vector<uint32_t> MipsArchitecture::GetFullWidthRegisters() {
  std::vector<uint32_t> regs;
  regs.reserve(360);
  for (uint32_t r = 0; r < 32; ++r) regs.push_back(r);
  regs.push_back(REG_LO);
  regs.push_back(REG_HI);
  if (m_profile == MipsProfile::R5900) {
    regs.push_back(REG_LO1);
    regs.push_back(REG_HI1);
    regs.push_back(REG_SA);
    regs.push_back(REG_SYSCALL_NUM);
    regs.push_back(REG_FACC);
    for (uint32_t f = REG_F0; f <= REG_F31; ++f) regs.push_back(f);
    regs.push_back(REG_FCR0);
    regs.push_back(REG_FCR31);
    for (uint32_t r = REG_GPR_HI_BASE; r <= REG_GPR_HI_LAST; ++r) regs.push_back(r);
    for (uint32_t v = REG_VF_BASE; v <= REG_VF_LAST; ++v) regs.push_back(v);
    for (uint32_t a = REG_VACC_BASE; a <= REG_VACC_LAST; ++a) regs.push_back(a);
    for (uint32_t i = REG_VI_BASE; i <= REG_VI_LAST; ++i) regs.push_back(i);
    for (uint32_t c = REG_VSTATUS; c <= REG_VCMSAR1; ++c) regs.push_back(c);
  } else if (m_profile == MipsProfile::Allegrex) {
    regs.push_back(REG_SYSCALL_NUM);
    for (uint32_t f = REG_F0; f <= REG_F31; ++f) regs.push_back(f);
    regs.push_back(REG_FCR0);
    regs.push_back(REG_FCR31);
    for (uint32_t v = REG_VFPU_BASE; v <= REG_VFPU_LAST; ++v) regs.push_back(v);
    for (uint32_t c = REG_VFPU_CTRL_BASE; c <= REG_VFPU_CTRL_LAST; ++c) regs.push_back(c);
  }
  return regs;
}

std::vector<uint32_t> MipsArchitecture::GetAllRegisters() { return GetFullWidthRegisters(); }

BNRegisterInfo MipsArchitecture::GetRegisterInfo(uint32_t reg) {
  const size_t w = gpr_width(m_profile);
  if (reg < 32 || reg == REG_LO || reg == REG_HI) {
    return {reg, 0, w, NoExtend};
  }
  if (reg == REG_LO1 || reg == REG_HI1 || (reg >= REG_GPR_HI_BASE && reg <= REG_GPR_HI_LAST)) {
    return {reg, 0, 8, NoExtend};
  }
  return {reg, 0, 4, NoExtend};
}

std::string MipsArchitecture::GetRegisterName(uint32_t reg) {
  if (reg < 32) return gpr_name(reg);
  switch (reg) {
    case REG_LO:
      return "$lo";
    case REG_HI:
      return "$hi";
    case REG_LO1:
      return "$lo1";
    case REG_HI1:
      return "$hi1";
    case REG_SA:
      return "$sa";
    case REG_SYSCALL_NUM:
      return "syscall_num";
    case REG_FACC:
      return "$facc";
    case REG_FCR0:
      return "$fcr0";
    case REG_FCR31:
      return "$fcr31";
    case REG_VSTATUS:
      return "$vstatus";
    case REG_VMAC:
      return "$vmac";
    case REG_VCLIP:
      return "$vclip";
    case REG_VR:
      return "$vr";
    case REG_V_I:
      return "$vi_imm";
    case REG_VQ:
      return "$vq";
    case REG_VTPC:
      return "$vtpc";
    case REG_VCMSAR0:
      return "$vcmsar0";
    case REG_VFBRST:
      return "$vfbrst";
    case REG_VVPU_STAT:
      return "$vvpu_stat";
    case REG_VCMSAR1:
      return "$vcmsar1";
    default:
      break;
  }
  if (reg >= REG_F0 && reg <= REG_F31) {
    return "$f" + std::to_string(reg - REG_F0);
  }
  if (reg >= REG_GPR_HI_BASE && reg <= REG_GPR_HI_LAST) {
    return std::string(gpr_name(reg - REG_GPR_HI_BASE + 1)) + "_hi";
  }
  if (reg >= REG_VF_BASE && reg <= REG_VF_LAST) {
    static constexpr char kLane[4] = {'x', 'y', 'z', 'w'};
    uint32_t idx = reg - REG_VF_BASE;
    return "$vf" + std::to_string(idx / 4) + "." + kLane[idx % 4];
  }
  if (reg >= REG_VACC_BASE && reg <= REG_VACC_LAST) {
    static constexpr char kLane[4] = {'x', 'y', 'z', 'w'};
    return std::string("$vacc.") + kLane[reg - REG_VACC_BASE];
  }
  if (reg >= REG_VI_BASE && reg <= REG_VI_LAST) {
    return "$vi" + std::to_string(reg - REG_VI_BASE);
  }
  if (reg >= REG_VFPU_BASE && reg <= REG_VFPU_LAST) {
    uint32_t idx = reg - REG_VFPU_BASE;
    uint32_t m = idx / 16;
    uint32_t c = (idx / 4) & 3;
    uint32_t r = idx & 3;
    return "s" + std::to_string(m) + std::to_string(c) + std::to_string(r);
  }
  if (reg >= REG_VFPU_CTRL_BASE && reg <= REG_VFPU_CTRL_LAST) {
    static constexpr const char* kCtrl[16] = {
        "vfpu_spfx", "vfpu_tpfx", "vfpu_dpfx", "vfpu_cc",   "vfpu_inf4", "vfpu_rsv5", "vfpu_rsv6", "vfpu_rev",
        "vfpu_rcx0", "vfpu_rcx1", "vfpu_rcx2", "vfpu_rcx3", "vfpu_rcx4", "vfpu_rcx5", "vfpu_rcx6", "vfpu_rcx7",
    };
    return kCtrl[reg - REG_VFPU_CTRL_BASE];
  }
  return "";
}

std::vector<uint32_t> MipsArchitecture::GetAllFlags() {
  if (m_profile == MipsProfile::R3000A) return {FLAG_CP0_COND};
  if (m_profile == MipsProfile::R5900) return {FLAG_FCC0, FLAG_CP0_COND, FLAG_CP2_COND};
  return {FLAG_FCC0, FLAG_VFPU_CC0, FLAG_VFPU_CC1, FLAG_VFPU_CC2, FLAG_VFPU_CC3, FLAG_VFPU_CC4, FLAG_VFPU_CC5};
}

std::string MipsArchitecture::GetFlagName(uint32_t flag) {
  switch (flag) {
    case FLAG_FCC0:
      return "fcc0";
    case FLAG_CP0_COND:
      return "cp0_cond";
    case FLAG_CP2_COND:
      return "cp2_cond";
    case FLAG_VFPU_CC0:
      return "vfpu_cc0";
    case FLAG_VFPU_CC1:
      return "vfpu_cc1";
    case FLAG_VFPU_CC2:
      return "vfpu_cc2";
    case FLAG_VFPU_CC3:
      return "vfpu_cc3";
    case FLAG_VFPU_CC4:
      return "vfpu_cc4";
    case FLAG_VFPU_CC5:
      return "vfpu_cc5";
    default:
      return "";
  }
}

BNFlagRole MipsArchitecture::GetFlagRole(uint32_t, uint32_t) { return SpecialFlagRole; }

std::vector<uint32_t> MipsArchitecture::GetAllIntrinsics() {
  std::vector<uint32_t> ids;
  ids.reserve(INTRIN_COUNT);
  for (uint32_t i = 0; i < INTRIN_COUNT; ++i) {
    if (i >= INTRIN_MMI_PLZCW && i <= INTRIN_VU0_FTOI && m_profile != MipsProfile::R5900) continue;
    if (i >= INTRIN_VU0_VCALLMS && i <= INTRIN_VU0_RXOR && m_profile != MipsProfile::R5900) continue;
    if (i >= INTRIN_VFPU_RCP && i <= INTRIN_VFPU_APPLY_D_PFX && m_profile != MipsProfile::Allegrex) continue;
    if (i >= INTRIN_VFPU_RNDS && i <= INTRIN_VFPU_MTVC && m_profile != MipsProfile::Allegrex) continue;
    if (i >= INTRIN_CLZ && i <= INTRIN_BITREV && m_profile != MipsProfile::Allegrex) continue;
    if (i >= INTRIN_FPU_ROUND_W_S && i <= INTRIN_FPU_MIN_S && m_profile == MipsProfile::R3000A) continue;
    ids.push_back(i);
  }
  return ids;
}

std::string MipsArchitecture::GetIntrinsicName(uint32_t id) {
  switch (id) {
    case INTRIN_CLZ:
      return "__clz";
    case INTRIN_CLO:
      return "__clo";
    case INTRIN_WSBH:
      return "__wsbh";
    case INTRIN_WSBW:
      return "__bswap32";
    case INTRIN_BITREV:
      return "__bitrev32";
    case INTRIN_FPU_ROUND_W_S:
      return "__round_w_s";
    case INTRIN_FPU_CEIL_W_S:
      return "__ceil_w_s";
    case INTRIN_FPU_FLOOR_W_S:
      return "__floor_w_s";
    case INTRIN_FPU_MAX_S:
      return "__fmax_s";
    case INTRIN_FPU_MIN_S:
      return "__fmin_s";

    case INTRIN_MMI_PLZCW:
      return "__mmi_plzcw";
    case INTRIN_MMI_PADDB:
      return "__mmi_paddb";
    case INTRIN_MMI_PADDH:
      return "__mmi_paddh";
    case INTRIN_MMI_PADDW:
      return "__mmi_paddw";
    case INTRIN_MMI_PADDSB:
      return "__mmi_paddsb";
    case INTRIN_MMI_PADDSH:
      return "__mmi_paddsh";
    case INTRIN_MMI_PADDSW:
      return "__mmi_paddsw";
    case INTRIN_MMI_PADDUB:
      return "__mmi_paddub";
    case INTRIN_MMI_PADDUH:
      return "__mmi_padduh";
    case INTRIN_MMI_PADDUW:
      return "__mmi_padduw";
    case INTRIN_MMI_PSUBB:
      return "__mmi_psubb";
    case INTRIN_MMI_PSUBH:
      return "__mmi_psubh";
    case INTRIN_MMI_PSUBW:
      return "__mmi_psubw";
    case INTRIN_MMI_PSUBSB:
      return "__mmi_psubsb";
    case INTRIN_MMI_PSUBSH:
      return "__mmi_psubsh";
    case INTRIN_MMI_PSUBSW:
      return "__mmi_psubsw";
    case INTRIN_MMI_PSUBUB:
      return "__mmi_psubub";
    case INTRIN_MMI_PSUBUH:
      return "__mmi_psubuh";
    case INTRIN_MMI_PSUBUW:
      return "__mmi_psubuw";
    case INTRIN_MMI_PCGTB:
      return "__mmi_pcgtb";
    case INTRIN_MMI_PCGTH:
      return "__mmi_pcgth";
    case INTRIN_MMI_PCGTW:
      return "__mmi_pcgtw";
    case INTRIN_MMI_PCEQB:
      return "__mmi_pceqb";
    case INTRIN_MMI_PCEQH:
      return "__mmi_pceqh";
    case INTRIN_MMI_PCEQW:
      return "__mmi_pceqw";
    case INTRIN_MMI_PMAXH:
      return "__mmi_pmaxh";
    case INTRIN_MMI_PMAXW:
      return "__mmi_pmaxw";
    case INTRIN_MMI_PMINH:
      return "__mmi_pminh";
    case INTRIN_MMI_PMINW:
      return "__mmi_pminw";
    case INTRIN_MMI_PABSH:
      return "__mmi_pabsh";
    case INTRIN_MMI_PABSW:
      return "__mmi_pabsw";
    case INTRIN_MMI_PADSBH:
      return "__mmi_padsbh";
    case INTRIN_MMI_PEXTLB:
      return "__mmi_pextlb";
    case INTRIN_MMI_PEXTLH:
      return "__mmi_pextlh";
    case INTRIN_MMI_PEXTLW:
      return "__mmi_pextlw";
    case INTRIN_MMI_PEXTUB:
      return "__mmi_pextub";
    case INTRIN_MMI_PEXTUH:
      return "__mmi_pextuh";
    case INTRIN_MMI_PEXTUW:
      return "__mmi_pextuw";
    case INTRIN_MMI_PPACB:
      return "__mmi_ppacb";
    case INTRIN_MMI_PPACH:
      return "__mmi_ppach";
    case INTRIN_MMI_PPACW:
      return "__mmi_ppacw";
    case INTRIN_MMI_PEXT5:
      return "__mmi_pext5";
    case INTRIN_MMI_PPAC5:
      return "__mmi_ppac5";
    case INTRIN_MMI_PINTH:
      return "__mmi_pinth";
    case INTRIN_MMI_PINTEH:
      return "__mmi_pinteh";
    case INTRIN_MMI_PEXEH:
      return "__mmi_pexeh";
    case INTRIN_MMI_PEXEW:
      return "__mmi_pexew";
    case INTRIN_MMI_PEXCH:
      return "__mmi_pexch";
    case INTRIN_MMI_PEXCW:
      return "__mmi_pexcw";
    case INTRIN_MMI_PREVH:
      return "__mmi_prevh";
    case INTRIN_MMI_PROT3W:
      return "__mmi_prot3w";
    case INTRIN_MMI_PCPYH:
      return "__mmi_pcpyh";
    case INTRIN_MMI_PSLLH:
      return "__mmi_psllh";
    case INTRIN_MMI_PSRLH:
      return "__mmi_psrlh";
    case INTRIN_MMI_PSRAH:
      return "__mmi_psrah";
    case INTRIN_MMI_PSLLW:
      return "__mmi_psllw";
    case INTRIN_MMI_PSRLW:
      return "__mmi_psrlw";
    case INTRIN_MMI_PSRAW:
      return "__mmi_psraw";
    case INTRIN_MMI_PSLLVW:
      return "__mmi_psllvw";
    case INTRIN_MMI_PSRLVW:
      return "__mmi_psrlvw";
    case INTRIN_MMI_PSRAVW:
      return "__mmi_psravw";
    case INTRIN_MMI_QFSRV:
      return "__mmi_qfsrv";
    case INTRIN_MMI_PMULTW:
      return "__mmi_pmultw";
    case INTRIN_MMI_PMULTUW:
      return "__mmi_pmultuw";
    case INTRIN_MMI_PMULTH:
      return "__mmi_pmulth";
    case INTRIN_MMI_PMADDW:
      return "__mmi_pmaddw";
    case INTRIN_MMI_PMADDUW:
      return "__mmi_pmadduw";
    case INTRIN_MMI_PMADDH:
      return "__mmi_pmaddh";
    case INTRIN_MMI_PMSUBW:
      return "__mmi_pmsubw";
    case INTRIN_MMI_PMSUBH:
      return "__mmi_pmsubh";
    case INTRIN_MMI_PHMADH:
      return "__mmi_phmadh";
    case INTRIN_MMI_PHMSBH:
      return "__mmi_phmsbh";
    case INTRIN_MMI_PDIVW:
      return "__mmi_pdivw";
    case INTRIN_MMI_PDIVUW:
      return "__mmi_pdivuw";
    case INTRIN_MMI_PDIVBW:
      return "__mmi_pdivbw";
    case INTRIN_MMI_PMFHL:
      return "__mmi_pmfhl";
    case INTRIN_MMI_PMTHL:
      return "__mmi_pmthl";

    case INTRIN_VU0_CLIPW:
      return "__vu0_clipw";
    case INTRIN_VU0_ITOF:
      return "__vu0_itof";
    case INTRIN_VU0_FTOI:
      return "__vu0_ftoi";

    case INTRIN_VFPU_RCP:
      return "__vfpu_rcp";
    case INTRIN_VFPU_RSQ:
      return "__vfpu_rsq";
    case INTRIN_VFPU_SIN:
      return "__vfpu_sin";
    case INTRIN_VFPU_COS:
      return "__vfpu_cos";
    case INTRIN_VFPU_ASIN:
      return "__vfpu_asin";
    case INTRIN_VFPU_EXP2:
      return "__vfpu_exp2";
    case INTRIN_VFPU_LOG2:
      return "__vfpu_log2";
    case INTRIN_VFPU_F2IN:
      return "__vfpu_f2in";
    case INTRIN_VFPU_F2IZ:
      return "__vfpu_f2iz";
    case INTRIN_VFPU_F2IU:
      return "__vfpu_f2iu";
    case INTRIN_VFPU_F2ID:
      return "__vfpu_f2id";
    case INTRIN_VFPU_I2F:
      return "__vfpu_i2f";
    case INTRIN_VFPU_F2H:
      return "__vfpu_f2h";
    case INTRIN_VFPU_H2F:
      return "__vfpu_h2f";
    case INTRIN_VFPU_UC2I:
      return "__vfpu_uc2i";
    case INTRIN_VFPU_C2I:
      return "__vfpu_c2i";
    case INTRIN_VFPU_US2I:
      return "__vfpu_us2i";
    case INTRIN_VFPU_S2I:
      return "__vfpu_s2i";
    case INTRIN_VFPU_I2UC:
      return "__vfpu_i2uc";
    case INTRIN_VFPU_I2C:
      return "__vfpu_i2c";
    case INTRIN_VFPU_I2US:
      return "__vfpu_i2us";
    case INTRIN_VFPU_I2S:
      return "__vfpu_i2s";
    case INTRIN_VFPU_T4444:
      return "__vfpu_t4444";
    case INTRIN_VFPU_T5551:
      return "__vfpu_t5551";
    case INTRIN_VFPU_T5650:
      return "__vfpu_t5650";
    case INTRIN_VFPU_SBN:
      return "__vfpu_sbn";
    case INTRIN_VFPU_WBN:
      return "__vfpu_wbn";
    case INTRIN_VFPU_SBZ:
      return "__vfpu_sbz";
    case INTRIN_VFPU_LGB:
      return "__vfpu_lgb";
    case INTRIN_VFPU_SGN:
      return "__vfpu_sgn";
    case INTRIN_VFPU_SAT0:
      return "__vfpu_sat0";
    case INTRIN_VFPU_SAT1:
      return "__vfpu_sat1";
    case INTRIN_VFPU_APPLY_ST_PFX:
      return "__vfpu_apply_st_pfx";
    case INTRIN_VFPU_APPLY_D_PFX:
      return "__vfpu_apply_d_pfx";

    case INTRIN_MFC0:
      return "__mfc0";
    case INTRIN_MTC0:
      return "__mtc0";
    case INTRIN_CFC0:
      return "__cfc0";
    case INTRIN_CTC0:
      return "__ctc0";
    case INTRIN_MFDR:
      return "__mfdr";
    case INTRIN_MTDR:
      return "__mtdr";
    case INTRIN_EI:
      return "__ei";
    case INTRIN_DI:
      return "__di";
    case INTRIN_MFIC:
      return "__mfic";
    case INTRIN_MTIC:
      return "__mtic";
    case INTRIN_HALT:
      return "__halt";
    case INTRIN_WAIT:
      return "__wait";
    case INTRIN_ERET:
      return "__eret";
    case INTRIN_DERET:
      return "__deret";
    case INTRIN_RFE:
      return "__rfe";
    case INTRIN_IACK:
      return "__iack";
    case INTRIN_TLBR:
      return "__tlbr";
    case INTRIN_TLBWI:
      return "__tlbwi";
    case INTRIN_TLBWR:
      return "__tlbwr";
    case INTRIN_TLBP:
      return "__tlbp";
    case INTRIN_SYNC:
      return "__sync";
    case INTRIN_SYNCI:
      return "__synci";
    case INTRIN_CACHE:
      return "__cache";
    case INTRIN_PREF:
      return "__pref";
    case INTRIN_LL:
      return "__ll";
    case INTRIN_SC:
      return "__sc";
    case INTRIN_RDHWR:
      return "__rdhwr";
    case INTRIN_RDPGPR:
      return "__rdpgpr";
    case INTRIN_WRPGPR:
      return "__wrpgpr";
    case INTRIN_DIS_INT:
      return "__dis_int";
    case INTRIN_ME2C:
      return "__me2c";
    case INTRIN_VU0_VCALLMS:
      return "__vcallms";
    case INTRIN_VU0_VCALLMSR:
      return "__vcallmsr";
    case INTRIN_VU0_VWAITQ:
      return "__vwaitq";
    case INTRIN_VU0_RNEXT:
      return "__vrnext";
    case INTRIN_VU0_RINIT:
      return "__vrinit";
    case INTRIN_VU0_RXOR:
      return "__vrxor";
    case INTRIN_VFPU_RNDS:
      return "__vfpu_rnds";
    case INTRIN_VFPU_RNDI:
      return "__vfpu_rndi";
    case INTRIN_VFPU_RNDF1:
      return "__vfpu_rndf1";
    case INTRIN_VFPU_RNDF2:
      return "__vfpu_rndf2";
    case INTRIN_VFPU_FLUSH:
      return "__vfpu_flush";
    case INTRIN_VFPU_SYNC:
      return "__vfpu_sync";
    case INTRIN_VFPU_MFVC:
      return "__vfpu_mfvc";
    case INTRIN_VFPU_MTVC:
      return "__vfpu_mtvc";
    default:
      return "";
  }
}

BNIntrinsicClass MipsArchitecture::GetIntrinsicClass(uint32_t id) {
  return (id >= INTRIN_MEMORY_FIRST) ? MemoryIntrinsicClass : GeneralIntrinsicClass;
}

std::vector<NameAndType> MipsArchitecture::GetIntrinsicInputs(uint32_t id) {
  auto u32 = Type::IntegerType(4, false);
  auto s32 = Type::IntegerType(4, true);
  auto u64 = Type::IntegerType(8, false);
  auto u128 = Type::IntegerType(16, false);
  auto f32 = Type::FloatType(4);
  auto ptr = Type::PointerType(4, Type::VoidType());

  switch (id) {
    case INTRIN_CLZ:
    case INTRIN_CLO:
    case INTRIN_WSBH:
    case INTRIN_WSBW:
    case INTRIN_BITREV:
      return {{"val", u32}};
    case INTRIN_FPU_MAX_S:
    case INTRIN_FPU_MIN_S:
      return {{"a", f32}, {"b", f32}};
    case INTRIN_FPU_ROUND_W_S:
    case INTRIN_FPU_CEIL_W_S:
    case INTRIN_FPU_FLOOR_W_S:
      return {{"val", f32}};
    case INTRIN_MMI_PLZCW:
      return {{"val", u64}};
    case INTRIN_MMI_PABSH:
    case INTRIN_MMI_PABSW:
    case INTRIN_MMI_PEXT5:
    case INTRIN_MMI_PPAC5:
    case INTRIN_MMI_PEXEH:
    case INTRIN_MMI_PEXEW:
    case INTRIN_MMI_PEXCH:
    case INTRIN_MMI_PEXCW:
    case INTRIN_MMI_PREVH:
    case INTRIN_MMI_PROT3W:
    case INTRIN_MMI_PCPYH:
      return {{"src", u128}};
    case INTRIN_MMI_PMTHL:
      return {{"src", u128}, {"lo", u128}, {"hi", u128}};
    case INTRIN_MMI_PMADDW:
    case INTRIN_MMI_PMADDUW:
    case INTRIN_MMI_PMADDH:
    case INTRIN_MMI_PMSUBW:
    case INTRIN_MMI_PMSUBH:
      return {{"a", u128}, {"b", u128}, {"lo", u128}, {"hi", u128}};
    case INTRIN_MMI_PSLLH:
    case INTRIN_MMI_PSRLH:
    case INTRIN_MMI_PSRAH:
    case INTRIN_MMI_PSLLW:
    case INTRIN_MMI_PSRLW:
    case INTRIN_MMI_PSRAW:
      return {{"src", u128}, {"sa", u32}};
    case INTRIN_MMI_QFSRV:
      return {{"a", u128}, {"b", u128}, {"sa", u32}};
    case INTRIN_MMI_PMFHL:
      return {{"fmt", u32}, {"lo", u128}, {"hi", u128}};
    case INTRIN_VU0_CLIPW:
      return {{"x", f32}, {"y", f32}, {"z", f32}, {"w", f32}, {"clip", u32}};
    case INTRIN_VU0_ITOF:
      return {{"val", s32}, {"shift", u32}};
    case INTRIN_VU0_FTOI:
      return {{"val", f32}, {"shift", u32}};
    case INTRIN_VFPU_RCP:
    case INTRIN_VFPU_RSQ:
    case INTRIN_VFPU_SIN:
    case INTRIN_VFPU_COS:
    case INTRIN_VFPU_ASIN:
    case INTRIN_VFPU_EXP2:
    case INTRIN_VFPU_LOG2:
    case INTRIN_VFPU_SGN:
    case INTRIN_VFPU_SAT0:
    case INTRIN_VFPU_SAT1:
    case INTRIN_VFPU_SBZ:
    case INTRIN_VFPU_LGB:
      return {{"x", f32}};
    case INTRIN_VFPU_F2IN:
    case INTRIN_VFPU_F2IZ:
    case INTRIN_VFPU_F2IU:
    case INTRIN_VFPU_F2ID:
      return {{"x", f32}, {"scale", u32}};
    case INTRIN_VFPU_I2F:
      return {{"x", s32}, {"scale", u32}};
    case INTRIN_VFPU_F2H:
      return {{"a", f32}, {"b", f32}};
    case INTRIN_VFPU_H2F:
      return {{"packed", u32}};
    case INTRIN_VFPU_UC2I:
    case INTRIN_VFPU_C2I:
    case INTRIN_VFPU_US2I:
    case INTRIN_VFPU_S2I:
      return {{"packed", u32}};
    case INTRIN_VFPU_I2UC:
    case INTRIN_VFPU_I2C:
    case INTRIN_VFPU_T4444:
    case INTRIN_VFPU_T5551:
    case INTRIN_VFPU_T5650:
      return {{"x", u32}, {"y", u32}, {"z", u32}, {"w", u32}};
    case INTRIN_VFPU_I2US:
    case INTRIN_VFPU_I2S:
      return {{"x", u32}, {"y", u32}};
    case INTRIN_VFPU_SBN:
    case INTRIN_VFPU_WBN:
      return {{"x", f32}, {"exp", s32}};
    case INTRIN_VFPU_APPLY_ST_PFX:
      return {{"x", f32}, {"pfx", u32}, {"lane", u32}};
    case INTRIN_VFPU_APPLY_D_PFX:
      return {{"val", f32}, {"old", f32}, {"dpfx", u32}, {"lane", u32}};
    case INTRIN_MFC0:
    case INTRIN_MFDR:
      return {{"reg", u32}, {"sel", u32}};
    case INTRIN_MTC0:
    case INTRIN_MTDR:
      return {{"reg", u32}, {"sel", u32}, {"val", u32}};
    case INTRIN_CFC0:
    case INTRIN_RDHWR:
    case INTRIN_RDPGPR:
    case INTRIN_VFPU_MFVC:
      return {{"reg", u32}};
    case INTRIN_CTC0:
    case INTRIN_WRPGPR:
    case INTRIN_VFPU_MTVC:
      return {{"reg", u32}, {"val", u32}};
    case INTRIN_MTIC:
    case INTRIN_SYNC:
    case INTRIN_ME2C:
    case INTRIN_VU0_VCALLMS:
    case INTRIN_VFPU_RNDS:
      return {{"val", u32}};
    case INTRIN_VU0_RNEXT:
    case INTRIN_VU0_RINIT:
      return {{"r", f32}};
    case INTRIN_VU0_RXOR:
      return {{"r", f32}, {"v", f32}};
    case INTRIN_CACHE:
    case INTRIN_PREF:
      return {{"op", u32}, {"addr", ptr}};
    case INTRIN_LL:
    case INTRIN_SYNCI:
      return {{"addr", ptr}};
    case INTRIN_SC:
      return {{"addr", ptr}, {"val", u32}};
    default:
      if (id >= INTRIN_MMI_PADDB && id <= INTRIN_MMI_PDIVBW) {
        return {{"a", u128}, {"b", u128}};
      }
      return {};
  }
}

std::vector<Confidence<Ref<Type>>> MipsArchitecture::GetIntrinsicOutputs(uint32_t id) {
  auto u32 = Type::IntegerType(4, false);
  auto s32 = Type::IntegerType(4, true);
  auto u64 = Type::IntegerType(8, false);
  auto u128 = Type::IntegerType(16, false);
  auto f32 = Type::FloatType(4);

  switch (id) {
    case INTRIN_CLZ:
    case INTRIN_CLO:
    case INTRIN_WSBH:
    case INTRIN_WSBW:
    case INTRIN_BITREV:
    case INTRIN_MFC0:
    case INTRIN_CFC0:
    case INTRIN_MFDR:
    case INTRIN_MFIC:
    case INTRIN_EI:
    case INTRIN_DI:
    case INTRIN_LL:
    case INTRIN_SC:
    case INTRIN_RDHWR:
    case INTRIN_RDPGPR:
    case INTRIN_VU0_CLIPW:
    case INTRIN_VU0_FTOI:
    case INTRIN_VFPU_F2H:
    case INTRIN_VFPU_I2UC:
    case INTRIN_VFPU_I2C:
    case INTRIN_VFPU_I2US:
    case INTRIN_VFPU_I2S:
    case INTRIN_VFPU_RNDI:
    case INTRIN_VFPU_MFVC:
      return {u32};
    case INTRIN_FPU_ROUND_W_S:
    case INTRIN_FPU_CEIL_W_S:
    case INTRIN_FPU_FLOOR_W_S:
    case INTRIN_VFPU_F2IN:
    case INTRIN_VFPU_F2IZ:
    case INTRIN_VFPU_F2IU:
    case INTRIN_VFPU_F2ID:
      return {s32};
    case INTRIN_FPU_MAX_S:
    case INTRIN_FPU_MIN_S:
    case INTRIN_VU0_ITOF:
    case INTRIN_VU0_RNEXT:
    case INTRIN_VU0_RINIT:
    case INTRIN_VU0_RXOR:
    case INTRIN_VFPU_RCP:
    case INTRIN_VFPU_RSQ:
    case INTRIN_VFPU_SIN:
    case INTRIN_VFPU_COS:
    case INTRIN_VFPU_ASIN:
    case INTRIN_VFPU_EXP2:
    case INTRIN_VFPU_LOG2:
    case INTRIN_VFPU_I2F:
    case INTRIN_VFPU_SBN:
    case INTRIN_VFPU_WBN:
    case INTRIN_VFPU_SBZ:
    case INTRIN_VFPU_LGB:
    case INTRIN_VFPU_SGN:
    case INTRIN_VFPU_SAT0:
    case INTRIN_VFPU_SAT1:
    case INTRIN_VFPU_APPLY_ST_PFX:
    case INTRIN_VFPU_APPLY_D_PFX:
    case INTRIN_VFPU_RNDF1:
    case INTRIN_VFPU_RNDF2:
      return {f32};
    case INTRIN_VFPU_H2F:
      return {f32, f32};
    case INTRIN_VFPU_UC2I:
    case INTRIN_VFPU_C2I:
      return {u32, u32, u32, u32};
    case INTRIN_VFPU_US2I:
    case INTRIN_VFPU_S2I:
    case INTRIN_VFPU_T4444:
    case INTRIN_VFPU_T5551:
    case INTRIN_VFPU_T5650:
      return {u32, u32};
    case INTRIN_MMI_PLZCW:
      return {u64};
    case INTRIN_MMI_PMTHL:
      return {u128, u128};
    case INTRIN_MMI_PDIVW:
    case INTRIN_MMI_PDIVUW:
    case INTRIN_MMI_PDIVBW:
      return {u128, u128};
    case INTRIN_MMI_PMULTW:
    case INTRIN_MMI_PMULTUW:
    case INTRIN_MMI_PMULTH:
    case INTRIN_MMI_PMADDW:
    case INTRIN_MMI_PMADDUW:
    case INTRIN_MMI_PMADDH:
    case INTRIN_MMI_PMSUBW:
    case INTRIN_MMI_PMSUBH:
    case INTRIN_MMI_PHMADH:
    case INTRIN_MMI_PHMSBH:
      return {u128, u128, u128};
    default:
      if (id >= INTRIN_MMI_PADDB && id <= INTRIN_MMI_PMFHL) {
        return {u128};
      }
      return {};
  }
}

bool MipsArchitecture::GetInstructionInfo(const uint8_t* data, uint64_t addr, size_t maxLen, InstructionInfo& result) {
  if (maxLen < 4 || (addr & 3u) != 0) return false;
  MipsInsn insn;
  if (!decode_mips(m_profile, rd_u32_le(data), addr, insn)) return false;

  result.length = 4;

  switch (insn.branch_kind) {
    case BranchKind::Unconditional:
      result.AddBranch(UnconditionalBranch, insn.target);
      break;
    case BranchKind::Conditional:
      result.AddBranch(TrueBranch, insn.target);
      result.AddBranch(FalseBranch, addr + 8);
      break;
    case BranchKind::Call:
    case BranchKind::ConditionalCall: {
      const bool never_taken_link = (insn.op == MipsOp::Bltzal || insn.op == MipsOp::Bltzall) && insn.rs == REG_ZERO;
      const bool pic_get_pc = (insn.target == addr + 8);
      if (!never_taken_link && !pic_get_pc) {
        result.AddBranch(CallDestination, insn.target);
      }
      break;
    }
    case BranchKind::Return:
      result.AddBranch(FunctionReturn);
      break;
    case BranchKind::IndirectJump:
    case BranchKind::IndirectCall:
      result.AddBranch(IndirectBranch);
      break;
    case BranchKind::Syscall:
      result.AddBranch(SystemCall);
      break;
    case BranchKind::Trap:
      result.AddBranch(ExceptionBranch);
      break;
    case BranchKind::None:
      if (insn.op == MipsOp::Eret || insn.op == MipsOp::Deret) {
        result.AddBranch(FunctionReturn);
      }
      break;
  }
  result.delaySlots = insn.has_delay_slot ? 1 : 0;
  return true;
}

bool MipsArchitecture::GetInstructionText(const uint8_t* data, uint64_t addr, size_t& len,
                                          std::vector<InstructionTextToken>& result) {
  return GetInstructionTextWithContext(data, addr, len, nullptr, result);
}

bool MipsArchitecture::GetInstructionTextWithContext(const uint8_t* data, uint64_t addr, size_t& len,
                                                     MipsFnCtx* context, std::vector<InstructionTextToken>& result) {
  if (len < 4 || (addr & 3u) != 0) return false;
  MipsInsn insn;
  if (!decode_mips(m_profile, rd_u32_le(data), addr, insn)) return false;
  len = 4;
  format_mips_insn(m_profile, insn, addr, context, result);
  return true;
}

bool MipsArchitecture::GetInstructionLowLevelIL(const uint8_t* data, uint64_t addr, size_t& len,
                                                LowLevelILFunction& il) {
  if (len < 4 || (addr & 3u) != 0) return false;
  MipsInsn insn;
  if (!decode_mips(m_profile, rd_u32_le(data), addr, insn)) return false;
  len = 4;
  LiftContext ctx{m_profile, nullptr};
  return lift_mips_insn(ctx, insn, addr, il);
}

void MipsArchitecture::AnalyzeBasicBlocks(Function* function, BasicBlockAnalysisContext& context) {
  auto data = function->GetView();
  std::queue<ArchAndAddr> blocksToProcess;
  std::map<ArchAndAddr, Ref<BasicBlock>> instrBlocks;
  std::set<ArchAndAddr> seenBlocks;
  std::vector<Ref<BasicBlock>> allBlocks;

  const bool guidedAnalysisMode = context.GetGuidedAnalysisMode();
  const bool triggerGuidedOnInvalid = context.GetTriggerGuidedOnInvalidInstruction();
  const bool translateTailCalls = context.GetTranslateTailCalls();
  const bool disallowBranchToString = context.GetDisallowBranchToString();

  auto& indirectBranches = context.GetIndirectBranches();
  auto& indirectNoReturnCalls = context.GetIndirectNoReturnCalls();
  auto& contextualReturns = context.GetContextualReturns();
  auto& directRefs = context.GetDirectCodeReferences();
  auto& directNoReturnCalls = context.GetDirectNoReturnCalls();
  auto& haltedAddresses = context.GetHaltedDisassemblyAddresses();
  auto& inlinedUnresolved = context.GetInlinedUnresolvedIndirectBranches();

  Ref<LifterInstructionData> instrData = context.GetLifterInstructionData();

  bool hasInvalidInstructions = false;
  std::set<ArchAndAddr> guidedTargets;
  std::set<ArchAndAddr> guidedSources;
  for (const auto& b : function->GetGuidedSourceBlocks()) guidedSources.insert(b);

  BNStringReference strRef;
  auto str_exceeds = [](const BNStringReference& s) {
    size_t lim = 8;
    if (s.type == Utf16String)
      lim *= 2;
    else if (s.type == Utf32String)
      lim *= 4;
    return s.length >= lim;
  };

  Ref<Platform> funcPlatform = function->GetPlatform();
  const uint64_t start = function->GetStart();
  blocksToProcess.emplace(funcPlatform->GetArchitecture(), start);
  seenBlocks.emplace(funcPlatform->GetArchitecture(), start);

  const bool validateExecutable = data->IsOffsetExecutable(start);
  bool fastValidate = false;
  uint64_t fastStart = UINT64_MAX;
  uint64_t fastEnd = 0;
  if (validateExecutable) {
    for (auto& sec : data->GetSectionsAt(start)) {
      if (sec->GetSemantics() == ReadOnlyDataSectionSemantics || sec->GetSemantics() == ReadWriteDataSectionSemantics) {
        continue;
      }
      if (!data->IsOffsetBackedByFile(sec->GetStart()) || !data->IsOffsetExecutable(sec->GetStart())) continue;
      fastStart = std::min(fastStart, sec->GetStart());
      if (fastEnd < sec->GetEnd() - 1) {
        fastEnd = sec->GetEnd() - 1;
        if (auto seg = data->GetSegmentAt(fastEnd)) {
          fastEnd = std::min(fastEnd, seg->GetDataEnd() - 1);
        }
      }
      fastValidate = true;
      break;
    }
  }

  uint64_t totalSize = 0;
  uint64_t maxSize = context.GetMaxFunctionSize();
  bool maxSizeReached = false;
  std::optional<uint32_t> gpVal;
  bool gpQueried = false;
  std::unordered_map<uint64_t, MipsSwitchMatch> recoveredSwitches;

  while (!blocksToProcess.empty()) {
    if (data->AnalysisIsAborted()) return;
    ArchAndAddr loc = blocksToProcess.front();
    ArchAndAddr groupStart = loc;
    blocksToProcess.pop();

    const bool isGuidedSource = guidedSources.count(loc) != 0;
    Ref<BasicBlock> block = context.CreateBasicBlock(loc.arch, loc.address);

    Ref<Function> nextFunc;
    bool hasNextFunc = get_next_function_after(data, funcPlatform, loc.address, nextFunc);
    uint64_t nextFuncAddr = (hasNextFunc && nextFunc) ? nextFunc->GetStart() : 0;
    std::set<Ref<Function>> calledFunctions;

    uint8_t delaySlotCount = 0;
    bool delayEndsBlock = false;

    while (true) {
      if (data->AnalysisIsAborted()) return;

      if (!delaySlotCount) {
        auto it = instrBlocks.find(loc);
        if (it != instrBlocks.end()) {
          Ref<BasicBlock> targetBlk = it->second;
          if (targetBlk->GetStart() == loc.address) {
            block->AddPendingOutgoingEdge(UnconditionalBranch, loc.address, nullptr, block->GetStart() != loc.address);
            break;
          }
          // Split existing basic block cleanly.
          Ref<BasicBlock> splitBlk = context.CreateBasicBlock(loc.arch, loc.address);
          if (instrData) {
            auto tail = instrData->Get(targetBlk, loc.address);
            std::vector<uint8_t> copy(tail.begin(), tail.end());
            instrData->Append(splitBlk, copy);
          }
          splitBlk->SetFallThroughToFunction(targetBlk->IsFallThroughToFunction());
          splitBlk->SetUndeterminedOutgoingEdges(targetBlk->HasUndeterminedOutgoingEdges());
          splitBlk->SetCanExit(targetBlk->CanExit());
          splitBlk->SetEnd(targetBlk->GetEnd());

          targetBlk->SetFallThroughToFunction(false);
          targetBlk->SetUndeterminedOutgoingEdges(false);
          targetBlk->SetCanExit(true);
          targetBlk->SetEnd(loc.address);

          for (uint64_t j = loc.address; j < splitBlk->GetEnd(); j += 4) {
            auto k = instrBlocks.find(ArchAndAddr(loc.arch, j));
            if (k != instrBlocks.end() && k->second == targetBlk) k->second = splitBlk;
          }
          for (auto& e : targetBlk->GetPendingOutgoingEdges()) {
            splitBlk->AddPendingOutgoingEdge(e.type, e.target, e.arch, e.fallThrough);
          }
          targetBlk->ClearPendingOutgoingEdges();
          targetBlk->AddPendingOutgoingEdge(UnconditionalBranch, loc.address, nullptr, true);

          seenBlocks.insert(loc);
          context.AddFunctionBasicBlock(splitBlk);
          allBlocks.push_back(splitBlk);
          block->AddPendingOutgoingEdge(UnconditionalBranch, loc.address);
          break;
        }
      }

      uint8_t opcode[BN_MAX_INSTRUCTION_LENGTH];
      const size_t maxLen = data->Read(opcode, loc.address, loc.arch->GetMaxInstructionLength());
      if (maxLen < 4) {
        loc.address += 4;
        block->SetHasInvalidInstructions(true);
        break;
      }

      InstructionInfo info;
      info.delaySlots = delaySlotCount;
      if (!loc.arch->GetInstructionInfo(opcode, loc.address, maxLen, info) || info.length == 0 ||
          info.length > maxLen) {
        loc.address += 4;
        block->SetHasInvalidInstructions(true);
        break;
      }

      const uint64_t instrEnd = loc.address + info.length - 1;
      const bool slowPath = !fastValidate || instrEnd < fastStart || instrEnd > fastEnd;
      if (slowPath && ((!data->IsOffsetCodeSemantics(instrEnd) && data->IsOffsetCodeSemantics(loc.address)) ||
                       (!data->IsOffsetBackedByFile(instrEnd) && data->IsOffsetBackedByFile(loc.address)))) {
        loc.address += 4;
        block->SetHasInvalidInstructions(true);
        break;
      }

      bool endsBlock = false;
      if (!delaySlotCount) {
        instrBlocks[loc] = block;
        groupStart = loc;

        for (size_t i = 0; i < info.branchCount; ++i) {
          auto handleFallback = [&]() {
            endsBlock = true;
            if (info.branchType[i] == IndirectBranch) {
              Ref<LowLevelILFunction> ilProbe = new LowLevelILFunction(loc.arch, nullptr);
              size_t probeLen = maxLen;
              loc.arch->GetInstructionLowLevelIL(opcode, loc.address, probeLen, *ilProbe);
              for (size_t idx = 0; idx < ilProbe->GetInstructionCount(); ++idx) {
                if ((*ilProbe)[idx].operation == LLIL_CALL) {
                  endsBlock = false;
                  break;
                }
              }
              if (!endsBlock) return;
            }

            auto indIt = indirectBranches.find(loc);
            if (indIt != indirectBranches.end()) {
              for (auto& br : indIt->second) {
                directRefs[br.address].emplace(loc);
                Ref<Platform> tPlat = funcPlatform;
                if (br.arch != function->GetArchitecture()) tPlat = funcPlatform->GetRelatedPlatform(br.arch);
                if (translateTailCalls && data->GetAnalysisFunction(tPlat, br.address)) continue;
                if (isGuidedSource) guidedTargets.insert(br);
                block->AddPendingOutgoingEdge(IndirectBranch, br.address, br.arch);
                if (seenBlocks.count(br) == 0) {
                  blocksToProcess.push(br);
                  seenBlocks.insert(br);
                }
              }
            } else if (info.branchType[i] == ExceptionBranch) {
              block->SetCanExit(false);
            } else if (info.branchType[i] == FunctionReturn && function->CanReturn().GetValue()) {
              if (auto it = contextualReturns.find(loc); it != contextualReturns.end()) {
                endsBlock = it->second;
              }
            } else {
              block->SetUndeterminedOutgoingEdges(true);
            }
          };

          switch (info.branchType[i]) {
            case UnconditionalBranch:
            case TrueBranch:
            case FalseBranch: {
              endsBlock = true;
              const uint64_t tgt = info.branchTarget[i];
              if (data->IsOffsetExternSemantics(tgt)) {
                DataVariable dv;
                if (data->GetDataVariableAtAddress(tgt, dv) && dv.address == tgt && dv.type.GetValue() &&
                    dv.type->GetClass() == FunctionTypeClass) {
                  directRefs[tgt].emplace(loc);
                  if (!dv.type->CanReturn()) {
                    directNoReturnCalls.insert(loc);
                    block->SetCanExit(false);
                  }
                }
                break;
              }
              const bool fp = fastValidate && tgt >= fastStart && tgt <= fastEnd;
              if (fp || (data->IsValidOffset(tgt) && data->IsOffsetBackedByFile(tgt) &&
                         (!validateExecutable || data->IsOffsetExecutable(tgt)))) {
                ArchAndAddr target(info.branchArch[i] ? new CoreArchitecture(info.branchArch[i]) : loc.arch, tgt);
                if (data->ShouldSkipTargetAnalysis(loc, function, instrEnd, target)) break;
                Ref<Platform> tPlat = funcPlatform;
                if (target.arch != funcPlatform->GetArchitecture()) {
                  tPlat = funcPlatform->GetRelatedPlatform(target.arch);
                }
                directRefs[tgt].insert(loc);
                auto otherFunc = function->GetCalleeForAnalysis(tPlat, target.address, true);
                if (translateTailCalls && tPlat && otherFunc && otherFunc->GetStart() != function->GetStart()) {
                  calledFunctions.insert(otherFunc);
                  if (info.branchType[i] == UnconditionalBranch) {
                    if (!otherFunc->CanReturn() && !otherFunc->IsInlinedDuringAnalysis().GetValue()) {
                      directNoReturnCalls.insert(loc);
                      block->SetCanExit(false);
                    }
                    break;
                  }
                } else if (disallowBranchToString && data->GetStringAtAddress(target.address, strRef) &&
                           str_exceeds(strRef)) {
                  break;
                } else {
                  if (isGuidedSource) guidedTargets.insert(target);
                  block->AddPendingOutgoingEdge(info.branchType[i], target.address, target.arch);
                  if (seenBlocks.count(target) == 0) {
                    blocksToProcess.push(target);
                    seenBlocks.insert(target);
                  }
                }
              }
              break;
            }
            case CallDestination: {
              // Conditional calls (bltzal/bgezal/bltzall/bgezall) do NOT kill the not-taken fallthrough path
              // even when their target is noreturn!
              MipsInsn call_insn;
              const bool is_cond_call =
                  (info.length == 4 && decode_mips(m_profile, rd_u32_le(opcode), loc.address, call_insn) &&
                   call_insn.branch_kind == BranchKind::ConditionalCall);
              const uint64_t tgt = info.branchTarget[i];
              if (data->IsOffsetExternSemantics(tgt)) {
                DataVariable dv;
                if (data->GetDataVariableAtAddress(tgt, dv) && dv.address == tgt && dv.type.GetValue() &&
                    dv.type->GetClass() == FunctionTypeClass) {
                  directRefs[tgt].emplace(loc);
                  if (!dv.type->CanReturn()) {
                    directNoReturnCalls.insert(loc);
                    if (!is_cond_call) {
                      endsBlock = true;
                      block->SetCanExit(false);
                    }
                  }
                }
                break;
              }
              const bool fp = fastValidate && tgt >= fastStart && tgt <= fastEnd;
              if (fp || (data->IsValidOffset(tgt) && data->IsOffsetBackedByFile(tgt) &&
                         (!validateExecutable || data->IsOffsetExecutable(tgt)))) {
                ArchAndAddr target(info.branchArch[i] ? new CoreArchitecture(info.branchArch[i]) : loc.arch, tgt);
                if (!fp && !data->IsOffsetCodeSemantics(target.address) && data->IsOffsetCodeSemantics(loc.address)) {
                  break;
                }
                Ref<Platform> tPlat = funcPlatform;
                if (target.arch != tPlat->GetArchitecture()) {
                  tPlat = funcPlatform->GetRelatedPlatform(target.arch);
                  if (!tPlat) tPlat = funcPlatform;
                }
                if (data->ShouldSkipTargetAnalysis(loc, function, instrEnd, target)) break;
                Ref<Function> func = data->AddFunctionForAnalysis(tPlat, target.address, true);
                if (!func) break;
                context.AddTempOutgoingReference(func);
                calledFunctions.emplace(func);
                directRefs[target.address].emplace(loc);
                if (!func->CanReturn()) {
                  if (func->IsInlinedDuringAnalysis().GetValue() && func->HasUnresolvedIndirectBranches()) {
                    auto unres = func->GetUnresolvedIndirectBranches();
                    if (unres.size() == 1) {
                      inlinedUnresolved[loc] = *unres.begin();
                      handleFallback();
                      break;
                    }
                  }
                  directNoReturnCalls.insert(loc);
                  if (!is_cond_call) {
                    endsBlock = true;
                    block->SetCanExit(false);
                  }
                }
              }
              break;
            }
            case SystemCall:
              break;
            default:
              handleFallback();
              break;
          }
        }
      }

      if (indirectNoReturnCalls.count(loc)) {
        endsBlock = true;
        block->SetCanExit(false);
      }

      loc.address += info.length;
      if (instrData) instrData->Append(block, std::span<const uint8_t>(opcode, info.length));

      if (endsBlock && !info.delaySlots && !delaySlotCount) break;

      totalSize += info.length;
      const auto skipOverride = context.GetAnalysisSkipOverride();
      if (skipOverride == NeverSkipFunctionAnalysis) {
        maxSize = 0;
      } else if (!maxSize && skipOverride == AlwaysSkipFunctionAnalysis) {
        maxSize = context.GetMaxFunctionSize();
      }
      if (maxSize && totalSize > maxSize) {
        maxSizeReached = true;
        break;
      }

      if (delaySlotCount) {
        --delaySlotCount;
        if (!delaySlotCount && delayEndsBlock) break;
      } else {
        delaySlotCount = info.delaySlots;
        delayEndsBlock = endsBlock;
      }

      if (block->CanExit() && translateTailCalls && !delaySlotCount && hasNextFunc && loc.address == nextFuncAddr) {
        if (calledFunctions.count(nextFunc) == 0) {
          block->SetFallThroughToFunction(true);
          if (!nextFunc->CanReturn()) {
            directNoReturnCalls.insert(groupStart);
            block->SetCanExit(false);
          }
          break;
        }
        hasNextFunc = get_next_function_after(data, funcPlatform, loc.address, nextFunc);
        nextFuncAddr = (hasNextFunc && nextFunc) ? nextFunc->GetStart() : 0;
      }
    }

    if (loc.address != block->GetStart()) {
      block->SetEnd(loc.address);
      // Recover bounded jump tables residing in writable/merged data sections (e.g. PSP .data).
      if (block->HasUndeterminedOutgoingEdges() && block->GetEnd() >= block->GetStart() + 8) {
        if (!gpQueried) {
          gpQueried = true;
          gpVal = query_view_gp(data);
        }
        std::vector<Ref<BasicBlock>> preds;
        const uint64_t bstart = block->GetStart();
        for (const auto& p : allBlocks) {
          if (!p) continue;
          for (const auto& e : p->GetPendingOutgoingEdges()) {
            if (e.target == bstart) {
              preds.push_back(p);
              break;
            }
          }
        }
        if (auto sw = ps2psp::analysis::match_mips_switch_in_block(data, funcPlatform, start, m_profile, block, preds,
                                                                   gpVal)) {
          block->SetUndeterminedOutgoingEdges(false);
          std::set<uint64_t> uniqTargets;
          for (uint64_t t : sw->targets) {
            if (!uniqTargets.insert(t).second) continue;
            directRefs[t].emplace(ArchAndAddr(this, sw->jr_addr));
            ArchAndAddr dst(this, t);
            if (isGuidedSource) guidedTargets.insert(dst);
            block->AddPendingOutgoingEdge(IndirectBranch, t, this);
            if (seenBlocks.count(dst) == 0) {
              blocksToProcess.push(dst);
              seenBlocks.insert(dst);
            }
          }
          ps2psp::analysis::define_mips_switch_table(data, *sw);
          recoveredSwitches.emplace(sw->jr_addr, std::move(*sw));
        }
      }
      context.AddFunctionBasicBlock(block);
      allBlocks.push_back(block);
    }

    if (maxSizeReached) break;
    if (triggerGuidedOnInvalid && block->HasInvalidInstructions()) hasInvalidInstructions = true;
    if (guidedAnalysisMode || hasInvalidInstructions || !guidedSources.empty()) {
      std::queue<ArchAndAddr> nextQ;
      while (!blocksToProcess.empty()) {
        auto item = blocksToProcess.front();
        blocksToProcess.pop();
        if (guidedTargets.count(item))
          nextQ.emplace(item);
        else
          haltedAddresses.emplace(item);
      }
      blocksToProcess = std::move(nextQ);
    }
  }

  if (maxSizeReached) context.SetMaxSizeReached(true);

  auto fnCtx = build_mips_fn_context(m_profile, data, funcPlatform, allBlocks, function->GetStart(), instrData,
                                     &recoveredSwitches);
  if (auto* raw = fnCtx.release(); !SetFunctionArchContext(context, raw)) {
    delete raw;
  }

  context.Finalize();
}

bool MipsArchitecture::LiftFunction(LowLevelILFunction* function, FunctionLifterContext& context) {
  Ref<BinaryView> data = context.GetView();
  Ref<Platform> platform = context.GetPlatform();
  auto noReturnCalls = context.GetNoReturnCalls();
  auto blocks = context.GetBasicBlocks();
  Ref<LifterInstructionData> lifterData = context.GetLifterInstructionData();
  FastBasicBlockMap<DataBuffer> fallbackBufs(blocks);
  auto contextualReturns = context.GetContextualReturns();
  auto inlinedRemapping = context.GetInlinedRemapping();
  std::optional<std::pair<ArchAndAddr, ArchAndAddr>> indirectSource;
  auto userIndirect = context.GetUserIndirectBranches();
  auto autoIndirect = context.GetAutoIndirectBranches();

  // Lazily rebuild immutable function context if nullptr (e.g. after .bndb reopen without reanalysis).
  std::unique_ptr<MipsFnCtx> rebuiltCtx;
  const MipsFnCtx* fnCtx = GetFunctionArchContext(context);
  if (!fnCtx) {
    uint64_t entryAddr = 0;
    if (function->GetFunction())
      entryAddr = function->GetFunction()->GetStart();
    else if (!blocks.empty())
      entryAddr = blocks[0]->GetStart();
    rebuiltCtx = build_mips_fn_context(m_profile, data, platform, blocks, entryAddr, lifterData);
    fnCtx = rebuiltCtx.get();
  }
  const LiftContext liftCtx{m_profile, fnCtx};
  const size_t regW = gpr_width(m_profile);

  for (auto& blk : blocks) {
    function->SetCurrentSourceBlock(blk);
    auto relocHandler = blk->GetArchitecture()->GetRelocationHandler(data->GetTypeName());
    Ref<Relocation> nextReloc;
    if (relocHandler) nextReloc = data->GetNextRelocation(blk->GetStart());

    context.PrepareBlockTranslation(function, blk->GetArchitecture(), blk->GetStart());
    if (BNLowLevelILLabel* lbl = function->GetLabelForAddress(blk->GetArchitecture(), blk->GetStart())) {
      function->MarkLabel(*lbl);
    }

    const size_t beginCount = function->GetInstructionCount();
    const uint64_t blkStart = blk->GetStart();
    const uint64_t blkEnd = blk->GetEnd();

    // Check if this block terminates in a recovered writable-section MIPS switch jump.
    const MipsSwitchMatch* activeSwitch = nullptr;
    bool switchRewriteIdx = false;
    if (fnCtx && blkEnd >= blkStart + 8) {
      if (auto swIt = fnCtx->switches_by_jr.find(blkEnd - 8); swIt != fnCtx->switches_by_jr.end()) {
        bool allLabels = !swIt->second.targets.empty();
        for (uint64_t t : swIt->second.targets) {
          if (!function->GetLabelForAddress(blk->GetArchitecture(), t)) {
            allLabels = false;
            break;
          }
        }
        if (allLabels) {
          activeSwitch = &swIt->second;
          switchRewriteIdx = activeSwitch->can_rewrite_index &&
                             (!activeSwitch->idx_clobbered_before_jr ||
                              (activeSwitch->sll_addr >= blkStart && activeSwitch->sll_addr < activeSwitch->jr_addr));
        }
      }
    }

    // Ensure contiguous bytes for this block.
    const uint8_t* blkBytes = nullptr;
    size_t blkBytesLen = 0;
    if (lifterData) {
      auto sp = lifterData->Get(blk, blkStart);
      if (sp.size() >= (blkEnd - blkStart)) {
        blkBytes = sp.data();
        blkBytesLen = sp.size();
      }
    }
    if (!blkBytes) {
      DataBuffer& buf = fallbackBufs[blk];
      if (buf.GetLength() == 0) buf = data->ReadBuffer(blkStart, blkEnd - blkStart);
      blkBytes = static_cast<const uint8_t*>(buf.GetData());
      blkBytesLen = buf.GetLength();
    }

    for (uint64_t addr = blkStart; addr < blkEnd;) {
      if (data->AnalysisIsAborted()) return false;

      ArchAndAddr cur(blk->GetArchitecture(), addr);
      function->SetCurrentAddress(blk->GetArchitecture(), addr);
      function->ClearIndirectBranches();

      if (auto it = inlinedRemapping.find(cur); it != inlinedRemapping.end()) {
        indirectSource = *it;
      } else if (auto it2 = userIndirect.find(cur); it2 != userIndirect.end()) {
        function->SetIndirectBranches(std::vector<ArchAndAddr>(it2->second.begin(), it2->second.end()));
      } else if (auto it3 = autoIndirect.find(cur); it3 != autoIndirect.end()) {
        function->SetIndirectBranches(std::vector<ArchAndAddr>(it3->second.begin(), it3->second.end()));
      }

      const size_t off = static_cast<size_t>(addr - blkStart);
      if (!blkBytes || off + 4 > blkBytesLen) {
        function->AddInstruction(function->AddExpr(LLIL_UNDEF, 0, 0));
        break;
      }

      const uint8_t* opcode = blkBytes + off;
      MipsInsn insn;
      if (!decode_mips(m_profile, rd_u32_le(opcode), addr, insn)) {
        function->AddInstruction(function->AddExpr(LLIL_UNDEF, 0, 0));
        break;
      }

      const size_t countBefore = function->GetInstructionCount();
      size_t groupLen = 4;
      bool status = true;

      if (activeSwitch && switchRewriteIdx && addr == activeSwitch->sll_addr && activeSwitch->idx_clobbered_before_jr) {
        ExprId idx4 = (regW == 4) ? function->Register(4, activeSwitch->idx_reg)
                                  : function->LowPart(4, function->Register(8, activeSwitch->idx_reg));
        function->AddInstruction(function->SetRegister(4, kSwitchIdxTemp, idx4));
      } else if (activeSwitch && switchRewriteIdx &&
                 (addr == activeSwitch->addu_addr || addr == activeSwitch->lw_addr) && addr >= blkStart &&
                 addr < activeSwitch->jr_addr) {
        function->AddInstruction(function->Nop());
      } else if (activeSwitch && addr == activeSwitch->jr_addr) {
        MipsInsn delayInsn;
        const MipsInsn* delayPtr = nullptr;
        uint64_t delayAddr = addr + 4;
        if (delayAddr + 4 <= blkEnd && off + 8 <= blkBytesLen) {
          if (!decode_mips(m_profile, rd_u32_le(opcode + 4), delayAddr, delayInsn)) {
            delayInsn.op = MipsOp::Invalid;
          }
          delayPtr = &delayInsn;
          groupLen = 8;
        }
        std::vector<ArchAndAddr> indList;
        std::set<uint64_t> uniqInd;
        for (uint64_t t : activeSwitch->targets) {
          if (uniqInd.insert(t).second) indList.emplace_back(blk->GetArchitecture(), t);
        }
        function->SetIndirectBranches(indList);

        auto emitSwitchDelay = [&]() {
          if (!delayPtr || delayPtr->op == MipsOp::Nop) return;
          safe_set_cur_addr(*function, delayAddr);
          if (delayPtr->op == MipsOp::Invalid) {
            function->AddInstruction(function->Undefined());
          } else {
            lift_mips_insn(liftCtx, *delayPtr, delayAddr, *function);
          }
          safe_set_cur_addr(*function, addr);
        };

        if (switchRewriteIdx) {
          bool useTemp = activeSwitch->idx_clobbered_before_jr;
          if (!useTemp && delayPtr && delayPtr->op != MipsOp::Nop &&
              (delayPtr->op == MipsOp::Invalid || mips_writes_gpr(*delayPtr, activeSwitch->idx_reg))) {
            ExprId idx4 = (regW == 4) ? function->Register(4, activeSwitch->idx_reg)
                                      : function->LowPart(4, function->Register(8, activeSwitch->idx_reg));
            function->AddInstruction(function->SetRegister(4, kSwitchIdxTemp, idx4));
            useTemp = true;
          }
          emitSwitchDelay();
          std::map<uint64_t, BNLowLevelILLabel*> caseLabels;
          for (size_t idx = 0; idx < activeSwitch->targets.size(); ++idx) {
            caseLabels[idx] = function->GetLabelForAddress(blk->GetArchitecture(), activeSwitch->targets[idx]);
          }
          ExprId sel = useTemp ? function->Register(4, kSwitchIdxTemp)
                               : ((regW == 4) ? function->Register(4, activeSwitch->idx_reg)
                                              : function->LowPart(4, function->Register(8, activeSwitch->idx_reg)));
          function->AddInstruction(function->JumpTo(sel, caseLabels));
        } else {
          const bool needSnap = delayPtr && delayPtr->op != MipsOp::Nop &&
                                (delayPtr->op == MipsOp::Invalid || mips_writes_gpr(*delayPtr, activeSwitch->tgt_reg));
          if (needSnap) {
            ExprId t32 = (regW == 4) ? function->Register(4, activeSwitch->tgt_reg)
                                     : function->LowPart(4, function->Register(8, activeSwitch->tgt_reg));
            function->AddInstruction(function->SetRegister(4, kBranchTemp, t32));
          }
          emitSwitchDelay();
          std::map<uint64_t, BNLowLevelILLabel*> addrLabels;
          for (uint64_t t : activeSwitch->targets) {
            addrLabels[t] = function->GetLabelForAddress(blk->GetArchitecture(), t);
          }
          ExprId tgtExpr = needSnap
                               ? function->Register(4, kBranchTemp)
                               : ((regW == 4) ? function->Register(4, activeSwitch->tgt_reg)
                                              : function->LowPart(4, function->Register(8, activeSwitch->tgt_reg)));
          function->AddInstruction(function->JumpTo(tgtExpr, addrLabels));
        }
      } else if (insn.has_delay_slot) {
        MipsInsn delayInsn;
        const MipsInsn* delayPtr = nullptr;
        uint64_t delayAddr = addr + 4;
        if (delayAddr + 4 <= blkEnd && off + 8 <= blkBytesLen) {
          if (!decode_mips(m_profile, rd_u32_le(opcode + 4), delayAddr, delayInsn)) {
            delayInsn.op = MipsOp::Invalid;
          }
          delayPtr = &delayInsn;
          groupLen = 8;
        }
        status = lift_mips_branch_with_delay(liftCtx, insn, addr, delayPtr, delayAddr, *function);
      } else {
        status = lift_mips_insn(liftCtx, insn, addr, *function);
      }

      const size_t countAfter = function->GetInstructionCount();

      while (nextReloc && nextReloc->GetAddress() >= addr && nextReloc->GetAddress() < addr + groupLen) {
        if (data->IsOffsetExternSemantics(nextReloc->GetTarget())) {
          const int64_t operand =
              relocHandler->GetOperandForExternalRelocation(opcode, addr, groupLen, function, nextReloc);
          if (operand != BN_NOCOERCE_EXTERN_PTR) {
            apply_extern_pointer_for_relocation(operand, *function, countBefore, countAfter, nextReloc);
          }
        }
        nextReloc = data->GetNextRelocation(nextReloc->GetAddress() + 1, blkEnd);
      }

      if ((countAfter - countBefore) >= 3 && noReturnCalls.count(cur)) {
        for (size_t idx = countBefore; idx + 1 < countAfter; ++idx) {
          if (function->GetInstruction(idx).operation != LLIL_CALL) continue;
          auto nxt = function->GetInstruction(idx + 1);
          if (nxt.operation == LLIL_GOTO) {
            function->ReplaceExpr(nxt.exprIndex, function->AddExpr(LLIL_NORET, 0, 0));
          }
        }
      }

      const uint64_t prevAddr = addr;
      addr += groupLen;

      context.CheckForInlinedCall(blk, countBefore, countAfter, prevAddr, addr, opcode, groupLen, indirectSource);

      if (countAfter > countBefore) {
        auto last = function->GetInstruction(countAfter - 1);
        if (last.operation == LLIL_RET &&
            (function->HasIndirectBranches() ||
             (function->GetFunction() && !function->GetFunction()->CanReturn().GetValue()))) {
          const size_t asz = platform->GetAddressSize();
          auto destExpr = last.GetDestExpr();
          const size_t dstSize = destExpr.size ? destExpr.size : asz;
          last.Replace(function->SetRegister(dstSize, kBranchTemp, destExpr.exprIndex));
          ExprId jmpDst = (dstSize == asz) ? function->Register(asz, kBranchTemp)
                                           : function->LowPart(asz, function->Register(dstSize, kBranchTemp));
          function->AddInstruction(function->Jump(jmpDst, last));
        }
      }

      if (!status) {
        function->AddInstruction(function->AddExpr(LLIL_UNDEF, 0, 0));
        break;
      }
      if (countAfter == countBefore) {
        // Safety net: decoded no-op instruction must emit at least one LLIL op so single-insn blocks stay valid.
        function->AddInstruction(function->Nop());
      }
    }

    function->ClearIndirectBranches();

    if (function->GetInstructionCount() > beginCount) {
      auto prevInstr = function->GetInstruction(function->GetInstructionCount() - 1);
      if (prevInstr.operation == LLIL_CALL) {
        auto it = contextualReturns.find(ArchAndAddr(blk->GetArchitecture(), prevInstr.address));
        if (it != contextualReturns.end() && it->second) {
          prevInstr.Replace(function->Return(prevInstr.GetDestExpr().exprIndex, prevInstr));
        }
      }
    }

    const size_t endCount = function->GetInstructionCount();
    if (endCount == beginCount) {
      function->AddInstruction(function->AddExpr(LLIL_UNDEF, 0, 0));
    } else if (blk->GetOutgoingEdges().empty() && !blk->CanExit() && !blk->IsFallThroughToFunction()) {
      function->AddInstruction(function->AddExpr(LLIL_NORET, 0, 0));
    } else {
      const auto lastOp = function->GetInstruction(endCount - 1).operation;
      if (lastOp != LLIL_GOTO && lastOp != LLIL_JUMP && lastOp != LLIL_JUMP_TO && lastOp != LLIL_RET &&
          lastOp != LLIL_IF && lastOp != LLIL_NORET && lastOp != LLIL_UNDEF) {
        if (BNLowLevelILLabel* exitLbl = function->GetLabelForAddress(blk->GetArchitecture(), blkEnd)) {
          function->AddInstruction(function->Goto(*exitLbl));
        } else {
          ExprId dest = function->AddExpr(LLIL_CONST_PTR, platform->GetAddressSize(), 0, blkEnd);
          function->AddInstruction(function->AddExpr(LLIL_JUMP, 0, 0, dest));
        }
      }
    }
  }

  if (function->GetInstructionCount() == 0) {
    function->AddInstruction(function->AddExpr(LLIL_UNDEF, 0, 0));
  }

  function->Finalize();
  return true;
}

bool MipsArchitecture::ConvertToNop(uint8_t* data, uint64_t, size_t len) {
  if (len < 4 || (len & 3u) != 0) return false;
  std::memset(data, 0, len);
  return true;
}

bool MipsArchitecture::IsNeverBranchPatchAvailable(const uint8_t* data, uint64_t addr, size_t len) {
  if (len < 4) return false;
  MipsInsn insn;
  // Never-branch on branch-likely cannot NOP 4 bytes because the delay slot would execute instead of nullifying.
  return decode_mips(m_profile, rd_u32_le(data), addr, insn) && insn.branch_kind == BranchKind::Conditional &&
         !insn.branch_likely;
}

bool MipsArchitecture::IsAlwaysBranchPatchAvailable(const uint8_t* data, uint64_t addr, size_t len) {
  if (len < 4) return false;
  MipsInsn insn;
  return decode_mips(m_profile, rd_u32_le(data), addr, insn) && insn.branch_kind == BranchKind::Conditional;
}

bool MipsArchitecture::IsInvertBranchPatchAvailable(const uint8_t* data, uint64_t addr, size_t len) {
  if (len < 4) return false;
  MipsInsn insn;
  if (!decode_mips(m_profile, rd_u32_le(data), addr, insn) || insn.branch_kind != BranchKind::Conditional) {
    return false;
  }
  switch (insn.op) {
    case MipsOp::Beq:
    case MipsOp::Bne:
    case MipsOp::Blez:
    case MipsOp::Bgtz:
    case MipsOp::Bltz:
    case MipsOp::Bgez:
    case MipsOp::Beql:
    case MipsOp::Bnel:
    case MipsOp::Blezl:
    case MipsOp::Bgtzl:
    case MipsOp::Bltzl:
    case MipsOp::Bgezl:
    case MipsOp::Bc0f:
    case MipsOp::Bc0t:
    case MipsOp::Bc0fl:
    case MipsOp::Bc0tl:
    case MipsOp::Bc1f:
    case MipsOp::Bc1t:
    case MipsOp::Bc1fl:
    case MipsOp::Bc1tl:
    case MipsOp::Bc2f:
    case MipsOp::Bc2t:
    case MipsOp::Bc2fl:
    case MipsOp::Bc2tl:
    case MipsOp::VfpuOp:
      return true;
    default:
      return false;
  }
}

bool MipsArchitecture::IsSkipAndReturnZeroPatchAvailable(const uint8_t* data, uint64_t addr, size_t len) {
  if (len < 4) return false;
  MipsInsn insn;
  if (!decode_mips(m_profile, rd_u32_le(data), addr, insn)) return false;
  return insn.branch_kind == BranchKind::Call || insn.branch_kind == BranchKind::IndirectCall;
}

bool MipsArchitecture::IsSkipAndReturnValuePatchAvailable(const uint8_t* data, uint64_t addr, size_t len) {
  return IsSkipAndReturnZeroPatchAvailable(data, addr, len);
}

bool MipsArchitecture::AlwaysBranch(uint8_t* data, uint64_t addr, size_t len) {
  if (!IsAlwaysBranchPatchAvailable(data, addr, len)) return false;
  uint32_t w = rd_u32_le(data);
  wr_u32_le(data, 0x10000000u | (w & 0xFFFFu));
  return true;
}

bool MipsArchitecture::InvertBranch(uint8_t* data, uint64_t addr, size_t len) {
  if (!IsInvertBranchPatchAvailable(data, addr, len)) return false;
  uint32_t w = rd_u32_le(data);
  const uint32_t op = w >> 26;
  if (op == 0x04 || op == 0x05 || op == 0x06 || op == 0x07 || op == 0x14 || op == 0x15 || op == 0x16 || op == 0x17) {
    w ^= (1u << 26);  // beq<->bne, blez<->bgtz, and likely variants
  } else if (op == 0x01 || op == 0x10 || op == 0x11 || op == 0x12) {
    w ^= (1u << 16);  // bltz<->bgez, bc*f<->bc*t
  } else {
    return false;
  }
  wr_u32_le(data, w);
  return true;
}

bool MipsArchitecture::SkipAndReturnValue(uint8_t* data, uint64_t addr, size_t len, uint64_t value) {
  if (!IsSkipAndReturnValuePatchAvailable(data, addr, len)) return false;
  const int64_t sval = static_cast<int64_t>(value);
  uint32_t patched = 0;
  if (sval >= -32768 && sval <= 32767) {
    patched = 0x24020000u | static_cast<uint32_t>(sval & 0xFFFF);
  } else if (value <= 0xFFFFu) {
    patched = 0x34020000u | static_cast<uint32_t>(value & 0xFFFFu);
  } else {
    return false;
  }
  wr_u32_le(data, patched);
  if (len >= 8) wr_u32_le(data + 4, 0u);
  return true;
}

}  // namespace ps2psp::mips
