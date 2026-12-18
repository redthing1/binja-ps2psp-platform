#include "vu/vu_arch.hpp"

#include <cstdio>
#include <map>
#include <memory>
#include <queue>
#include <set>

#include "lowlevelilinstruction.h"
#include "util.hpp"

using namespace BinaryNinja;

namespace ps2psp::vu {

namespace {

bool is_vu_sink_op(VuLowerOp op) {
  return op == VuLowerOp::Sq || op == VuLowerOp::Sqi || op == VuLowerOp::Sqd || op == VuLowerOp::Isw ||
         op == VuLowerOp::Iswr || op == VuLowerOp::Xgkick || op == VuLowerOp::Bal || op == VuLowerOp::Jalr;
}

void fill_vu_branch_info(const VuPacket& pkt, uint64_t addr, uint64_t mem_mask, InstructionInfo& info) {
  info.length = 8;
  switch (pkt.effective_branch) {
    case VuBranchKind::Unconditional:
      info.AddBranch(UnconditionalBranch, pkt.effective_target);
      break;
    case VuBranchKind::Call:
      info.AddBranch(CallDestination, pkt.effective_target);
      break;
    case VuBranchKind::Return:
      info.AddBranch(FunctionReturn);
      break;
    case VuBranchKind::IndirectJump:
      info.AddBranch(IndirectBranch);
      break;
    case VuBranchKind::IndirectCall:
      break;
    case VuBranchKind::Conditional: {
      const uint64_t ft = (addr & ~mem_mask) | ((addr + 16) & mem_mask);
      info.AddBranch(TrueBranch, pkt.effective_target);
      info.AddBranch(FalseBranch, ft);
      break;
    }
    case VuBranchKind::None:
      break;
  }
  // Set delaySlots after AddBranch (AddBranch defaults delaySlot=0 and overwrites info.delaySlots).
  info.delaySlots = pkt.has_delay_slot ? 1 : 0;
}

uint32_t resolve_vu_mem_mask(BinaryView* view, Platform* platform, uint64_t fallback_addr) {
  if (platform && platform->GetName() == "ps2-vu0") return 0x0FFFu;
  if (platform && platform->GetName() == "ps2-vu1") return 0x3FFFu;
  if (view) {
    if (Ref<Platform> dp = view->GetDefaultPlatform()) {
      if (dp->GetName() == "ps2-vu0") return 0x0FFFu;
      if (dp->GetName() == "ps2-vu1") return 0x3FFFu;
    }
    if (Ref<Metadata> md = view->QueryMetadata("ps2psp.vu_unit"); md && md->IsUnsignedInteger()) {
      return (md->GetUnsignedInteger() == 0) ? 0x0FFFu : 0x3FFFu;
    }
  }
  return static_cast<uint32_t>(vu_mem_mask(fallback_addr));
}

void scan_block_for_vu_context(uint64_t start, const uint8_t* bytes, size_t len, VuFnCtx& ctx) {
  uint8_t prev_vi_backup = 0;
  uint64_t prev_addr = 0;
  bool next_is_branch_delay = false;
  for (size_t off = 0; off + 8 <= len; off += 8) {
    const uint64_t addr = start + off;
    VuPacket pkt;
    if (!decode_vu_packet(rd_u32_le(bytes + off), rd_u32_le(bytes + off + 4), addr, pkt, ctx.mem_mask)) {
      prev_vi_backup = 0;
      next_is_branch_delay = false;
      continue;
    }
    if (vu_lower_reads_mac(pkt.lower.op)) ctx.uses_mac_flags = true;
    if (vu_lower_reads_status(pkt.lower.op)) ctx.uses_status_flags = true;
    if (!pkt.upper.i_bit && is_vu_sink_op(pkt.lower.op)) ctx.has_sink = true;

    // Track unconsumed terminal register writes for pure register-output [E]-halting kernels.
    if (!ctx.has_sink) {
      for (uint8_t r = 1; r < 32; ++r) {
        if (ctx.halt_out_vf[r] != 0) {
          const uint8_t rm =
              vu_upper_read_vf_mask(pkt.upper, r) | (pkt.upper.i_bit ? 0u : vu_lower_read_vf_mask(pkt.lower, r));
          ctx.halt_out_vf[r] = static_cast<uint8_t>(ctx.halt_out_vf[r] & ~rm);
        }
      }
      if (!pkt.upper.i_bit) {
        ctx.halt_out_vi = static_cast<uint16_t>(ctx.halt_out_vi & ~vu_lower_read_vi_mask(pkt.lower));
      }
      uint8_t u_vf = 0, l_vf = 0;
      if (vu_upper_writes_vf(pkt.upper, u_vf)) {
        const uint8_t wm = (pkt.upper.op == VuUpperOp::Opmsub) ? 0xEu : pkt.upper.dest;
        ctx.halt_out_vf[u_vf] |= wm;
      }
      if (!pkt.upper.i_bit && vu_lower_writes_vf(pkt.lower, l_vf)) {
        ctx.halt_out_vf[l_vf] |= pkt.lower.dest;
      }
      if (!pkt.upper.i_bit) {
        const uint8_t wvi = vu_lower_vi_backup_reg(pkt.lower);
        if (wvi != 0) ctx.halt_out_vi |= static_cast<uint16_t>(1u << wvi);
      }
    }

    // VI_BACKUP 1-cycle hazard: if previous packet wrote viK via a VI_BACKUP op and this packet is a
    // conditional branch testing viK, hardware reads viK's pre-cycle-(T-1) value!
    if (!next_is_branch_delay && prev_vi_backup != 0 && addr == prev_addr + 8 &&
        vu_lower_branch_reads_vi(pkt.lower, prev_vi_backup)) {
      ctx.vi_backup_save[prev_addr] = prev_vi_backup;
      ctx.vi_backup_use[addr] = prev_vi_backup;
    }

    if (next_is_branch_delay) {
      // After a Call/IndirectCall delay slot, control transfers to the callee and returns later —
      // never carry a VI_BACKUP hazard from a branch/call delay slot into the packet after the call!
      prev_vi_backup = 0;
      next_is_branch_delay = false;
    } else if (pkt.has_delay_slot) {
      prev_vi_backup = 0;
      next_is_branch_delay = true;
    } else {
      prev_vi_backup = pkt.upper.i_bit ? 0 : vu_lower_vi_backup_reg(pkt.lower);
      prev_addr = addr;
    }
  }
}

std::unique_ptr<VuFnCtx> build_vu_fn_context(BinaryView* view, Platform* platform,
                                             const std::vector<Ref<BasicBlock>>& blocks,
                                             const Ref<LifterInstructionData>& lifterData) {
  auto ctx = std::make_unique<VuFnCtx>();
  const uint64_t base_addr = blocks.empty() ? 0 : blocks[0]->GetStart();
  ctx->mem_mask = resolve_vu_mem_mask(view, platform, base_addr);
  for (const auto& blk : blocks) {
    const uint64_t start = blk->GetStart();
    const uint64_t end = blk->GetEnd();
    if (end <= start) continue;
    const size_t len = static_cast<size_t>(end - start);
    if (lifterData) {
      auto sp = lifterData->Get(blk, start);
      if (sp.size() >= len) {
        scan_block_for_vu_context(start, sp.data(), len, *ctx);
        continue;
      }
    }
    if (view) {
      DataBuffer buf = view->ReadBuffer(start, len);
      if (buf.GetLength() >= len) {
        scan_block_for_vu_context(start, static_cast<const uint8_t*>(buf.GetData()), len, *ctx);
      }
    }
  }
  return ctx;
}

}  // namespace

VuArchitecture::VuArchitecture() : ArchitectureWithFunctionContext<VuFnCtx>("ps2-vu") {}

std::vector<uint32_t> VuArchitecture::GetFullWidthRegisters() {
  std::vector<uint32_t> regs;
  regs.reserve(160);
  for (uint32_t r = VU_REG_VF_BASE; r <= VU_REG_SP; ++r) regs.push_back(r);
  return regs;
}

std::vector<uint32_t> VuArchitecture::GetAllRegisters() { return GetFullWidthRegisters(); }

std::vector<uint32_t> VuArchitecture::GetSystemRegisters() {
  return {VU_REG_STATUS, VU_REG_MAC, VU_REG_CLIP, VU_REG_R, VU_REG_TOP, VU_REG_ITOP};
}

BNRegisterInfo VuArchitecture::GetRegisterInfo(uint32_t reg) {
  if ((reg >= VU_REG_VI_BASE && reg <= VU_REG_VI_LAST) || reg == VU_REG_STATUS || reg == VU_REG_MAC ||
      reg == VU_REG_TOP || reg == VU_REG_ITOP) {
    return {reg, 0, 2, NoExtend};
  }
  return {reg, 0, 4, NoExtend};
}

std::string VuArchitecture::GetRegisterName(uint32_t reg) {
  static constexpr char kL[4] = {'x', 'y', 'z', 'w'};
  if (reg >= VU_REG_VF_BASE && reg <= VU_REG_VF_LAST) {
    const uint32_t idx = reg - VU_REG_VF_BASE;
    char buf[16];
    std::snprintf(buf, sizeof(buf), "vf%02u.%c", idx / 4u, kL[idx & 3u]);
    return buf;
  }
  if (reg >= VU_REG_ACC_BASE && reg <= VU_REG_ACC_LAST) {
    return std::string("acc.") + kL[reg - VU_REG_ACC_BASE];
  }
  if (reg >= VU_REG_VI_BASE && reg <= VU_REG_VI_LAST) {
    char buf[12];
    std::snprintf(buf, sizeof(buf), "vi%02u", reg - VU_REG_VI_BASE);
    return buf;
  }
  switch (reg) {
    case VU_REG_I:
      return "I";
    case VU_REG_Q:
      return "Q";
    case VU_REG_P:
      return "P";
    case VU_REG_R:
      return "R";
    case VU_REG_STATUS:
      return "status";
    case VU_REG_MAC:
      return "mac";
    case VU_REG_CLIP:
      return "clip";
    case VU_REG_TOP:
      return "top";
    case VU_REG_ITOP:
      return "itop";
    case VU_REG_DATA_BASE:
      return "vu_data_base";
    case VU_REG_SP:
      return "vu_sp";
    default:
      return "";
  }
}

std::vector<uint32_t> VuArchitecture::GetAllIntrinsics() {
  std::vector<uint32_t> out;
  for (uint32_t i = VU_INTRIN_MIN; i <= VU_INTRIN_HALT_VI; ++i) out.push_back(i);
  return out;
}

std::string VuArchitecture::GetIntrinsicName(uint32_t intrinsic) {
  switch (intrinsic) {
    case VU_INTRIN_MIN:
      return "__vu_min";
    case VU_INTRIN_MAX:
      return "__vu_max";
    case VU_INTRIN_CLIPW:
      return "__vu_clipw";
    case VU_INTRIN_UPDATE_MAC:
      return "__vu_mac_flags";
    case VU_INTRIN_UPDATE_STATUS:
      return "__vu_status_flags";
    case VU_INTRIN_UPDATE_DIV_STATUS:
      return "__vu_div_status_flags";
    case VU_INTRIN_RNEXT:
      return "__vu_rnext";
    case VU_INTRIN_RINIT:
      return "__vu_rinit";
    case VU_INTRIN_RXOR:
      return "__vu_rxor";
    case VU_INTRIN_XGKICK:
      return "__vu_xgkick";
    case VU_INTRIN_WAITQ:
      return "__vu_waitq";
    case VU_INTRIN_WAITP:
      return "__vu_waitp";
    case VU_INTRIN_ESIN:
      return "__vu_esin";
    case VU_INTRIN_EATAN:
      return "__vu_eatan";
    case VU_INTRIN_EEXP:
      return "__vu_eexp";
    case VU_INTRIN_HALT_VF1:
      return "__vu_out1";
    case VU_INTRIN_HALT_VF2:
      return "__vu_out2";
    case VU_INTRIN_HALT_VF3:
      return "__vu_out3";
    case VU_INTRIN_HALT_VF4:
      return "__vu_out4";
    case VU_INTRIN_HALT_VI:
      return "__vu_out_vi";
    default:
      return "";
  }
}

BNIntrinsicClass VuArchitecture::GetIntrinsicClass(uint32_t intrinsic) {
  if (intrinsic == VU_INTRIN_XGKICK || intrinsic == VU_INTRIN_WAITQ || intrinsic == VU_INTRIN_WAITP ||
      (intrinsic >= VU_INTRIN_HALT_VF1 && intrinsic <= VU_INTRIN_HALT_VI)) {
    return MemoryIntrinsicClass;
  }
  return GeneralIntrinsicClass;
}

std::vector<NameAndType> VuArchitecture::GetIntrinsicInputs(uint32_t intrinsic) {
  auto f32 = Type::FloatType(4);
  auto u32 = Type::IntegerType(4, false);
  auto u16 = Type::IntegerType(2, false);
  switch (intrinsic) {
    case VU_INTRIN_MIN:
    case VU_INTRIN_MAX:
      return {{"a", f32}, {"b", f32}};
    case VU_INTRIN_CLIPW:
      return {{"clip", u32}, {"x", f32}, {"y", f32}, {"z", f32}, {"w", f32}};
    case VU_INTRIN_UPDATE_MAC:
      return {{"mask", u32}, {"x", f32}, {"y", f32}, {"z", f32}, {"w", f32}};
    case VU_INTRIN_UPDATE_STATUS:
      return {{"status", u16}, {"mac", u16}};
    case VU_INTRIN_UPDATE_DIV_STATUS:
      return {{"status", u16}, {"q", f32}};
    case VU_INTRIN_RNEXT:
    case VU_INTRIN_RINIT:
      return {{"r", f32}};
    case VU_INTRIN_RXOR:
      return {{"r", f32}, {"v", f32}};
    case VU_INTRIN_XGKICK:
      return {{"gif_addr", Type::PointerType(4, Type::VoidType())}};
    case VU_INTRIN_ESIN:
    case VU_INTRIN_EATAN:
    case VU_INTRIN_EEXP:
      return {{"x", f32}};
    case VU_INTRIN_HALT_VF1:
      return {{"v0", f32}};
    case VU_INTRIN_HALT_VF2:
      return {{"v0", f32}, {"v1", f32}};
    case VU_INTRIN_HALT_VF3:
      return {{"v0", f32}, {"v1", f32}, {"v2", f32}};
    case VU_INTRIN_HALT_VF4:
      return {{"x", f32}, {"y", f32}, {"z", f32}, {"w", f32}};
    case VU_INTRIN_HALT_VI:
      return {{"v", u16}};
    default:
      return {};
  }
}

std::vector<Confidence<Ref<Type>>> VuArchitecture::GetIntrinsicOutputs(uint32_t intrinsic) {
  auto f32 = Type::FloatType(4);
  auto u32 = Type::IntegerType(4, false);
  auto u16 = Type::IntegerType(2, false);
  switch (intrinsic) {
    case VU_INTRIN_MIN:
    case VU_INTRIN_MAX:
    case VU_INTRIN_RNEXT:
    case VU_INTRIN_RINIT:
    case VU_INTRIN_RXOR:
    case VU_INTRIN_ESIN:
    case VU_INTRIN_EATAN:
    case VU_INTRIN_EEXP:
      return {f32};
    case VU_INTRIN_CLIPW:
      return {u32};
    case VU_INTRIN_UPDATE_MAC:
    case VU_INTRIN_UPDATE_STATUS:
    case VU_INTRIN_UPDATE_DIV_STATUS:
      return {u16};
    default:
      return {};
  }
}

bool VuArchitecture::GetInstructionInfo(const uint8_t* data, uint64_t addr, size_t maxLen, InstructionInfo& result) {
  if (maxLen < 8) return false;
  VuPacket pkt;
  if (!decode_vu_packet(rd_u32_le(data), rd_u32_le(data + 4), addr, pkt)) return false;
  fill_vu_branch_info(pkt, addr, vu_mem_mask(addr), result);
  return true;
}

bool VuArchitecture::GetInstructionText(const uint8_t* data, uint64_t addr, size_t& len,
                                        std::vector<InstructionTextToken>& result) {
  return GetInstructionTextWithContext(data, addr, len, nullptr, result);
}

bool VuArchitecture::GetInstructionTextWithContext(const uint8_t* data, uint64_t addr, size_t& len, VuFnCtx* context,
                                                   std::vector<InstructionTextToken>& result) {
  if (len < 8) return false;
  VuPacket pkt;
  if (!decode_vu_packet(rd_u32_le(data), rd_u32_le(data + 4), addr, pkt, context ? context->mem_mask : 0)) {
    return false;
  }
  len = 8;
  format_vu_packet(pkt, context, result);
  return true;
}

bool VuArchitecture::GetInstructionLowLevelIL(const uint8_t* data, uint64_t addr, size_t& len, LowLevelILFunction& il) {
  if (len < 8) return false;
  VuPacket pkt;
  if (!decode_vu_packet(rd_u32_le(data), rd_u32_le(data + 4), addr, pkt)) return false;
  len = 8;
  return lift_vu_packet(pkt, nullptr, il);
}

void VuArchitecture::AnalyzeBasicBlocks(Function* function, BasicBlockAnalysisContext& context) {
  Ref<BinaryView> data = function->GetView();
  Ref<Platform> funcPlatform = function->GetPlatform();
  auto instrData = context.GetLifterInstructionData();
  auto& directRefs = context.GetDirectCodeReferences();

  std::queue<ArchAndAddr> blocksToProcess;
  std::set<ArchAndAddr> seenBlocks;
  std::map<ArchAndAddr, Ref<BasicBlock>> instrBlocks;
  std::vector<Ref<BasicBlock>> allBlocks;

  const ArchAndAddr startLoc(function->GetArchitecture(), function->GetStart());
  blocksToProcess.push(startLoc);
  seenBlocks.insert(startLoc);

  size_t totalSize = 0;
  const size_t maxSize = context.GetMaxFunctionSize();

  const uint64_t unitMemMask = resolve_vu_mem_mask(data, funcPlatform, function->GetStart());

  auto split_existing_block = [&](Ref<BasicBlock> targetBlk, const ArchAndAddr& splitLoc) -> Ref<BasicBlock> {
    Ref<BasicBlock> splitBlk = context.CreateBasicBlock(splitLoc.arch, splitLoc.address);
    if (instrData) {
      auto tail = instrData->Get(targetBlk, splitLoc.address);
      if (!tail.empty()) {
        std::vector<uint8_t> copy(tail.begin(), tail.end());
        instrData->Append(splitBlk, copy);
      }
    }
    splitBlk->SetEnd(targetBlk->GetEnd());
    splitBlk->SetCanExit(targetBlk->CanExit());
    splitBlk->SetUndeterminedOutgoingEdges(targetBlk->HasUndeterminedOutgoingEdges());
    splitBlk->SetHasInvalidInstructions(targetBlk->HasInvalidInstructions());
    targetBlk->SetCanExit(true);
    targetBlk->SetUndeterminedOutgoingEdges(false);
    targetBlk->SetHasInvalidInstructions(false);
    targetBlk->SetEnd(splitLoc.address);

    for (uint64_t j = splitLoc.address; j < splitBlk->GetEnd(); j += 8) {
      auto k = instrBlocks.find(ArchAndAddr(splitLoc.arch, j));
      if (k != instrBlocks.end() && k->second == targetBlk) k->second = splitBlk;
    }
    for (auto& e : targetBlk->GetPendingOutgoingEdges()) {
      splitBlk->AddPendingOutgoingEdge(e.type, e.target, e.arch, e.fallThrough);
    }
    targetBlk->ClearPendingOutgoingEdges();
    targetBlk->AddPendingOutgoingEdge(UnconditionalBranch, splitLoc.address, nullptr, true);

    context.AddFunctionBasicBlock(splitBlk);
    allBlocks.push_back(splitBlk);
    return splitBlk;
  };

  while (!blocksToProcess.empty()) {
    if (data->AnalysisIsAborted()) return;

    ArchAndAddr loc = blocksToProcess.front();
    blocksToProcess.pop();

    // Check if this target lands inside an already-discovered block and split it.
    if (auto existing = instrBlocks.find(loc); existing != instrBlocks.end()) {
      Ref<BasicBlock> targetBlk = existing->second;
      if (targetBlk->GetStart() != loc.address) {
        split_existing_block(targetBlk, loc);
      }
      continue;
    }

    Ref<BasicBlock> block = context.CreateBasicBlock(loc.arch, loc.address);
    uint8_t delaySlotCount = 0;
    bool delayEndsBlock = false;

    while (true) {
      if (data->AnalysisIsAborted()) return;

      if (!delaySlotCount && loc.address != block->GetStart()) {
        if (auto existing = instrBlocks.find(loc); existing != instrBlocks.end()) {
          Ref<BasicBlock> targetBlk = existing->second;
          if (targetBlk->GetStart() == loc.address) {
            block->AddPendingOutgoingEdge(UnconditionalBranch, loc.address, nullptr, true);
            break;
          }
          split_existing_block(targetBlk, loc);
          seenBlocks.insert(loc);
          block->AddPendingOutgoingEdge(UnconditionalBranch, loc.address, nullptr, true);
          break;
        }
      }

      uint8_t opcode[8];
      if (data->Read(opcode, loc.address, 8) < 8) {
        block->SetHasInvalidInstructions(true);
        break;
      }

      VuPacket pkt;
      if (!decode_vu_packet(rd_u32_le(opcode), rd_u32_le(opcode + 4), loc.address, pkt, unitMemMask)) {
        block->SetHasInvalidInstructions(true);
        break;
      }
      InstructionInfo info;
      fill_vu_branch_info(pkt, loc.address, unitMemMask, info);

      bool endsBlock = false;
      if (!delaySlotCount) {
        instrBlocks[loc] = block;
        for (size_t i = 0; i < info.branchCount; ++i) {
          switch (info.branchType[i]) {
            case UnconditionalBranch:
            case TrueBranch:
            case FalseBranch: {
              endsBlock = true;
              const uint64_t tgt = info.branchTarget[i];
              if (data->IsValidOffset(tgt) && data->IsOffsetBackedByFile(tgt)) {
                ArchAndAddr target(loc.arch, tgt);
                directRefs[tgt].insert(loc);
                block->AddPendingOutgoingEdge(info.branchType[i], tgt, loc.arch);
                if (seenBlocks.insert(target).second) {
                  blocksToProcess.push(target);
                }
              }
              break;
            }
            case CallDestination: {
              const uint64_t tgt = info.branchTarget[i];
              if (data->IsValidOffset(tgt) && data->IsOffsetBackedByFile(tgt)) {
                directRefs[tgt].insert(loc);
                data->AddFunctionForAnalysis(funcPlatform, tgt);
              }
              break;
            }
            case FunctionReturn:
              endsBlock = true;
              break;
            case IndirectBranch:
              endsBlock = true;
              block->SetUndeterminedOutgoingEdges(true);
              break;
            default:
              break;
          }
        }
      }

      if (instrData) instrData->Append(block, std::span<const uint8_t>(opcode, 8));
      loc.address += 8;
      totalSize += 8;
      if (maxSize && totalSize > maxSize) {
        context.SetMaxSizeReached(true);
        break;
      }

      if (delaySlotCount) {
        --delaySlotCount;
        if (!delaySlotCount && delayEndsBlock) break;
      } else {
        delaySlotCount = info.delaySlots;
        delayEndsBlock = endsBlock;
        if (!delaySlotCount && endsBlock) break;
      }
    }

    if (loc.address != block->GetStart()) {
      block->SetEnd(loc.address);
      context.AddFunctionBasicBlock(block);
      allBlocks.push_back(block);
    }
  }

  auto fnCtx = build_vu_fn_context(data, funcPlatform, allBlocks, instrData);
  if (auto* raw = fnCtx.release(); !SetFunctionArchContext(context, raw)) {
    delete raw;
  }
  context.Finalize();
}

bool VuArchitecture::LiftFunction(LowLevelILFunction* function, FunctionLifterContext& context) {
  Ref<BinaryView> data = context.GetView();
  Ref<Platform> platform = context.GetPlatform();
  auto blocks = context.GetBasicBlocks();
  Ref<LifterInstructionData> lifterData = context.GetLifterInstructionData();
  FastBasicBlockMap<DataBuffer> fallbackBufs(blocks);

  // Lazily rebuild VuFnCtx if nullptr (e.g. after .bndb reopen without reanalysis).
  std::unique_ptr<VuFnCtx> rebuiltCtx;
  const VuFnCtx* fnCtx = GetFunctionArchContext(context);
  if (!fnCtx) {
    rebuiltCtx = build_vu_fn_context(data, platform, blocks, lifterData);
    fnCtx = rebuiltCtx.get();
  }

  for (auto& blk : blocks) {
    function->SetCurrentSourceBlock(blk);
    context.PrepareBlockTranslation(function, blk->GetArchitecture(), blk->GetStart());
    if (BNLowLevelILLabel* lbl = function->GetLabelForAddress(blk->GetArchitecture(), blk->GetStart())) {
      function->MarkLabel(*lbl);
    }

    const size_t beginCount = function->GetInstructionCount();
    const uint64_t blkStart = blk->GetStart();
    const uint64_t blkEnd = blk->GetEnd();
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
      function->SetCurrentAddress(blk->GetArchitecture(), addr);

      const size_t off = static_cast<size_t>(addr - blkStart);
      if (!blkBytes || off + 8 > blkBytesLen) {
        function->AddInstruction(function->AddExpr(LLIL_UNDEF, 0, 0));
        break;
      }

      VuPacket pkt;
      if (!decode_vu_packet(rd_u32_le(blkBytes + off), rd_u32_le(blkBytes + off + 4), addr, pkt,
                            fnCtx ? fnCtx->mem_mask : 0)) {
        function->AddInstruction(function->AddExpr(LLIL_UNDEF, 0, 0));
        break;
      }

      size_t groupLen = 8;
      if (pkt.has_delay_slot) {
        VuPacket delayPkt;
        const VuPacket* delayPtr = nullptr;
        const uint64_t delayAddr = addr + 8;
        if (delayAddr + 8 <= blkEnd && off + 16 <= blkBytesLen) {
          if (decode_vu_packet(rd_u32_le(blkBytes + off + 8), rd_u32_le(blkBytes + off + 12), delayAddr, delayPkt,
                               fnCtx ? fnCtx->mem_mask : 0)) {
            delayPtr = &delayPkt;
          }
          groupLen = 16;
        }
        lift_vu_packet_with_delay(pkt, delayPtr, fnCtx, *function);
      } else {
        lift_vu_packet(pkt, fnCtx, *function);
      }

      addr += groupLen;
    }

    // Handle fallthrough between blocks when last instruction did not terminate flow.
    const size_t cnt = function->GetInstructionCount();
    if (cnt == beginCount) {
      function->AddInstruction(function->AddExpr(LLIL_UNDEF, 0, 0));
    } else {
      const auto lastOp = function->GetInstruction(cnt - 1).operation;
      if (lastOp != LLIL_GOTO && lastOp != LLIL_JUMP && lastOp != LLIL_JUMP_TO && lastOp != LLIL_RET &&
          lastOp != LLIL_IF && lastOp != LLIL_NORET && lastOp != LLIL_UNDEF) {
        if (BNLowLevelILLabel* lbl = function->GetLabelForAddress(blk->GetArchitecture(), blkEnd)) {
          function->AddInstruction(function->Goto(*lbl));
        } else {
          function->AddInstruction(function->Jump(function->ConstPointer(4, blkEnd)));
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

}  // namespace ps2psp::vu
