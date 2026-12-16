#pragma once

#include <cstdint>
#include <unordered_map>
#include <unordered_set>

#include "mips/mips_types.hpp"

namespace ps2psp::mips {

// Dedicated LLIL temporary register indices strictly disjoint from all per-instruction temps:
//   mips_lift / mips_r5900_cop use LLIL_TEMP(0..15)
//   vfpu_lift uses LLIL_TEMP(0..51)
//   kDiscardTemp   = LLIL_TEMP(55) (discarded intrinsic output when rt/rd == $zero)
//   kBranchTemp    = LLIL_TEMP(60) (preserved across branch/jump/return delay slots)
//   kSwitchIdxTemp = LLIL_TEMP(61) (switch index snapshot when sll/delay overwrites idx_reg)
constexpr uint32_t kDiscardTemp = LLIL_TEMP(55);
constexpr uint32_t kBranchTemp = LLIL_TEMP(60);
constexpr uint32_t kSwitchIdxTemp = LLIL_TEMP(61);

// Active PSP VFPU prefix state at an instruction address.
struct VfpuPrefixState {
  static constexpr uint32_t kDefaultST = 0x000E4;
  static constexpr uint32_t kDefaultD = 0x00000;

  bool spfx_known = true;
  bool tpfx_known = true;
  bool dpfx_known = true;
  bool spfx_dirty = false;
  bool tpfx_dirty = false;
  bool dpfx_dirty = false;
  uint32_t spfx = kDefaultST;
  uint32_t tpfx = kDefaultST;
  uint32_t dpfx = kDefaultD;

  bool is_default() const {
    return spfx_known && tpfx_known && dpfx_known && !spfx_dirty && !tpfx_dirty && !dpfx_dirty && spfx == kDefaultST &&
           tpfx == kDefaultST && dpfx == kDefaultD;
  }
  bool operator==(const VfpuPrefixState& o) const {
    return spfx_known == o.spfx_known && tpfx_known == o.tpfx_known && dpfx_known == o.dpfx_known &&
           spfx_dirty == o.spfx_dirty && tpfx_dirty == o.tpfx_dirty && dpfx_dirty == o.dpfx_dirty &&
           (!spfx_known || spfx == o.spfx) && (!tpfx_known || tpfx == o.tpfx) && (!dpfx_known || dpfx == o.dpfx);
  }
};

enum class FusedMemKind : uint8_t {
  Load32,    // lwl + lwr
  Store32,   // swl + swr
  Load64,    // ldl + ldr
  Store64,   // sdl + sdr
  Load128Q,  // PSP lvl.q + lvr.q
  Store128Q  // PSP svl.q + svr.q
};

struct FusedMemPair {
  FusedMemKind kind = FusedMemKind::Load32;
  uint64_t partner_addr = 0;  // Address of the second instruction (lifted as Nop)
  uint8_t base_reg = 0;
  uint8_t data_reg = 0;     // GPR or VFPU 7-bit vt
  int32_t base_offset = 0;  // Effective lowest byte offset (addr of LSB)
};

struct MipsSwitchMatch {
  uint64_t jr_addr = 0;
  uint64_t sll_addr = 0;
  uint64_t addu_addr = 0;
  uint64_t lw_addr = 0;
  uint64_t table_base = 0;
  uint8_t idx_reg = 0;
  uint8_t sll_dest = 0;
  uint8_t tgt_reg = 0;
  bool rel_table = false;
  bool sll_in_block = false;
  bool idx_clobbered_before_jr = false;
  bool can_rewrite_index = false;
  std::vector<uint64_t> targets;
};

// Immutable per-function context produced by AnalyzeBasicBlocks (or lazily rebuilt in LiftFunction).
struct MipsFnCtx {
  // Key = address of the FIRST instruction in an unaligned pair; partner is in fused_skip.
  std::unordered_map<uint64_t, FusedMemPair> fused_pairs;
  std::unordered_set<uint64_t> fused_skip;

  // PSP Allegrex VFPU prefix state entering each VFPU compute instruction.
  std::unordered_map<uint64_t, VfpuPrefixState> vfpu_prefixes;
  // vpfxs/vpfxt/vpfxd addresses whose output is strictly consumed by known static consumers.
  std::unordered_set<uint64_t> elided_prefixes;

  // Recovered writable-section MIPS switch tables keyed by `jr` address.
  std::unordered_map<uint64_t, MipsSwitchMatch> switches_by_jr;
};

struct LiftContext {
  MipsProfile profile = MipsProfile::R3000A;
  const MipsFnCtx* fn_ctx = nullptr;
};

void format_mips_insn(MipsProfile profile, const MipsInsn& insn, uint64_t addr, const MipsFnCtx* fn_ctx,
                      std::vector<BinaryNinja::InstructionTextToken>& tokens);

bool lift_mips_insn(const LiftContext& ctx, const MipsInsn& insn, uint64_t addr, BinaryNinja::LowLevelILFunction& il);

bool lift_mips_branch_with_delay(const LiftContext& ctx, const MipsInsn& branch, uint64_t branch_addr,
                                 const MipsInsn* delay, uint64_t delay_addr, BinaryNinja::LowLevelILFunction& il);

// Coprocessor format and lift hooks
void format_r5900_mmi(const MipsInsn& insn, std::vector<BinaryNinja::InstructionTextToken>& tokens);
void format_r5900_cop2(const MipsInsn& insn, uint64_t addr, std::vector<BinaryNinja::InstructionTextToken>& tokens);
void format_allegrex_vfpu(const MipsInsn& insn, uint64_t addr, const MipsFnCtx* fn_ctx,
                          std::vector<BinaryNinja::InstructionTextToken>& tokens);
bool lift_r5900_mmi(const MipsInsn& insn, BinaryNinja::LowLevelILFunction& il);
bool lift_r5900_cop2(const MipsInsn& insn, uint64_t addr, BinaryNinja::LowLevelILFunction& il);
bool lift_allegrex_vfpu(const LiftContext& ctx, const MipsInsn& insn, uint64_t addr,
                        BinaryNinja::LowLevelILFunction& il);

void analyze_vfpu_prefixes(BinaryNinja::BinaryView* view,
                           const std::vector<BinaryNinja::Ref<BinaryNinja::BasicBlock>>& blocks, uint64_t entry_addr,
                           MipsFnCtx& fn_ctx);

}  // namespace ps2psp::mips
