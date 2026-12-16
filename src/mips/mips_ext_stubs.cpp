#include "mips/mips_context.hpp"
#include "mips/mips_types.hpp"

namespace ps2psp::mips {

// Phase 2/3 extension hooks — replaced cleanly in Phases 2 and 3.
bool decode_r5900_mmi(uint32_t, uint64_t, MipsInsn&) { return false; }
bool decode_r5900_cop2(uint32_t, uint64_t, MipsInsn&) { return false; }
bool decode_allegrex_vfpu(uint32_t, uint64_t, MipsInsn&) { return false; }
void format_r5900_mmi(const MipsInsn&, std::vector<BinaryNinja::InstructionTextToken>&) {}
void format_r5900_cop2(const MipsInsn&, uint64_t, std::vector<BinaryNinja::InstructionTextToken>&) {}
void format_allegrex_vfpu(const MipsInsn&, uint64_t, const MipsFnCtx*,
                          std::vector<BinaryNinja::InstructionTextToken>&) {}
bool lift_r5900_mmi(const MipsInsn&, BinaryNinja::LowLevelILFunction&) { return false; }
bool lift_r5900_cop2(const MipsInsn&, uint64_t, BinaryNinja::LowLevelILFunction&) { return false; }
bool lift_allegrex_vfpu(const LiftContext&, const MipsInsn&, uint64_t, BinaryNinja::LowLevelILFunction&) {
  return false;
}
void analyze_vfpu_prefixes(BinaryNinja::BinaryView*,
                           const std::vector<BinaryNinja::Ref<BinaryNinja::BasicBlock>>&, MipsFnCtx&) {}

}  // namespace ps2psp::mips
