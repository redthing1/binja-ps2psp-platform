#include "mips/mips_context.hpp"
#include "mips/mips_types.hpp"

namespace ps2psp::mips {

// Phase 3 Allegrex VFPU extension hooks — replaced in Phase 3.
bool decode_allegrex_vfpu(uint32_t, uint64_t, MipsInsn&) { return false; }
void format_allegrex_vfpu(const MipsInsn&, uint64_t, const MipsFnCtx*,
                          std::vector<BinaryNinja::InstructionTextToken>&) {}
bool lift_allegrex_vfpu(const LiftContext&, const MipsInsn&, uint64_t, BinaryNinja::LowLevelILFunction&) {
  return false;
}
void analyze_vfpu_prefixes(BinaryNinja::BinaryView*,
                           const std::vector<BinaryNinja::Ref<BinaryNinja::BasicBlock>>&, MipsFnCtx&) {}

}  // namespace ps2psp::mips
