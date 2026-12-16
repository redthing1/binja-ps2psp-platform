#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "binaryninjaapi.h"
#include "mips/mips_context.hpp"

namespace ps2psp::analysis {

// Match a bounded MIPS switch jump table residing in a writable/merged data section
// (e.g. Sony PSP .data with merged .rodata) on a basic block ending in `jr $reg`.
std::optional<mips::MipsSwitchMatch> match_mips_switch_in_block(
    BinaryNinja::BinaryView* view, BinaryNinja::Platform* plat, uint64_t fn_start, mips::MipsProfile profile,
    BinaryNinja::BasicBlock* bb, const std::vector<BinaryNinja::Ref<BinaryNinja::BasicBlock>>& preds,
    std::optional<uint32_t> gp_val);

// Define an auto pointer/offset array DataVariable at the matched jump table address.
void define_mips_switch_table(BinaryNinja::BinaryView* view, const mips::MipsSwitchMatch& sw);

}  // namespace ps2psp::analysis
