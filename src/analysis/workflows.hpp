#pragma once

#include "binaryninjaapi.h"

namespace ps2psp::analysis {

// Register all PS2/PSP module and function workflow activities.
bool register_workflows();

// Direct entry points used by workflow callbacks and tests.
void run_ps2_ee_analysis(BinaryNinja::BinaryView* view);
void run_vu_entry_discovery(BinaryNinja::BinaryView* view);

}  // namespace ps2psp::analysis
