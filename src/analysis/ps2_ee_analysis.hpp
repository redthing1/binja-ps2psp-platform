#pragma once

#include "binaryninjaapi.h"

namespace ps2psp::analysis {

// Scan executable code in a PS2 EE view for EE BIOS syscall wrapper stubs (direct & indirect),
// auto-name & prototype them from the SYSCALLS TypeLibrary, and apply ps2-n32 CC when flagged.
void run_ps2_ee_analysis(BinaryNinja::BinaryView* view);

bool register_ps2_ee_activity(BinaryNinja::Workflow* moduleWorkflow);

}  // namespace ps2psp::analysis
