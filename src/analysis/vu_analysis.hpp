#pragma once

#include "binaryninjaapi.h"

namespace ps2psp::analysis {

// Discover additional VU0/VU1 microprogram entry points immediately following [E]-bit halt boundaries.
void run_vu_entry_discovery(BinaryNinja::BinaryView* view);

bool register_vu_activity(BinaryNinja::Workflow* moduleWorkflow);

}  // namespace ps2psp::analysis
