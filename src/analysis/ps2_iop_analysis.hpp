#pragma once

#include "binaryninjaapi.h"

namespace ps2psp::analysis {

bool register_ps2_iop_activity(BinaryNinja::Workflow* moduleWorkflow);

}  // namespace ps2psp::analysis
