#pragma once

#include "binaryninjaapi.h"

namespace ps2psp::loader {

// Populate an ELF BinaryView recognized as ps2-ee with PS2 EE segments, sections, MMIO, types, and DVP overlays.
bool populate_ps2_ee_view(BinaryNinja::BinaryView* view);

}  // namespace ps2psp::loader
