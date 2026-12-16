#pragma once

#include <cstdint>

#include "binaryninjaapi.h"

namespace ps2psp::loader {

void register_ps2_ee_view();

// Shared loader invoked by both Ps2EeBinaryView::Init and ELF view finalization for ps2-ee.
bool populate_ps2_ee_view(BinaryNinja::BinaryView* view, bool clear_existing, uint64_t& out_entry);

}  // namespace ps2psp::loader
