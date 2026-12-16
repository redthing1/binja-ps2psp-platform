#pragma once

#include <cstdint>

#include "binaryninjaapi.h"

namespace ps2psp::loader {

void register_ps2_iop_view();

// Shared loader invoked by both Ps2IopBinaryView::Init and ELF view finalization for ps2-iop.
bool populate_ps2_iop_view(BinaryNinja::BinaryView* view, bool clear_existing, uint64_t& out_entry);

// Shared helper invoked by both Ps2IopBinaryView::Init and the Phase 6 IOP workflow
// to scan and resolve 0x41E00000 (import) and 0x41C00000 (export) tables in any IOP view.
void resolve_iop_irx_tables(BinaryNinja::BinaryView* view, BinaryNinja::Platform* plat);

}  // namespace ps2psp::loader
