#pragma once

#include "binaryninjaapi.h"

namespace ps2psp::loader {

void register_ps2_iop_view();

// Shared helper invoked by both Ps2IopBinaryView::Init and the Phase 6 IOP workflow
// to scan and resolve 0x41E00000 (import) and 0x41C00000 (export) tables in any IOP view.
void resolve_iop_irx_tables(BinaryNinja::BinaryView* view, BinaryNinja::Platform* plat);

}  // namespace ps2psp::loader
