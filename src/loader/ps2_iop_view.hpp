#pragma once

#include "binaryninjaapi.h"

namespace ps2psp::loader {

// Populate an ELF BinaryView recognized as ps2-iop with rebased/relocated IRX segments, MMIO, types, and tables.
bool populate_ps2_iop_view(BinaryNinja::BinaryView* view);

// Resolve PS2 IOP IRX import (0x41E00000) and export (0x41C00000) tables in `view`.
void resolve_iop_irx_tables(BinaryNinja::BinaryView* view, BinaryNinja::Platform* plat);

}  // namespace ps2psp::loader
