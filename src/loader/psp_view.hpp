#pragma once

#include <cstdint>

#include "binaryninjaapi.h"

namespace ps2psp::loader {

// Populate an ELF BinaryView recognized as psp-allegrex with rebased/relocated PSP/PRX segments, MMIO, types, and NIDs.
bool populate_psp_view(BinaryNinja::BinaryView* view);

// Resolve PSP SceModuleInfo exports (.lib.ent) and NID imports (.lib.stub) in `view`.
void resolve_psp_module_tables(BinaryNinja::BinaryView* view, BinaryNinja::Platform* plat, uint64_t modinfo_addr);

}  // namespace ps2psp::loader
