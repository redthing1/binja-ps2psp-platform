#pragma once

#include <cstdint>

#include "binaryninjaapi.h"

namespace ps2psp::loader {

void register_psp_view();

// Shared loader invoked by both PspBinaryView::Init and ELF view finalization for psp-allegrex.
bool populate_psp_view(BinaryNinja::BinaryView* view, bool clear_existing, uint64_t& out_entry);

// Shared helper invoked by both PspBinaryView::Init and the Phase 6 PSP workflow
// to resolve SceModuleInfo .lib.ent & .lib.stub tables against the embedded NID DB + psp-sdk TypeLibrary.
void resolve_psp_module_tables(BinaryNinja::BinaryView* view, BinaryNinja::Platform* plat, uint64_t modinfo_addr);

}  // namespace ps2psp::loader
