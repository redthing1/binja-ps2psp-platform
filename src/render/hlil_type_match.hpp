#pragma once

#include "binaryninjaapi.h"
#include "highlevelilinstruction.h"

namespace ps2psp::render {

bool type_has_name(BinaryNinja::Type* type, const char* expected);

bool unwrap_cast_parents(const BinaryNinja::HighLevelILInstruction& instr,
                         BinaryNinja::HighLevelILInstruction& out_child,
                         BinaryNinja::HighLevelILInstruction& out_parent);

bool parent_context_matches(const BinaryNinja::HighLevelILInstruction& instr, const char* expected,
                            bool allow_ordered_cmp = false);

}  // namespace ps2psp::render
