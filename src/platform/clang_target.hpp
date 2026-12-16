#pragma once

#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "binaryninjaapi.h"

namespace ps2psp::platform {

void adjust_clang_target(BinaryNinja::Ref<BinaryNinja::TypeParser> parser,
                         std::vector<std::string>& arguments, const std::string& triple);

// Fast, deterministic parser for normalized SDK C function prototypes into BN FunctionType.
// Supports named types from `named_types`, const/volatile qualifiers, pointer levels, varargs (`...`),
// function-pointer parameters, optional parameter names, and `noreturn` / `syscall_id` metadata.
BinaryNinja::Ref<BinaryNinja::Type> parse_sdk_prototype(
    const char* proto,
    BinaryNinja::Ref<BinaryNinja::CallingConvention> cc,
    const std::unordered_map<std::string, BinaryNinja::Ref<BinaryNinja::Type>>& named_types,
    bool noreturn = false,
    bool is_syscall = false,
    uint32_t syscall_id = 0);

}  // namespace ps2psp::platform
