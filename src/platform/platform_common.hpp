#pragma once

#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "binaryninjaapi.h"

namespace ps2psp::platform {

void adjust_clang_target(BinaryNinja::Ref<BinaryNinja::TypeParser> parser, std::vector<std::string>& arguments,
                         const std::string& triple);

// Platform base shared by ps2-ee, ps2-iop, ps2-vu0, ps2-vu1, and psp-allegrex.
class MipsElPlatform final : public BinaryNinja::Platform {
 public:
  MipsElPlatform(BinaryNinja::Architecture* arch, const std::string& name) : Platform(arch, name) {}

  void AdjustTypeParserInput(BinaryNinja::Ref<BinaryNinja::TypeParser> parser, std::vector<std::string>& arguments,
                             std::vector<std::pair<std::string, std::string>>&) override {
    adjust_clang_target(std::move(parser), arguments, "mipsel-unknown-elf");
  }
};

// Register PS2 SIF DMA/CMD/RPC structs shared between EE and IOP TypeLibraries.
void register_ps2_sif_types(BinaryNinja::TypeLibrary* tl,
                            std::unordered_map<std::string, BinaryNinja::Ref<BinaryNinja::Type>>& types);

// Fast, deterministic parser for normalized SDK C function prototypes into BN FunctionType.
BinaryNinja::Ref<BinaryNinja::Type> parse_sdk_prototype(
    const char* proto, BinaryNinja::Ref<BinaryNinja::CallingConvention> cc,
    const std::unordered_map<std::string, BinaryNinja::Ref<BinaryNinja::Type>>& named_types, bool noreturn = false,
    bool is_syscall = false, uint32_t syscall_id = 0);

}  // namespace ps2psp::platform
