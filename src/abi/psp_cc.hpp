#pragma once

#include "binaryninjaapi.h"

namespace ps2psp::abi {

void register_psp_calling_conventions(BinaryNinja::Architecture* allegrex_arch);

}  // namespace ps2psp::abi
