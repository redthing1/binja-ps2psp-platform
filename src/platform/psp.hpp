#pragma once

#include "binaryninjaapi.h"

namespace ps2psp::platform {

BinaryNinja::Ref<BinaryNinja::Platform> register_psp_platform(BinaryNinja::Architecture* allegrex_arch);

}  // namespace ps2psp::platform
