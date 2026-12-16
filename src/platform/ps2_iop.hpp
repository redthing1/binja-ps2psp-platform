#pragma once

#include "binaryninjaapi.h"

namespace ps2psp::platform {

BinaryNinja::Ref<BinaryNinja::Platform> register_ps2_iop_platform(BinaryNinja::Architecture* iop_arch);

}  // namespace ps2psp::platform
