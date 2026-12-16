#pragma once

#include "binaryninjaapi.h"

namespace ps2psp::platform {

BinaryNinja::Ref<BinaryNinja::Platform> register_ps2_ee_platform(BinaryNinja::Architecture* r5900_arch);

}  // namespace ps2psp::platform
