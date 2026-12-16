#pragma once

#include <utility>

#include "binaryninjaapi.h"

namespace ps2psp::platform {

std::pair<BinaryNinja::Ref<BinaryNinja::Platform>, BinaryNinja::Ref<BinaryNinja::Platform>> register_ps2_vu_platforms(
    BinaryNinja::Architecture* vu_arch);

}  // namespace ps2psp::platform
