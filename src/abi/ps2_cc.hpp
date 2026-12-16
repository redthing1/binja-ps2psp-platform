#pragma once

#include "binaryninjaapi.h"

namespace ps2psp::abi {

void register_ps2_calling_conventions(BinaryNinja::Architecture* r5900_arch,
                                      BinaryNinja::Architecture* iop_arch,
                                      BinaryNinja::Architecture* vu_arch);

}  // namespace ps2psp::abi
