#include "binaryninjaapi.h"
#include "mips/mips_arch.hpp"
#include "vu/vu_arch.hpp"

using namespace BinaryNinja;

extern "C" {

BN_DECLARE_CORE_ABI_VERSION

BINARYNINJAPLUGIN void CorePluginDependencies() {
  AddOptionalPluginDependency("view_elf");
  AddOptionalPluginDependency("arch_mips");
}

BINARYNINJAPLUGIN bool CorePluginInit() {
  auto* iop = new ps2psp::mips::MipsArchitecture(ps2psp::mips::MipsProfile::R3000A);
  auto* ee = new ps2psp::mips::MipsArchitecture(ps2psp::mips::MipsProfile::R5900);
  auto* psp = new ps2psp::mips::MipsArchitecture(ps2psp::mips::MipsProfile::Allegrex);
  auto* vu = new ps2psp::vu::VuArchitecture();

  Architecture::Register(iop);
  Architecture::Register(ee);
  Architecture::Register(psp);
  Architecture::Register(vu);

  return true;
}

}  // extern "C"
