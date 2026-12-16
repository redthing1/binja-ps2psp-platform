#include "abi/ps2_cc.hpp"
#include "abi/psp_cc.hpp"
#include "analysis/workflows.hpp"
#include "binaryninjaapi.h"
#include "loader/elf_recognizer.hpp"
#include "loader/ps2_vu_view.hpp"
#include "mips/mips_arch.hpp"
#include "platform/ps2_ee.hpp"
#include "platform/ps2_iop.hpp"
#include "platform/ps2_vu.hpp"
#include "platform/psp.hpp"
#include "render/ps2_renderers.hpp"
#include "render/psp_renderers.hpp"
#include "vu/vu_arch.hpp"

using namespace BinaryNinja;

extern "C" {

BN_DECLARE_CORE_ABI_VERSION

BINARYNINJAPLUGIN void CorePluginDependencies() {
  AddOptionalPluginDependency("view_elf");
  // Optional load-order hint so our EM_MIPS ELF recognizer registers after stock arch_mips when present.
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

  ps2psp::abi::register_ps2_calling_conventions(ee, iop, vu);
  ps2psp::abi::register_psp_calling_conventions(psp);

  auto ee_plat = ps2psp::platform::register_ps2_ee_platform(ee);
  ps2psp::platform::register_ps2_iop_platform(iop);
  auto [vu0_plat, vu1_plat] = ps2psp::platform::register_ps2_vu_platforms(vu);
  (void) vu0_plat;
  ps2psp::platform::register_psp_platform(psp);

  if (ee_plat && vu1_plat) {
    ee_plat->AddRelatedPlatform(vu, vu1_plat);
  }

  ps2psp::loader::register_ps2_vu_view();
  ps2psp::loader::register_elf_recognizers();

  ps2psp::render::register_psp_renderers();
  ps2psp::render::register_ps2_renderers();
  if (!ps2psp::analysis::register_workflows()) {
    LogError("PS2/PSP Platform failed to register analysis workflows.");
    return false;
  }

  return true;
}

}  // extern "C"
