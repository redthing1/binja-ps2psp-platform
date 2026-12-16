#include "loader/elf_recognizer.hpp"

#include "loader/elf_common.hpp"
#include "loader/ps2_ee_view.hpp"
#include "loader/ps2_iop_view.hpp"
#include "loader/psp_view.hpp"

using namespace BinaryNinja;

namespace ps2psp::loader {

void register_elf_recognizers() {
  Ref<BinaryViewType> elf = BinaryViewType::GetByName("ELF");
  if (!elf) return;

  // Register on EM_MIPS (8), LittleEndian so PS2 EE, PS2 IOP IRX, and PSP ELF/PRX images open directly
  // in Binary Ninja's ELF view with the matching platform (taking precedence over stock arch_mips).
  elf->RegisterPlatformRecognizer(kElfEmMips, LittleEndian, [](BinaryView* view, Metadata*) -> Ref<Platform> {
    if (!view) return nullptr;
    Ref<BinaryView> raw = view->GetParentView();
    if (!raw) raw = view;
    Elf32Ehdr ehdr;
    if (!parse_elf32_ehdr(raw, ehdr) || ehdr.e_machine != kElfEmMips) return nullptr;

    const uint8_t mach = static_cast<uint8_t>((ehdr.e_flags >> 16) & 0xFFu);
    if (ehdr.e_type == kElfEtSceEeRelExec || ehdr.e_type == kElfEtSceEeRelExec2 || mach == 0x92u) {
      return Platform::GetByName("ps2-ee");
    }
    if (ehdr.e_type == kElfEtSceIopRelExec || ehdr.e_type == kElfEtSceIopRelExec2) {
      return Platform::GetByName("ps2-iop");
    }
    if (ehdr.e_type == kElfEtScePrx || mach == 0xA2u) {
      return Platform::GetByName("psp-allegrex");
    }
    Elf32Image img;
    if (parse_elf32(raw, img, false)) {
      if (img.find_phdr(kPtSceIopMod)) return Platform::GetByName("ps2-iop");
      if (img.find_section(".rodata.sceModuleInfo")) return Platform::GetByName("psp-allegrex");
    }
    return nullptr;
  });

  // Finalize ELF views recognized as ps2-ee / ps2-iop / psp-allegrex (PRX/IRX relocations, RO section
  // splitting, .vutext guard, _gp, Scratchpad/VRAM/MMIO, SDK types, NID/IOP/DVP tables, .bndb persistence).
  BinaryViewType::RegisterBinaryViewFinalizationEvent([](BinaryView* view) {
    if (!view || view->GetTypeName() != "ELF") return;
    Ref<Platform> plat = view->GetDefaultPlatform();
    if (!plat) return;
    const std::string pname = plat->GetName();
    if (pname == "ps2-ee") {
      populate_ps2_ee_view(view);
    } else if (pname == "ps2-iop") {
      populate_ps2_iop_view(view);
    } else if (pname == "psp-allegrex") {
      populate_psp_view(view);
    }
  });
}

}  // namespace ps2psp::loader
