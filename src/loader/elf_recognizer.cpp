#include "loader/elf_recognizer.hpp"

#include "loader/elf_common.hpp"

using namespace BinaryNinja;

namespace ps2psp::loader {

void register_elf_recognizers() {
  Ref<BinaryViewType> elf = BinaryViewType::GetByName("ELF");
  if (!elf) return;

  // Register on EM_MIPS (8), LittleEndian — takes priority over stock arch_mips (altArchId 0x10008)
  // when an analyst explicitly forces stock "ELF" view on a PS2 EE, PS2 IOP, or PSP binary.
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
    // Check program/section headers for PT_SCE_IOPMOD or .rodata.sceModuleInfo
    Elf32Image img;
    if (parse_elf32(raw, img, false)) {
      if (img.find_phdr(kPtSceIopMod)) return Platform::GetByName("ps2-iop");
      if (img.find_section(".rodata.sceModuleInfo")) return Platform::GetByName("psp-allegrex");
    }
    return nullptr;
  });
}

}  // namespace ps2psp::loader
