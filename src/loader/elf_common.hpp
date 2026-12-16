#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "binaryninjaapi.h"

namespace ps2psp::loader {

constexpr uint16_t kElfEtExec = 2;
constexpr uint16_t kElfEtSceIopRelExec = 0xFF80;
constexpr uint16_t kElfEtSceIopRelExec2 = 0xFF81;
constexpr uint16_t kElfEtSceEeRelExec = 0xFF90;
constexpr uint16_t kElfEtSceEeRelExec2 = 0xFF91;
constexpr uint16_t kElfEtScePrx = 0xFFA0;
constexpr uint16_t kElfEmMips = 8;

constexpr uint32_t kPtLoad = 1;
constexpr uint32_t kPtMipsReginfo = 0x70000000;
constexpr uint32_t kPtSceIopMod = 0x70000080;
constexpr uint32_t kPtPspRel1 = 0x700000A0;
constexpr uint32_t kPtPspRel2 = 0x700000A1;

constexpr uint32_t kShtSymtab = 2;
constexpr uint32_t kShtStrtab = 3;
constexpr uint32_t kShtRela = 4;
constexpr uint32_t kShtNobits = 8;
constexpr uint32_t kShtRel = 9;
constexpr uint32_t kShtMipsReginfo = 0x70000006;
constexpr uint32_t kShtSceIopMod = 0x70000080;
constexpr uint32_t kShtPspRel1 = 0x700000A0;
constexpr uint32_t kShtPspRel2 = 0x700000A1;
constexpr uint32_t kShtDvpOvlytab = 0x7FFFF420;
constexpr uint32_t kShtDvpOverlay = 0x7FFFF421;

constexpr uint32_t kShfWrite = 0x1;
constexpr uint32_t kShfAlloc = 0x2;
constexpr uint32_t kShfExecinstr = 0x4;

constexpr uint32_t kPfX = 0x1;
constexpr uint32_t kPfW = 0x2;
constexpr uint32_t kPfR = 0x4;

struct Elf32Ehdr {
  uint16_t e_type = 0;
  uint16_t e_machine = 0;
  uint32_t e_version = 0;
  uint32_t e_entry = 0;
  uint32_t e_phoff = 0;
  uint32_t e_shoff = 0;
  uint32_t e_flags = 0;
  uint16_t e_ehsize = 0;
  uint16_t e_phentsize = 0;
  uint16_t e_phnum = 0;
  uint16_t e_shentsize = 0;
  uint16_t e_shnum = 0;
  uint16_t e_shstrndx = 0;
};

struct Elf32Phdr {
  uint32_t p_type = 0;
  uint32_t p_offset = 0;
  uint32_t p_vaddr = 0;
  uint32_t p_paddr = 0;
  uint32_t p_filesz = 0;
  uint32_t p_memsz = 0;
  uint32_t p_flags = 0;
  uint32_t p_align = 0;
};

struct Elf32Shdr {
  std::string name;
  uint32_t sh_name = 0;
  uint32_t sh_type = 0;
  uint32_t sh_flags = 0;
  uint32_t sh_addr = 0;
  uint32_t sh_offset = 0;
  uint32_t sh_size = 0;
  uint32_t sh_link = 0;
  uint32_t sh_info = 0;
  uint32_t sh_addralign = 0;
  uint32_t sh_entsize = 0;
};

struct Elf32Sym {
  std::string name;
  uint32_t st_value = 0;
  uint32_t st_size = 0;
  uint8_t st_info = 0;
  uint8_t st_other = 0;
  uint16_t st_shndx = 0;

  uint8_t type() const { return st_info & 0x0Fu; }
  uint8_t bind() const { return st_info >> 4; }
};

struct Elf32Image {
  Elf32Ehdr ehdr;
  std::vector<Elf32Phdr> phdrs;
  std::vector<Elf32Shdr> shdrs;
  std::vector<Elf32Sym> syms;

  const Elf32Shdr* find_section(const std::string& name) const;
  const Elf32Phdr* find_phdr(uint32_t p_type) const;
  bool file_off_to_vaddr(uint64_t file_off, uint64_t& out_vaddr) const;
  bool vaddr_to_file_off(uint64_t vaddr, uint64_t& out_file_off) const;
};

struct AddrRange {
  uint64_t start = 0;
  uint64_t end = 0;
};

struct SectionPermRange {
  uint64_t start = 0;
  uint64_t end = 0;
  uint32_t bn_flags = 0;
};

inline uint16_t rd_u16_le(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}
inline uint32_t rd_u32_le(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}
inline void wr_u32_le(uint8_t* p, uint32_t v) {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}
inline int32_t sext16(uint32_t v) { return static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFFu)); }

// Fast header-only ELF32 LE check for BinaryViewType::IsTypeValidForData.
bool parse_elf32_ehdr(BinaryNinja::BinaryView* raw, Elf32Ehdr& out);

// Full bounds-checked ELF32 LE parser (ehdr, phdrs, shdrs + names, optional .symtab).
bool parse_elf32(BinaryNinja::BinaryView* raw, Elf32Image& out, bool parse_syms = true);

// Convert ELF PF_R/W/X flags to BN Segment flags.
uint32_t elf_pf_to_bn_flags(uint32_t pf);

// Convert ELF section SHF_* flags to precise BN Segment flags.
uint32_t elf_shf_to_bn_flags(uint32_t sh_flags, bool force_ro_non_code = false);

// Map a PT_LOAD segment into `view`, splitting file-backed ranges by per-section permissions
// (`sec_perms`) so .text stays RX (non-writable for switch-table recovery), .rodata/.vutext stay R
// (non-writable, non-executable), and .data stays RW (non-executable so linear sweep skips data).
// If `relocated_data` is non-null (size == ph.p_filesz), maps backed by MemoryMap::AddDataMemoryRegion;
// otherwise maps backed directly by the parent Raw file via AddAutoSegment.
void map_pt_load_with_sections(BinaryNinja::BinaryView* view, const Elf32Phdr& ph, uint64_t vaddr_base,
                               const std::vector<SectionPermRange>& sec_perms, const std::string& region_prefix,
                               const std::vector<uint8_t>* relocated_data = nullptr);

// Add an unbacked RAM / MMIO segment only if it does not overlap existing mapped segments.
void add_unbacked_region_if_free(BinaryNinja::BinaryView* view, const std::string& sec_name, uint64_t start,
                                 uint64_t length, uint32_t seg_flags, BNSectionSemantics semantics);

// Remove all existing auto-segments and auto-sections (used when finalizing an ELF view cleanly).
// When `clear_auto_syms_and_funcs` is true (fresh, non-.bndb ELF finalization), also clears
// pre-finalization functions, auto symbols, and auto data variables left at un-rebased addresses
// by stock ElfView::Init().
void clear_auto_segments_and_sections(BinaryNinja::BinaryView* view, bool clear_auto_syms_and_funcs = false);

// Prune any analysis functions, auto symbols, and auto data variables pointing to unmapped addresses
// (e.g. ghost un-rebased `_start` / `.ctors` re-created by stock ElfView::Init() on .bndb reopen).
void prune_unmapped_auto_artifacts(BinaryNinja::BinaryView* view);

// Import non-empty ELF STT_FUNC / STT_OBJECT symbols into `view`.
void import_elf_symbols(BinaryNinja::BinaryView* view, BinaryNinja::Platform* plat, const Elf32Image& elf,
                        uint64_t rebase, const std::vector<AddrRange>& non_code_ranges = {});

void import_elf_symbols(BinaryNinja::BinaryView* view, BinaryNinja::Platform* plat, const Elf32Image& elf,
                        const std::function<uint64_t(uint32_t)>& rebase_fn,
                        const std::vector<AddrRange>& non_code_ranges = {});

}  // namespace ps2psp::loader
