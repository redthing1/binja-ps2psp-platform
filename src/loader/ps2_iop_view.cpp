#include "loader/ps2_iop_view.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <string>
#include <vector>

#include "data/mmio_tables.hpp"
#include "data/ps2_iop_ordinals.hpp"
#include "loader/elf_common.hpp"

using namespace BinaryNinja;

namespace ps2psp::loader {

namespace {

constexpr uint32_t kIopImportMagic = 0x41E00000u;
constexpr uint32_t kIopExportMagic = 0x41C00000u;

constexpr uint8_t kRMipsNone = 0;
constexpr uint8_t kRMips16 = 1;
constexpr uint8_t kRMips32 = 2;
constexpr uint8_t kRMips26 = 4;
constexpr uint8_t kRMipsHi16 = 5;
constexpr uint8_t kRMipsLo16 = 6;
constexpr uint8_t kRMipsSceMhi16 = 250;
constexpr uint8_t kRMipsSceAddend = 251;

struct IopModInfo {
  bool valid = false;
  uint32_t mod_id = 0xFFFFFFFFu;
  uint32_t entry = 0xFFFFFFFFu;
  uint32_t gp = 0;
  uint32_t text_size = 0;
  uint32_t data_size = 0;
  uint32_t bss_size = 0;
  uint16_t version = 0;
  std::string modname;
};

bool is_ps2_iop_irx(BinaryView* raw) {
  Elf32Ehdr ehdr;
  if (!parse_elf32_ehdr(raw, ehdr)) return false;
  if (ehdr.e_machine != kElfEmMips) return false;
  if (ehdr.e_type == kElfEtSceIopRelExec || ehdr.e_type == kElfEtSceIopRelExec2) return true;
  // Also accept an ELF32 LE MIPS binary carrying PT_SCE_IOPMOD (0x70000080).
  if (ehdr.e_phoff > 0 && ehdr.e_phnum > 0 && ehdr.e_phentsize >= 32) {
    const uint64_t need = static_cast<uint64_t>(ehdr.e_phnum) * ehdr.e_phentsize;
    if (ehdr.e_phoff <= raw->GetLength() && need <= raw->GetLength() - ehdr.e_phoff) {
      DataBuffer buf = raw->ReadBuffer(ehdr.e_phoff, need);
      const auto* p = static_cast<const uint8_t*>(buf.GetData());
      for (uint16_t i = 0; i < ehdr.e_phnum; ++i) {
        if (rd_u32_le(p + static_cast<size_t>(i) * ehdr.e_phentsize) == kPtSceIopMod) return true;
      }
    }
  }
  return false;
}

IopModInfo parse_iopmod(BinaryView* raw, const Elf32Image& elf) {
  IopModInfo info;
  uint64_t off = 0;
  uint64_t sz = 0;
  if (const auto* ph = elf.find_phdr(kPtSceIopMod); ph && ph->p_filesz >= 26) {
    off = ph->p_offset;
    sz = ph->p_filesz;
  } else if (const auto* sh = elf.find_section(".iopmod"); sh && sh->sh_size >= 26) {
    off = sh->sh_offset;
    sz = sh->sh_size;
  } else {
    for (const auto& s : elf.shdrs) {
      if (s.sh_type == kShtSceIopMod && s.sh_size >= 26) {
        off = s.sh_offset;
        sz = s.sh_size;
        break;
      }
    }
  }
  if (sz < 26 || off > raw->GetLength() || sz > raw->GetLength() - off) return info;

  DataBuffer buf = raw->ReadBuffer(off, std::min<uint64_t>(sz, 256));
  const auto* p = static_cast<const uint8_t*>(buf.GetData());
  if (buf.GetLength() < 26) return info;

  info.valid = true;
  info.mod_id = rd_u32_le(p + 0);
  info.entry = rd_u32_le(p + 4);
  info.gp = rd_u32_le(p + 8);
  info.text_size = rd_u32_le(p + 12);
  info.data_size = rd_u32_le(p + 16);
  info.bss_size = rd_u32_le(p + 20);
  info.version = rd_u16_le(p + 24);
  const size_t name_max = buf.GetLength() - 26;
  const char* np = reinterpret_cast<const char*>(p + 26);
  const void* nul = std::memchr(np, '\0', name_max);
  info.modname.assign(np, nul ? static_cast<size_t>(static_cast<const char*>(nul) - np) : name_max);
  return info;
}

bool is_printable_lib8(const uint8_t* p, std::string& out) {
  out.clear();
  bool seen_nul = false;
  for (int i = 0; i < 8; ++i) {
    if (p[i] == 0) {
      seen_nul = true;
      continue;
    }
    if (seen_nul) return false;
    if (p[i] < 0x20 || p[i] > 0x7E) return false;
    out.push_back(static_cast<char>(p[i]));
  }
  return !out.empty();
}

void apply_irx_relocations(BinaryView* raw, const Elf32Image& elf, uint32_t base, uint32_t load_vaddr,
                           std::vector<uint8_t>& image) {
  const uint64_t file_len = raw->GetLength();
  const uint32_t delta = base - load_vaddr;
  if (delta == 0) return;

  for (const auto& sh : elf.shdrs) {
    if (sh.sh_type != kShtRel || sh.sh_size < 8) continue;
    const uint32_t entsize = (sh.sh_entsize >= 8) ? sh.sh_entsize : 8u;
    if (sh.sh_offset > file_len || sh.sh_size > file_len - sh.sh_offset) continue;
    // Skip relocation sections targeting non-SHF_ALLOC sections (e.g., debug).
    if (sh.sh_info < elf.shdrs.size() && !(elf.shdrs[sh.sh_info].sh_flags & kShfAlloc)) continue;

    DataBuffer rbuf = raw->ReadBuffer(sh.sh_offset, sh.sh_size);
    const auto* rp = static_cast<const uint8_t*>(rbuf.GetData());
    const size_t count = rbuf.GetLength() / entsize;

    // Pending HI16 offsets awaiting their paired LO16 (handles multiple HI16s sharing one LO16).
    std::vector<uint32_t> pending_hi16;

    for (size_t i = 0; i < count; ++i) {
      const uint32_t r_off = rd_u32_le(rp + i * entsize + 0);
      const uint32_t r_info = rd_u32_le(rp + i * entsize + 4);
      const uint8_t r_type = static_cast<uint8_t>(r_info & 0xFFu);

      if (r_type == kRMipsNone || r_type == kRMipsSceAddend) continue;

      // R_MIPSSCE_MHI16 (250) + paired R_MIPSSCE_ADDEND (251): chained `lui` linked list!
      if (r_type == kRMipsSceMhi16) {
        uint32_t addend = 0;
        if (i + 1 < count && (rd_u32_le(rp + (i + 1) * entsize + 4) & 0xFFu) == kRMipsSceAddend) {
          addend = rd_u32_le(rp + (i + 1) * entsize + 0);
          ++i;
        }
        const uint32_t full = base + addend;
        const uint16_t hi16 = static_cast<uint16_t>((full + 0x8000u) >> 16);
        int64_t cur_off = static_cast<int64_t>(r_off);
        // Guard loop count to avoid infinite loops on malformed input.
        for (int guard = 0; guard < 4096; ++guard) {
          if (cur_off < 0 || static_cast<uint64_t>(cur_off) + 4 > image.size()) break;
          const uint32_t word = rd_u32_le(image.data() + cur_off);
          const int32_t link_insns = sext16(word & 0xFFFFu);
          wr_u32_le(image.data() + cur_off, (word & 0xFFFF0000u) | hi16);
          if (link_insns == 0) break;
          cur_off += static_cast<int64_t>(link_insns) * 4;
        }
        continue;
      }

      if (r_off + 4 > image.size()) continue;
      uint32_t word = rd_u32_le(image.data() + r_off);

      switch (r_type) {
        case kRMips16: {
          const uint32_t v = static_cast<uint32_t>(sext16(word & 0xFFFFu)) + delta;
          wr_u32_le(image.data() + r_off, (word & 0xFFFF0000u) | (v & 0xFFFFu));
          break;
        }
        case kRMips32:
          wr_u32_le(image.data() + r_off, word + delta);
          break;
        case kRMips26: {
          const uint32_t tgt = ((word & 0x03FFFFFFu) + (delta >> 2)) & 0x03FFFFFFu;
          wr_u32_le(image.data() + r_off, (word & 0xFC000000u) | tgt);
          break;
        }
        case kRMipsHi16:
          pending_hi16.push_back(r_off);
          break;
        case kRMipsLo16: {
          const int32_t orig_lo = sext16(word & 0xFFFFu);
          for (uint32_t hi_off : pending_hi16) {
            if (hi_off + 4 > image.size()) continue;
            const uint32_t hw = rd_u32_le(image.data() + hi_off);
            const uint32_t orig_full = ((hw & 0xFFFFu) << 16) + static_cast<uint32_t>(orig_lo);
            const uint32_t new_full = orig_full + delta;
            const uint16_t new_hi = static_cast<uint16_t>((new_full + 0x8000u) >> 16);
            wr_u32_le(image.data() + hi_off, (hw & 0xFFFF0000u) | new_hi);
          }
          pending_hi16.clear();
          const uint16_t new_lo = static_cast<uint16_t>((word + delta) & 0xFFFFu);
          wr_u32_le(image.data() + r_off, (word & 0xFFFF0000u) | new_lo);
          break;
        }
        default:
          break;
      }
    }
  }
}

class Ps2IopBinaryView final : public BinaryView {
  uint64_t m_entry = 0;

 public:
  explicit Ps2IopBinaryView(BinaryView* data) : BinaryView("PS2 IOP IRX", data->GetFile(), data) {}

  bool Init() override { return populate_ps2_iop_view(this, false, m_entry); }

  bool PerformIsExecutable() const override { return true; }
  uint64_t PerformGetEntryPoint() const override { return m_entry; }
  BNEndianness PerformGetDefaultEndianness() const override { return LittleEndian; }
  size_t PerformGetAddressSize() const override { return 4; }
};

class Ps2IopBinaryViewType final : public BinaryViewType {
 public:
  Ps2IopBinaryViewType() : BinaryViewType("PS2 IOP IRX", "PS2 IOP IRX") {}

  Ref<BinaryView> Create(BinaryView* data) override { return new Ps2IopBinaryView(data); }

  bool IsTypeValidForData(BinaryView* data) override { return is_ps2_iop_irx(data); }
};

}  // namespace

bool populate_ps2_iop_view(BinaryView* view, bool clear_existing, uint64_t& out_entry) {
  if (!view) return false;
  const bool backed = view->GetFile() && view->GetFile()->IsBackedByDatabase(view->GetTypeName());
  Ref<BinaryView> raw = view->GetParentView();
  if (!raw) return false;

  Elf32Image elf;
  if (!parse_elf32(raw, elf, !backed)) return false;

  Ref<Architecture> arch = Architecture::GetByName("ps2-iop");
  Ref<Platform> plat = Platform::GetByName("ps2-iop");
  if (!arch || !plat) return false;

  if (!clear_existing) {
    view->SetDefaultArchitecture(arch);
    view->SetDefaultPlatform(plat);
  } else {
    clear_auto_segments_and_sections(view);
  }

  const IopModInfo mod = parse_iopmod(raw, elf);
  const Elf32Phdr* load = elf.find_phdr(kPtLoad);
  if (!load || load->p_memsz == 0) return false;

  // Rebase relocatable IRX (p_vaddr == 0) cleanly to 0x00010000 so NULL pointers remain distinct.
  const uint32_t base = (load->p_vaddr == 0) ? 0x00010000u : load->p_vaddr;
  const uint32_t rebase = base - load->p_vaddr;

  std::vector<uint8_t> image;
  if (load->p_filesz > 0) {
    DataBuffer fbuf = raw->ReadBuffer(load->p_offset, load->p_filesz);
    image.assign(static_cast<const uint8_t*>(fbuf.GetData()),
                 static_cast<const uint8_t*>(fbuf.GetData()) + fbuf.GetLength());
    if (image.size() < load->p_filesz) image.resize(load->p_filesz, 0);
    apply_irx_relocations(raw, elf, base, load->p_vaddr, image);
  }

  // Collect read-only section ranges (.rodata*, .lit4, .lit8) so switch tables resolve cleanly.
  std::vector<AddrRange> ro_ranges;
  for (const auto& sh : elf.shdrs) {
    if (sh.sh_size == 0 || !(sh.sh_flags & kShfAlloc)) continue;
    if (sh.name.rfind(".rodata", 0) == 0 || !(sh.sh_flags & (kShfWrite | kShfExecinstr))) {
      const uint64_t s = static_cast<uint64_t>(sh.sh_addr) + rebase;
      ro_ranges.push_back({s, s + sh.sh_size});
    }
  }

  // Always rebuild relocated MemoryMap regions, sections, and MMIO segments (required on .bndb reopen too!).
  map_pt_load_splitting_ro(view, *load, base, ro_ranges, "iop_seg0", &image);

  bool created_sections = false;
  for (const auto& sh : elf.shdrs) {
    if (sh.name.empty() || sh.sh_size == 0 || !(sh.sh_flags & kShfAlloc)) continue;
    const uint64_t s = static_cast<uint64_t>(sh.sh_addr) + rebase;
    BNSectionSemantics sem = ReadOnlyDataSectionSemantics;
    if (sh.sh_flags & kShfExecinstr) sem = ReadOnlyCodeSectionSemantics;
    else if ((sh.sh_flags & kShfWrite) || sh.sh_type == kShtNobits) sem = ReadWriteDataSectionSemantics;
    view->AddAutoSection(sh.name, s, sh.sh_size, sem);
    created_sections = true;
  }
  if (!created_sections && mod.valid) {
    uint64_t cur = base;
    if (mod.text_size > 0) {
      view->AddAutoSection(".text", cur, mod.text_size, ReadOnlyCodeSectionSemantics);
      cur += mod.text_size;
    }
    if (mod.data_size > 0) {
      view->AddAutoSection(".data", cur, mod.data_size, ReadWriteDataSectionSemantics);
      cur += mod.data_size;
    }
    if (mod.bss_size > 0) {
      view->AddAutoSection(".bss", cur, mod.bss_size, ReadWriteDataSectionSemantics);
    }
  }

  add_unbacked_region_if_free(view, "IOP_SIF", 0x1D000000, 0x100,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);
  add_unbacked_region_if_free(view, "IOP_CDVD", 0x1F402000, 0x100,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);
  add_unbacked_region_if_free(view, "IOP_IO", 0x1F801000, 0x8000,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);
  add_unbacked_region_if_free(view, "IOP_SPU2", 0x1F900000, 0x1000,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);
  add_unbacked_region_if_free(view, "IOP_CACHE", 0xFFFE0100, 0x100,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);

  out_entry = 0;
  if (mod.valid && mod.entry != 0xFFFFFFFFu) {
    out_entry = static_cast<uint64_t>(base) + mod.entry;
  } else if (elf.ehdr.e_entry != 0) {
    out_entry = static_cast<uint64_t>(elf.ehdr.e_entry) + rebase;
  }
  if (backed) return true;

  if (mod.valid) {
    if (mod.gp != 0 && mod.gp != 0xFFFFFFFFu) {
      view->StoreMetadata("ps2psp.gp", new Metadata(static_cast<uint64_t>(base + mod.gp)));
    }
    if (!mod.modname.empty()) {
      view->StoreMetadata("ps2psp.iop_module_name", new Metadata(mod.modname));
    }
    view->StoreMetadata("ps2psp.iop_module_version", new Metadata(static_cast<uint64_t>(mod.version)));
  }

  data::apply_mmio_table(view, data::ps2_iop_mmio_begin(), data::ps2_iop_mmio_end());
  import_elf_symbols(view, plat, elf, rebase);

  if (out_entry != 0 && view->IsValidOffset(out_entry)) {
    view->StoreMetadata("ps2psp.entry", new Metadata(out_entry));
    view->DefineAutoSymbol(new Symbol(FunctionSymbol, "_start", out_entry));
    view->AddEntryPointForAnalysis(plat, out_entry);
  }

  resolve_iop_irx_tables(view, plat);
  return true;
}

void resolve_iop_irx_tables(BinaryView* view, Platform* plat) {
  if (!view || !plat) return;

  // Fetch ps2-iop-sdk TypeLibrary for automatic function prototyping!
  Ref<TypeLibrary> sdk_tl;
  auto libs = plat->GetTypeLibrariesByName("ps2-iop-sdk");
  if (!libs.empty()) sdk_tl = libs[0];
  Ref<Type> lib_hdr_ty;
  if (sdk_tl) {
    if (Ref<Type> raw_ty = sdk_tl->GetNamedType(QualifiedName("iop_library_t"))) {
      QualifiedName qn("iop_library_t");
      if (!view->GetTypeByName(qn)) {
        view->DefineType(Type::GenerateAutoTypeId("ps2psp", qn), qn, raw_ty);
      }
      lib_hdr_ty = Type::NamedType(view, qn);
    }
  }

  for (const auto& seg : view->GetSegments()) {
    const uint64_t seg_len = seg->GetLength();
    if (seg_len < 24 || seg_len > 0x01000000) continue;
    const uint64_t start = seg->GetStart();
    DataBuffer buf = view->ReadBuffer(start, static_cast<size_t>(seg_len));
    if (buf.GetLength() < 24) continue;
    const auto* p = static_cast<const uint8_t*>(buf.GetData());

    for (size_t off = 0; off + 24 <= buf.GetLength(); off += 4) {
      const uint32_t magic = rd_u32_le(p + off);
      if (magic != kIopImportMagic && magic != kIopExportMagic) continue;

      std::string lib8;
      if (!is_printable_lib8(p + off + 12, lib8)) continue;
      const uint64_t hdr_addr = start + off;

      if (magic == kIopImportMagic) {
        // Verify at least one 8-byte import stub (`jr $ra; addiu $zero, $zero, ord`) follows!
        if (off + 28 > buf.GetLength()) continue;
        const uint32_t w0 = rd_u32_le(p + off + 20);
        const uint32_t w1 = rd_u32_le(p + off + 24);
        if (w0 != 0x03E00008u || (w1 & 0xFFFF0000u) != 0x24000000u) continue;

        view->DefineAutoSymbol(new Symbol(DataSymbol, "iop_import_" + lib8, hdr_addr));
        if (lib_hdr_ty) {
          view->DefineDataVariable(hdr_addr, Confidence<Ref<Type>>(lib_hdr_ty, BN_DEFAULT_CONFIDENCE));
        }

        for (size_t so = off + 20; so + 8 <= buf.GetLength(); so += 8) {
          const uint32_t i0 = rd_u32_le(p + so);
          const uint32_t i1 = rd_u32_le(p + so + 4);
          if (i0 == 0 && i1 == 0) break;
          if (i0 != 0x03E00008u || (i1 & 0xFFFF0000u) != 0x24000000u) break;
          const uint16_t ordinal = static_cast<uint16_t>(i1 & 0xFFFFu);
          const uint64_t stub_addr = start + so;

          std::string fname;
          if (const auto* e = data::lookup_ps2_iop_ordinal(lib8, ordinal)) {
            fname = e->name;
          } else {
            fname = lib8 + "_ord_" + std::to_string(ordinal);
          }

          Ref<Symbol> sym = new Symbol(ImportedFunctionSymbol, fname, stub_addr);
          view->DefineAutoSymbol(sym);
          Ref<Type> fty = sdk_tl ? sdk_tl->GetNamedObject(QualifiedName(fname)) : nullptr;
          Ref<Function> fn = view->AddFunctionForAnalysis(plat, stub_addr, false, fty);
          if (!fn) fn = view->GetAnalysisFunction(plat, stub_addr);
          if (fn && fty) fn->ApplyImportedTypes(sym, fty);
        }
      } else {
        // Export table (0x41C00000): 20-byte header followed by NUL-terminated u32 function pointers.
        view->DefineAutoSymbol(new Symbol(DataSymbol, "iop_export_" + lib8, hdr_addr));
        if (lib_hdr_ty) {
          view->DefineDataVariable(hdr_addr, Confidence<Ref<Type>>(lib_hdr_ty, BN_DEFAULT_CONFIDENCE));
        }
        uint16_t ord_idx = 0;
        for (size_t eo = off + 20; eo + 4 <= buf.GetLength(); eo += 4, ++ord_idx) {
          const uint32_t fptr = rd_u32_le(p + eo);
          if (fptr == 0) break;
          if (!view->IsValidOffset(fptr) || !view->IsOffsetExecutable(fptr)) {
            if (ord_idx == 0) break;
            continue;
          }
          if (ord_idx == 0) {
            if (!view->GetSymbolByAddress(fptr)) {
              view->DefineAutoSymbol(new Symbol(FunctionSymbol, "_start", fptr));
            }
            view->AddFunctionForAnalysis(plat, fptr);
          } else if (ord_idx >= 4) {
            std::string ename;
            if (const auto* e = data::lookup_ps2_iop_ordinal(lib8, ord_idx)) {
              ename = e->name;
            } else {
              ename = lib8 + "_export_" + std::to_string(ord_idx);
            }
            if (!view->GetSymbolByAddress(fptr)) {
              view->DefineAutoSymbol(new Symbol(FunctionSymbol, ename, fptr));
            }
            Ref<Type> fty = sdk_tl ? sdk_tl->GetNamedObject(QualifiedName(ename)) : nullptr;
            Ref<Function> fn = view->AddFunctionForAnalysis(plat, fptr, false, fty);
            if (!fn) fn = view->GetAnalysisFunction(plat, fptr);
            if (fn && fty) fn->SetAutoType(fty);
          }
        }
      }
    }
  }
}

void register_ps2_iop_view() { BinaryViewType::Register(new Ps2IopBinaryViewType()); }

}  // namespace ps2psp::loader
