#include "loader/ps2_iop_view.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <string>
#include <unordered_set>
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
      if (buf.GetLength() >= need) {
        const auto* p = static_cast<const uint8_t*>(buf.GetData());
        for (uint16_t i = 0; i < ehdr.e_phnum; ++i) {
          if (rd_u32_le(p + static_cast<size_t>(i) * ehdr.e_phentsize) == kPtSceIopMod) return true;
        }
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

struct IopLoadedSeg {
  size_t phdr_index = 0;
  uint32_t orig_vaddr = 0;
  uint32_t mapped_vaddr = 0;
  uint32_t filesz = 0;
  uint32_t memsz = 0;
  std::vector<uint8_t> data;
};

bool find_iop_seg_for_orig(const std::vector<IopLoadedSeg>& segs, uint32_t orig_vaddr, size_t& out_si,
                           uint32_t& out_off) {
  for (size_t i = 0; i < segs.size(); ++i) {
    const auto& ls = segs[i];
    if (orig_vaddr >= ls.orig_vaddr && static_cast<uint64_t>(orig_vaddr - ls.orig_vaddr) + 4 <= ls.data.size()) {
      out_si = i;
      out_off = orig_vaddr - ls.orig_vaddr;
      return true;
    }
  }
  return false;
}

void apply_irx_relocations(BinaryView* raw, const Elf32Image& elf,
                           const std::function<uint64_t(uint32_t)>& rebase_vaddr,
                           std::vector<IopLoadedSeg>& segs) {
  const uint64_t file_len = raw->GetLength();
  bool any_rebased = false;
  for (const auto& ls : segs) {
    if (ls.mapped_vaddr != ls.orig_vaddr) {
      any_rebased = true;
      break;
    }
  }
  if (!any_rebased) return;

  for (const auto& sh : elf.shdrs) {
    if (sh.sh_type != kShtRel || sh.sh_size < 8) continue;
    const uint32_t entsize = (sh.sh_entsize >= 8) ? sh.sh_entsize : 8u;
    if (sh.sh_offset > file_len || sh.sh_size > file_len - sh.sh_offset) continue;
    // Skip relocation sections targeting non-SHF_ALLOC sections (e.g., debug), but allow sh_info == 0.
    if (sh.sh_info != 0 && sh.sh_info < elf.shdrs.size() && !(elf.shdrs[sh.sh_info].sh_flags & kShfAlloc)) continue;

    DataBuffer rbuf = raw->ReadBuffer(sh.sh_offset, sh.sh_size);
    const auto* rp = static_cast<const uint8_t*>(rbuf.GetData());
    const size_t count = rbuf.GetLength() / entsize;

    // Pending HI16 (seg_idx, rel_off) pairs awaiting their paired LO16.
    std::vector<std::pair<size_t, uint32_t>> pending_hi16;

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
        const uint32_t full = static_cast<uint32_t>(rebase_vaddr(addend));
        const uint16_t hi16 = static_cast<uint16_t>((full + 0x8000u) >> 16);
        size_t si = 0;
        uint32_t start_off = 0;
        if (!find_iop_seg_for_orig(segs, r_off, si, start_off)) continue;
        auto& image = segs[si].data;
        int64_t cur_off = static_cast<int64_t>(start_off);
        std::unordered_set<int64_t> visited;
        for (int guard = 0; guard < 4096; ++guard) {
          if (cur_off < 0 || static_cast<uint64_t>(cur_off) + 4 > image.size()) break;
          if (!visited.insert(cur_off).second) break;
          const uint32_t word = rd_u32_le(image.data() + cur_off);
          const int32_t link_insns = sext16(word & 0xFFFFu);
          wr_u32_le(image.data() + cur_off, (word & 0xFFFF0000u) | hi16);
          if (link_insns == 0) break;
          cur_off += static_cast<int64_t>(link_insns) * 4;
        }
        continue;
      }

      size_t si = 0;
      uint32_t off = 0;
      if (!find_iop_seg_for_orig(segs, r_off, si, off)) continue;
      auto& image = segs[si].data;
      uint32_t word = rd_u32_le(image.data() + off);

      switch (r_type) {
        case kRMips16: {
          const uint32_t orig_v = static_cast<uint32_t>(sext16(word & 0xFFFFu));
          const uint32_t v = static_cast<uint32_t>(rebase_vaddr(orig_v));
          wr_u32_le(image.data() + off, (word & 0xFFFF0000u) | (v & 0xFFFFu));
          break;
        }
        case kRMips32:
          wr_u32_le(image.data() + off, static_cast<uint32_t>(rebase_vaddr(word)));
          break;
        case kRMips26: {
          const uint32_t orig_tgt = (word & 0x03FFFFFFu) << 2;
          const uint32_t new_tgt = (static_cast<uint32_t>(rebase_vaddr(orig_tgt)) >> 2) & 0x03FFFFFFu;
          wr_u32_le(image.data() + off, (word & 0xFC000000u) | new_tgt);
          break;
        }
        case kRMipsHi16:
          pending_hi16.emplace_back(si, off);
          break;
        case kRMipsLo16: {
          const int32_t orig_lo = sext16(word & 0xFFFFu);
          uint32_t new_full_for_lo = 0;
          bool have_hi = false;
          for (const auto& [hsi, hi_off] : pending_hi16) {
            auto& himg = segs[hsi].data;
            if (hi_off + 4 > himg.size()) continue;
            const uint32_t hw = rd_u32_le(himg.data() + hi_off);
            const uint32_t orig_full = ((hw & 0xFFFFu) << 16) + static_cast<uint32_t>(orig_lo);
            const uint32_t new_full = static_cast<uint32_t>(rebase_vaddr(orig_full));
            new_full_for_lo = new_full;
            have_hi = true;
            const uint16_t new_hi = static_cast<uint16_t>((new_full + 0x8000u) >> 16);
            wr_u32_le(himg.data() + hi_off, (hw & 0xFFFF0000u) | new_hi);
          }
          pending_hi16.clear();
          const uint16_t new_lo = have_hi
                                      ? static_cast<uint16_t>(new_full_for_lo & 0xFFFFu)
                                      : static_cast<uint16_t>(rebase_vaddr(word & 0xFFFFu) & 0xFFFFu);
          wr_u32_le(image.data() + off, (word & 0xFFFF0000u) | new_lo);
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
    clear_auto_segments_and_sections(view, !backed);
  }

  const IopModInfo mod = parse_iopmod(raw, elf);
  const uint64_t raw_len = raw->GetLength();
  std::vector<IopLoadedSeg> segs;
  uint32_t base = 0;
  uint32_t rebase = 0;
  uint64_t next_vaddr = 0;
  for (size_t pi = 0; pi < elf.phdrs.size(); ++pi) {
    const auto& ph = elf.phdrs[pi];
    if (ph.p_type != kPtLoad || ph.p_memsz == 0) continue;
    IopLoadedSeg ls;
    ls.phdr_index = pi;
    ls.orig_vaddr = ph.p_vaddr;
    if (segs.empty()) {
      // Rebase relocatable IRX (p_vaddr == 0) cleanly to 0x00010000 so NULL pointers remain distinct.
      base = (ph.p_vaddr == 0) ? 0x00010000u : ph.p_vaddr;
      rebase = base - ph.p_vaddr;
      ls.mapped_vaddr = base;
      next_vaddr = static_cast<uint64_t>(base) + ph.p_memsz;
    } else {
      const uint32_t align = (ph.p_align > 1 && ph.p_align <= 0x100000u &&
                              (ph.p_align & (ph.p_align - 1u)) == 0)
                                 ? ph.p_align
                                 : 16u;
      const uint64_t cand = static_cast<uint64_t>(ph.p_vaddr) + rebase;
      const uint64_t aligned_next = (next_vaddr + (align - 1u)) & ~static_cast<uint64_t>(align - 1u);
      const uint64_t mapped = (cand >= next_vaddr) ? cand : aligned_next;
      if (mapped + ph.p_memsz > 0x100000000ull) continue;
      ls.mapped_vaddr = static_cast<uint32_t>(mapped);
      next_vaddr = mapped + ph.p_memsz;
    }
    const uint64_t eff_filesz = std::min<uint64_t>(
        std::min<uint64_t>(ph.p_filesz, ph.p_memsz), ph.p_offset < raw_len ? (raw_len - ph.p_offset) : 0u);
    ls.filesz = static_cast<uint32_t>(eff_filesz);
    ls.memsz = ph.p_memsz;
    if (eff_filesz > 0) {
      DataBuffer fbuf = raw->ReadBuffer(ph.p_offset, eff_filesz);
      ls.data.assign(static_cast<const uint8_t*>(fbuf.GetData()),
                     static_cast<const uint8_t*>(fbuf.GetData()) + fbuf.GetLength());
      if (ls.data.size() < eff_filesz) ls.data.resize(static_cast<size_t>(eff_filesz), 0);
    }
    segs.push_back(std::move(ls));
  }
  if (segs.empty()) return false;

  auto rebase_vaddr = [&](uint32_t orig_v) -> uint64_t {
    for (const auto& ls : segs) {
      if (orig_v >= ls.orig_vaddr && orig_v < static_cast<uint64_t>(ls.orig_vaddr) + ls.memsz) {
        return static_cast<uint64_t>(ls.mapped_vaddr) + (orig_v - ls.orig_vaddr);
      }
    }
    for (const auto& ls : segs) {
      if (orig_v == static_cast<uint64_t>(ls.orig_vaddr) + ls.memsz) {
        return static_cast<uint64_t>(ls.mapped_vaddr) + ls.memsz;
      }
    }
    return static_cast<uint64_t>(orig_v) + rebase;
  };

  apply_irx_relocations(raw, elf, rebase_vaddr, segs);

  // Build precise per-section permission ranges so .text stays RX (non-writable), .rodata stays R,
  // and .data stays RW (non-executable).
  std::vector<SectionPermRange> sec_perms;
  for (const auto& sh : elf.shdrs) {
    if (sh.sh_size == 0 || !(sh.sh_flags & kShfAlloc)) continue;
    const bool force_ro = sh.name.rfind(".rodata", 0) == 0 || sh.name == ".lit4" || sh.name == ".lit8";
    const uint64_t s = rebase_vaddr(sh.sh_addr);
    sec_perms.push_back({s, s + sh.sh_size, elf_shf_to_bn_flags(sh.sh_flags, force_ro)});
  }
  if (sec_perms.empty() && mod.valid) {
    uint64_t cur = base;
    if (mod.text_size > 0) {
      sec_perms.push_back({cur, cur + mod.text_size, SegmentReadable | SegmentExecutable | SegmentContainsCode});
      cur += mod.text_size;
    }
    if (mod.data_size > 0) {
      sec_perms.push_back({cur, cur + mod.data_size, SegmentReadable | SegmentWritable | SegmentContainsData});
    }
  }

  // Always rebuild relocated MemoryMap regions, sections, and MMIO segments (required on .bndb reopen too!).
  for (size_t i = 0; i < segs.size(); ++i) {
    const auto& ph = elf.phdrs[segs[i].phdr_index];
    map_pt_load_with_sections(view, ph, segs[i].mapped_vaddr, sec_perms, "iop_seg" + std::to_string(i), &segs[i].data);
  }

  bool created_sections = false;
  for (const auto& sh : elf.shdrs) {
    if (sh.name.empty() || sh.sh_size == 0 || !(sh.sh_flags & kShfAlloc)) continue;
    const uint64_t s = rebase_vaddr(sh.sh_addr);
    BNSectionSemantics sem = ReadOnlyDataSectionSemantics;
    if (sh.name.rfind(".rodata", 0) == 0 || sh.name == ".lit4" || sh.name == ".lit8") {
      sem = ReadOnlyDataSectionSemantics;
    } else if (sh.sh_flags & kShfExecinstr) {
      sem = ReadOnlyCodeSectionSemantics;
    } else if ((sh.sh_flags & kShfWrite) || sh.sh_type == kShtNobits) {
      sem = ReadWriteDataSectionSemantics;
    }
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

  // Primary KSEG1 uncached IOP MMIO windows (used by real IOP drivers) + physical KUSEG mirrors.
  add_unbacked_region_if_free(view, "IOP_SIF", 0xBD000000, 0x100,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);
  add_unbacked_region_if_free(view, "IOP_CDVD", 0xBF402000, 0x100,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);
  add_unbacked_region_if_free(view, "IOP_IO", 0xBF801000, 0x8000,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);
  add_unbacked_region_if_free(view, "IOP_SPU2", 0xBF900000, 0x1000,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);
  add_unbacked_region_if_free(view, "IOP_SIF_PHYS", 0x1D000000, 0x100,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);
  add_unbacked_region_if_free(view, "IOP_CDVD_PHYS", 0x1F402000, 0x100,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);
  add_unbacked_region_if_free(view, "IOP_IO_PHYS", 0x1F801000, 0x8000,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);
  add_unbacked_region_if_free(view, "IOP_SPU2_PHYS", 0x1F900000, 0x1000,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);
  add_unbacked_region_if_free(view, "IOP_CACHE", 0xFFFE0100, 0x100,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);

  if (clear_existing) {
    prune_unmapped_auto_artifacts(view);
  }

  out_entry = 0;
  if (mod.valid && mod.entry != 0xFFFFFFFFu) {
    out_entry = rebase_vaddr(mod.entry);
  } else if (elf.ehdr.e_entry != 0) {
    out_entry = rebase_vaddr(elf.ehdr.e_entry);
  }
  if (backed) return true;

  if (mod.valid) {
    if (mod.gp != 0 && mod.gp != 0xFFFFFFFFu) {
      view->StoreMetadata("ps2psp.gp", new Metadata(rebase_vaddr(mod.gp)));
    }
    if (!mod.modname.empty()) {
      view->StoreMetadata("ps2psp.iop_module_name", new Metadata(mod.modname));
    }
    view->StoreMetadata("ps2psp.iop_module_version", new Metadata(static_cast<uint64_t>(mod.version)));
  }

  // Import IOP SDK structs into view so imported prototypes & DataRenderers resolve cleanly.
  if (auto libs = plat->GetTypeLibrariesByName("ps2-iop-sdk"); !libs.empty()) {
    for (const char* tname :
         {"iop_library_t", "iop_thread_t", "iop_thread_info_t", "iop_sema_t", "iop_sema_info_t",
          "iop_event_t", "iop_event_info_t", "iop_mbx_t", "iop_mbx_status_t", "iop_sys_clock_t",
          "SifDmaTransfer_t", "SifRpcHeader_t", "SifRpcClientData_t", "SifRpcServerData_t",
          "SifRpcDataQueue_t", "IopModHeader"}) {
      QualifiedName qn(tname);
      if (!view->GetTypeByName(qn)) {
        if (Ref<Type> t = libs[0]->GetNamedType(qn)) {
          view->DefineType(Type::GenerateAutoTypeId("ps2psp", qn), qn, t);
        }
      }
    }
  }

  data::apply_mmio_table(view, data::ps2_iop_mmio_begin(), data::ps2_iop_mmio_end());
  import_elf_symbols(view, plat, elf, rebase_vaddr);

  if (out_entry != 0 && view->IsValidOffset(out_entry)) {
    view->StoreMetadata("ps2psp.entry", new Metadata(out_entry));
    if (!view->GetSymbolByAddress(out_entry)) {
      view->DefineAutoSymbol(new Symbol(FunctionSymbol, "_start", out_entry));
    }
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
          const auto* e = data::lookup_ps2_iop_ordinal(lib8, ordinal);
          if (e) {
            fname = e->name;
          } else {
            fname = lib8 + "_ord_" + std::to_string(ordinal);
          }

          Ref<Symbol> sym = new Symbol(ImportedFunctionSymbol, fname, stub_addr);
          view->DefineAutoSymbol(sym);
          Ref<Type> fty = sdk_tl ? sdk_tl->GetNamedObject(QualifiedName(fname)) : nullptr;
          const bool is_noreturn = (e && e->noreturn) || (fty && !fty->CanReturn().GetValue());
          Ref<Function> fn = view->AddFunctionForAnalysis(plat, stub_addr, false, fty);
          if (!fn) fn = view->GetAnalysisFunction(plat, stub_addr);
          if (fn && !fn->HasUserType()) {
            if (fty) fn->ApplyImportedTypes(sym, fty);
            fn->SetAutoPure(Confidence<bool>(false, BN_FULL_CONFIDENCE));
            if (is_noreturn) {
              fn->SetAutoCanReturn(Confidence<bool>(false, BN_FULL_CONFIDENCE));
            }
          }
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
              const std::string sname = view->GetSymbolByRawName("_start") ? (lib8 + "_start") : "_start";
              view->DefineAutoSymbol(new Symbol(FunctionSymbol, sname, fptr));
            }
            view->AddFunctionForAnalysis(plat, fptr);
          } else if (ord_idx < 4) {
            if (!view->GetSymbolByAddress(fptr)) {
              view->DefineAutoSymbol(new Symbol(FunctionSymbol, lib8 + "_export_" + std::to_string(ord_idx), fptr));
            }
            view->AddFunctionForAnalysis(plat, fptr);
          } else {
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
            if (fn && !fn->HasUserType() && fty) fn->SetAutoType(fty);
          }
        }
      }
    }
  }
}

void register_ps2_iop_view() { BinaryViewType::Register(new Ps2IopBinaryViewType()); }

}  // namespace ps2psp::loader
