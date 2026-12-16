#include "loader/elf_common.hpp"

#include <algorithm>
#include <cstring>

using namespace BinaryNinja;

namespace ps2psp::loader {

namespace {

bool in_any_range(uint64_t addr, const std::vector<AddrRange>& ranges) {
  for (const auto& r : ranges) {
    if (addr >= r.start && addr < r.end) return true;
  }
  return false;
}

}  // namespace

const Elf32Shdr* Elf32Image::find_section(const std::string& name) const {
  for (const auto& s : shdrs) {
    if (s.name == name) return &s;
  }
  return nullptr;
}

const Elf32Phdr* Elf32Image::find_phdr(uint32_t p_type) const {
  for (const auto& p : phdrs) {
    if (p.p_type == p_type) return &p;
  }
  return nullptr;
}

bool Elf32Image::file_off_to_vaddr(uint64_t file_off, uint64_t& out_vaddr) const {
  for (const auto& p : phdrs) {
    if (p.p_type != kPtLoad || p.p_filesz == 0) continue;
    if (file_off >= p.p_offset && file_off < static_cast<uint64_t>(p.p_offset) + p.p_filesz) {
      out_vaddr = static_cast<uint64_t>(p.p_vaddr) + (file_off - p.p_offset);
      return true;
    }
  }
  return false;
}

bool Elf32Image::vaddr_to_file_off(uint64_t vaddr, uint64_t& out_file_off) const {
  for (const auto& p : phdrs) {
    if (p.p_type != kPtLoad || p.p_filesz == 0) continue;
    if (vaddr >= p.p_vaddr && vaddr < static_cast<uint64_t>(p.p_vaddr) + p.p_filesz) {
      out_file_off = static_cast<uint64_t>(p.p_offset) + (vaddr - p.p_vaddr);
      return true;
    }
  }
  return false;
}

bool parse_elf32_ehdr(BinaryView* raw, Elf32Ehdr& out) {
  if (!raw || raw->GetLength() < 52) return false;
  uint8_t h[52];
  if (raw->Read(h, 0, 52) < 52) return false;
  if (h[0] != 0x7Fu || h[1] != 'E' || h[2] != 'L' || h[3] != 'F') return false;
  if (h[4] != 1u || h[5] != 1u) return false;  // ELFCLASS32, ELFDATA2LSB

  out.e_type = rd_u16_le(h + 16);
  out.e_machine = rd_u16_le(h + 18);
  out.e_version = rd_u32_le(h + 20);
  out.e_entry = rd_u32_le(h + 24);
  out.e_phoff = rd_u32_le(h + 28);
  out.e_shoff = rd_u32_le(h + 32);
  out.e_flags = rd_u32_le(h + 36);
  out.e_ehsize = rd_u16_le(h + 40);
  out.e_phentsize = rd_u16_le(h + 42);
  out.e_phnum = rd_u16_le(h + 44);
  out.e_shentsize = rd_u16_le(h + 46);
  out.e_shnum = rd_u16_le(h + 48);
  out.e_shstrndx = rd_u16_le(h + 50);
  return true;
}

bool parse_elf32(BinaryView* raw, Elf32Image& out, bool parse_syms) {
  out = Elf32Image{};
  if (!parse_elf32_ehdr(raw, out.ehdr)) return false;
  const uint64_t file_len = raw->GetLength();

  // Program headers
  if (out.ehdr.e_phoff > 0 && out.ehdr.e_phnum > 0 && out.ehdr.e_phentsize >= 32) {
    const uint64_t ph_bytes = static_cast<uint64_t>(out.ehdr.e_phnum) * out.ehdr.e_phentsize;
    if (out.ehdr.e_phoff <= file_len && ph_bytes <= file_len - out.ehdr.e_phoff) {
      DataBuffer buf = raw->ReadBuffer(out.ehdr.e_phoff, ph_bytes);
      if (buf.GetLength() >= ph_bytes) {
        const auto* p = static_cast<const uint8_t*>(buf.GetData());
        out.phdrs.reserve(out.ehdr.e_phnum);
        for (uint16_t i = 0; i < out.ehdr.e_phnum; ++i) {
          const uint8_t* e = p + static_cast<size_t>(i) * out.ehdr.e_phentsize;
          Elf32Phdr ph;
          ph.p_type = rd_u32_le(e + 0);
          ph.p_offset = rd_u32_le(e + 4);
          ph.p_vaddr = rd_u32_le(e + 8);
          ph.p_paddr = rd_u32_le(e + 12);
          ph.p_filesz = rd_u32_le(e + 16);
          ph.p_memsz = rd_u32_le(e + 20);
          ph.p_flags = rd_u32_le(e + 24);
          ph.p_align = rd_u32_le(e + 28);
          out.phdrs.push_back(ph);
        }
      }
    }
  }

  // Section headers
  if (out.ehdr.e_shoff > 0 && out.ehdr.e_shnum > 0 && out.ehdr.e_shentsize >= 40) {
    const uint64_t sh_bytes = static_cast<uint64_t>(out.ehdr.e_shnum) * out.ehdr.e_shentsize;
    if (out.ehdr.e_shoff <= file_len && sh_bytes <= file_len - out.ehdr.e_shoff) {
      DataBuffer buf = raw->ReadBuffer(out.ehdr.e_shoff, sh_bytes);
      if (buf.GetLength() >= sh_bytes) {
        const auto* p = static_cast<const uint8_t*>(buf.GetData());
        out.shdrs.reserve(out.ehdr.e_shnum);
        for (uint16_t i = 0; i < out.ehdr.e_shnum; ++i) {
          const uint8_t* e = p + static_cast<size_t>(i) * out.ehdr.e_shentsize;
          Elf32Shdr sh;
          sh.sh_name = rd_u32_le(e + 0);
          sh.sh_type = rd_u32_le(e + 4);
          sh.sh_flags = rd_u32_le(e + 8);
          sh.sh_addr = rd_u32_le(e + 12);
          sh.sh_offset = rd_u32_le(e + 16);
          sh.sh_size = rd_u32_le(e + 20);
          sh.sh_link = rd_u32_le(e + 24);
          sh.sh_info = rd_u32_le(e + 28);
          sh.sh_addralign = rd_u32_le(e + 32);
          sh.sh_entsize = rd_u32_le(e + 36);
          out.shdrs.push_back(std::move(sh));
        }

        // Resolve section names from .shstrtab
        if (out.ehdr.e_shstrndx < out.shdrs.size()) {
          const auto& str_sh = out.shdrs[out.ehdr.e_shstrndx];
          if (str_sh.sh_offset <= file_len && str_sh.sh_size <= file_len - str_sh.sh_offset && str_sh.sh_size > 0) {
            DataBuffer sbuf = raw->ReadBuffer(str_sh.sh_offset, str_sh.sh_size);
            const auto* sp = static_cast<const char*>(sbuf.GetData());
            const size_t slen = sbuf.GetLength();
            for (auto& sh : out.shdrs) {
              if (sh.sh_name < slen) {
                const size_t max_n = slen - sh.sh_name;
                const char* start = sp + sh.sh_name;
                const void* nul = std::memchr(start, '\0', max_n);
                const size_t len = nul ? static_cast<size_t>(static_cast<const char*>(nul) - start) : max_n;
                sh.name.assign(start, len);
              }
            }
          }
        }
      }
    }
  }

  // Optional symbol table (.symtab)
  if (parse_syms) {
    for (const auto& sh : out.shdrs) {
      if (sh.sh_type != kShtSymtab || sh.sh_entsize < 16 || sh.sh_size == 0) continue;
      if (sh.sh_offset > file_len || sh.sh_size > file_len - sh.sh_offset) continue;
      if (sh.sh_link >= out.shdrs.size()) continue;
      const auto& str_sh = out.shdrs[sh.sh_link];
      if (str_sh.sh_offset > file_len || str_sh.sh_size > file_len - str_sh.sh_offset) continue;

      DataBuffer sym_buf = raw->ReadBuffer(sh.sh_offset, sh.sh_size);
      DataBuffer str_buf = raw->ReadBuffer(str_sh.sh_offset, str_sh.sh_size);
      const auto* symp = static_cast<const uint8_t*>(sym_buf.GetData());
      const auto* strp = static_cast<const char*>(str_buf.GetData());
      const size_t str_len = str_buf.GetLength();
      const size_t nsyms = sym_buf.GetLength() / sh.sh_entsize;
      out.syms.reserve(out.syms.size() + nsyms);
      for (size_t i = 0; i < nsyms; ++i) {
        const uint8_t* e = symp + i * sh.sh_entsize;
        const uint32_t name_off = rd_u32_le(e + 0);
        Elf32Sym sym;
        sym.st_value = rd_u32_le(e + 4);
        sym.st_size = rd_u32_le(e + 8);
        sym.st_info = e[12];
        sym.st_other = e[13];
        sym.st_shndx = rd_u16_le(e + 14);
        if (name_off < str_len) {
          const size_t max_n = str_len - name_off;
          const char* st = strp + name_off;
          const void* nul = std::memchr(st, '\0', max_n);
          sym.name.assign(st, nul ? static_cast<size_t>(static_cast<const char*>(nul) - st) : max_n);
        }
        out.syms.push_back(std::move(sym));
      }
    }
  }

  return true;
}

uint32_t elf_pf_to_bn_flags(uint32_t pf) {
  uint32_t f = 0;
  if (pf & kPfR) f |= SegmentReadable;
  if (pf & kPfW) f |= SegmentWritable;
  if (pf & kPfX) f |= SegmentExecutable;
  if (pf & kPfX) f |= SegmentContainsCode;
  if ((pf & kPfW) || !(pf & kPfX)) f |= SegmentContainsData;
  return f;
}

uint32_t elf_shf_to_bn_flags(uint32_t sh_flags, bool force_ro_non_code) {
  if (force_ro_non_code) return SegmentReadable | SegmentContainsData;
  const bool w = (sh_flags & kShfWrite) != 0;
  const bool x = (sh_flags & kShfExecinstr) != 0;
  if (x && !w) return SegmentReadable | SegmentExecutable | SegmentContainsCode;
  if (w && !x) return SegmentReadable | SegmentWritable | SegmentContainsData;
  if (w && x) {
    return SegmentReadable | SegmentWritable | SegmentExecutable | SegmentContainsCode | SegmentContainsData;
  }
  return SegmentReadable | SegmentContainsData;
}

void map_pt_load_with_sections(BinaryView* view, const Elf32Phdr& ph, uint64_t vaddr_base,
                               const std::vector<SectionPermRange>& sec_perms, const std::string& region_prefix,
                               const std::vector<uint8_t>* relocated_data) {
  if (!view || ph.p_memsz == 0) return;

  uint64_t eff_filesz = std::min<uint64_t>(ph.p_filesz, ph.p_memsz);
  if (relocated_data) {
    eff_filesz = std::min<uint64_t>(eff_filesz, relocated_data->size());
  } else if (Ref<BinaryView> raw = view->GetParentView()) {
    const uint64_t raw_len = raw->GetLength();
    eff_filesz = std::min<uint64_t>(eff_filesz, ph.p_offset < raw_len ? (raw_len - ph.p_offset) : 0u);
  }

  const uint64_t seg_start = vaddr_base;
  const uint64_t file_end = seg_start + eff_filesz;
  const uint64_t seg_end = seg_start + ph.p_memsz;
  const uint32_t full_flags = elf_pf_to_bn_flags(ph.p_flags);
  const uint32_t ro_non_code_flags = SegmentReadable | SegmentContainsData;

  auto emit_backed_slice = [&](uint64_t s, uint64_t e, uint32_t flags, size_t idx) {
    if (e <= s) return;
    const uint64_t len = e - s;
    const uint64_t rel_off = s - seg_start;
    if (relocated_data) {
      if (rel_off + len > relocated_data->size()) return;
      const std::string rname = region_prefix + "_" + std::to_string(idx);
      auto mm = view->GetMemoryMap();
      // Preserve existing MemoryMap regions (including user byte patches restored from .bndb!).
      if (mm->GetMemoryRegionInfo(rname).has_value()) return;
      DataBuffer db(relocated_data->data() + rel_off, static_cast<size_t>(len));
      mm->AddDataMemoryRegion(rname, s, db, flags);
    } else {
      view->AddAutoSegment(s, len, ph.p_offset + rel_off, len, flags);
    }
  };

  // Split file-backed portion by per-section permissions using coordinate compression so overlapping
  // or adjacent sections produce clean, merged, non-overlapping segment slices.
  if (eff_filesz > 0) {
    std::vector<SectionPermRange> clipped;
    std::vector<uint64_t> pts;
    pts.reserve(sec_perms.size() * 2 + 2);
    pts.push_back(seg_start);
    pts.push_back(file_end);

    for (const auto& r : sec_perms) {
      const uint64_t s = std::max(r.start, seg_start);
      const uint64_t e = std::min(r.end, file_end);
      if (s < e) {
        clipped.push_back({s, e, r.bn_flags});
        pts.push_back(s);
        pts.push_back(e);
      }
    }

    std::sort(pts.begin(), pts.end());
    pts.erase(std::unique(pts.begin(), pts.end()), pts.end());

    std::vector<SectionPermRange> merged;
    for (size_t k = 0; k + 1 < pts.size(); ++k) {
      const uint64_t a = pts[k];
      const uint64_t b = pts[k + 1];
      if (b <= a) continue;

      bool any = false;
      bool forced_ro = false;
      uint32_t combined = 0;
      for (const auto& r : clipped) {
        if (r.start <= a && b <= r.end) {
          any = true;
          if (r.bn_flags == ro_non_code_flags) forced_ro = true;
          combined |= r.bn_flags;
        }
      }
      const uint32_t flags = !any ? full_flags : (forced_ro ? ro_non_code_flags : combined);
      if (!merged.empty() && merged.back().end == a && merged.back().bn_flags == flags) {
        merged.back().end = b;
      } else {
        merged.push_back({a, b, flags});
      }
    }

    size_t idx = 0;
    for (const auto& sl : merged) {
      emit_backed_slice(sl.start, sl.end, sl.bn_flags, idx++);
    }
  }

  // BSS / unbacked tail (p_memsz > eff_filesz)
  if (seg_end > file_end) {
    const uint64_t bss_len = seg_end - file_end;
    const uint32_t bss_flags = SegmentReadable | SegmentWritable | SegmentContainsData;
    if (relocated_data) {
      const std::string bname = region_prefix + "_bss";
      auto mm = view->GetMemoryMap();
      if (!mm->GetMemoryRegionInfo(bname).has_value()) {
        mm->AddUnbackedMemoryRegion(bname, file_end, bss_len, bss_flags, 0);
      }
    } else {
      view->AddAutoSegment(file_end, bss_len, 0, 0, bss_flags);
    }
  }
}

void add_unbacked_region_if_free(BinaryView* view, const std::string& sec_name, uint64_t start, uint64_t length,
                                 uint32_t seg_flags, BNSectionSemantics semantics) {
  if (!view || length == 0) return;
  for (const auto& seg : view->GetSegments()) {
    if (start < seg->GetEnd() && (start + length) > seg->GetStart()) {
      return;  // Overlaps existing mapped segment; skip cleanly.
    }
  }
  view->AddAutoSegment(start, length, 0, 0, seg_flags);
  if (!sec_name.empty()) {
    view->AddAutoSection(sec_name, start, length, semantics);
  }
}

void clear_auto_segments_and_sections(BinaryView* view, bool clear_auto_syms_and_funcs) {
  if (!view) return;
  if (clear_auto_syms_and_funcs) {
    // Wipe pre-finalization functions, auto symbols, and auto data variables created by stock ElfView::Init()
    // at un-rebased addresses or inside non-EE sections (e.g. .vutext) before re-populating.
    auto funcs = view->GetAnalysisFunctionList();
    for (const auto& fn : funcs) {
      if (fn) view->RemoveAnalysisFunction(fn, false);
    }
    auto syms = view->GetSymbols();
    for (const auto& sym : syms) {
      if (sym && sym->IsAutoDefined()) view->UndefineAutoSymbol(sym);
    }
    auto dvars = view->GetDataVariables();
    for (const auto& [addr, dv] : dvars) {
      if (dv.autoDiscovered) view->UndefineDataVariable(addr, false);
    }
  }
  auto secs = view->GetSections();
  for (const auto& sec : secs) {
    if (sec && sec->AutoDefined()) view->RemoveAutoSection(sec->GetName());
  }
  auto segs = view->GetSegments();
  for (const auto& seg : segs) {
    if (seg && seg->IsAutoDefined()) view->RemoveAutoSegment(seg->GetStart(), seg->GetLength());
  }
}

void prune_unmapped_auto_artifacts(BinaryView* view) {
  if (!view) return;
  auto funcs = view->GetAnalysisFunctionList();
  for (const auto& fn : funcs) {
    if (fn && !view->IsValidOffset(fn->GetStart())) {
      view->RemoveAnalysisFunction(fn, false);
    }
  }
  auto syms = view->GetSymbols();
  for (const auto& sym : syms) {
    if (sym && sym->IsAutoDefined() && !view->IsValidOffset(sym->GetAddress())) {
      view->UndefineAutoSymbol(sym);
    }
  }
  auto dvars = view->GetDataVariables();
  for (const auto& [addr, dv] : dvars) {
    if (dv.autoDiscovered && !view->IsValidOffset(addr)) {
      view->UndefineDataVariable(addr, false);
    }
  }
}

uint64_t rebase_from_segs(const std::vector<LoadedSeg>& segs, uint32_t orig_v) {
  if (segs.empty()) return orig_v;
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
  const uint32_t primary_rebase = segs[0].mapped_vaddr - segs[0].orig_vaddr;
  return static_cast<uint64_t>(orig_v) + primary_rebase;
}

std::vector<LoadedSeg> build_loaded_segments(BinaryView* raw, const Elf32Image& elf, bool relocate, uint32_t reloc_base,
                                             bool copy_data) {
  std::vector<LoadedSeg> segs;
  const uint64_t raw_len = raw->GetLength();
  uint32_t primary_rebase = 0;
  uint64_t next_vaddr = reloc_base;

  for (size_t pi = 0; pi < elf.phdrs.size(); ++pi) {
    const auto& ph = elf.phdrs[pi];
    if (ph.p_type != kPtLoad || ph.p_memsz == 0) continue;
    LoadedSeg ls;
    ls.phdr_index = pi;
    ls.orig_vaddr = ph.p_vaddr;
    if (relocate) {
      const uint32_t align =
          (ph.p_align > 1 && ph.p_align <= 0x100000u && (ph.p_align & (ph.p_align - 1u)) == 0) ? ph.p_align : 16u;
      if (segs.empty()) {
        const uint32_t base = (reloc_base != 0) ? reloc_base : ((ph.p_vaddr == 0) ? 0x00010000u : ph.p_vaddr);
        const uint64_t mapped = (reloc_base != 0) ? (static_cast<uint64_t>(reloc_base) + ph.p_vaddr) : base;
        if (mapped + ph.p_memsz > 0x100000000ull) continue;
        ls.mapped_vaddr = static_cast<uint32_t>(mapped);
        primary_rebase = ls.mapped_vaddr - ph.p_vaddr;
        next_vaddr = mapped + ph.p_memsz;
      } else {
        const uint64_t cand = static_cast<uint64_t>(ph.p_vaddr) + primary_rebase;
        const uint64_t aligned_next = (next_vaddr + (align - 1u)) & ~static_cast<uint64_t>(align - 1u);
        const uint64_t mapped = (cand >= next_vaddr) ? cand : aligned_next;
        if (mapped + ph.p_memsz > 0x100000000ull) continue;
        ls.mapped_vaddr = static_cast<uint32_t>(mapped);
        next_vaddr = mapped + ph.p_memsz;
      }
    } else {
      ls.mapped_vaddr = ph.p_vaddr;
    }

    const uint64_t eff_filesz = std::min<uint64_t>(std::min<uint64_t>(ph.p_filesz, ph.p_memsz),
                                                   ph.p_offset < raw_len ? (raw_len - ph.p_offset) : 0u);
    ls.filesz = static_cast<uint32_t>(eff_filesz);
    ls.memsz = ph.p_memsz;
    if (copy_data && eff_filesz > 0) {
      DataBuffer fbuf = raw->ReadBuffer(ph.p_offset, eff_filesz);
      ls.data.assign(static_cast<const uint8_t*>(fbuf.GetData()),
                     static_cast<const uint8_t*>(fbuf.GetData()) + fbuf.GetLength());
      if (ls.data.size() < eff_filesz) ls.data.resize(static_cast<size_t>(eff_filesz), 0);
    }
    segs.push_back(std::move(ls));
  }
  return segs;
}

void import_typelib_types(BinaryView* view, Platform* plat, const char* lib_name) {
  if (!view || !plat || !lib_name) return;
  auto libs = plat->GetTypeLibrariesByName(lib_name);
  if (libs.empty() || !libs[0]) return;
  for (const auto& [qn, ty] : libs[0]->GetNamedTypes()) {
    if (ty && !view->GetTypeByName(qn)) {
      view->DefineType(Type::GenerateAutoTypeId("ps2psp", qn), qn, ty);
    }
  }
}

void import_elf_symbols(BinaryView* view, Platform* plat, const Elf32Image& elf,
                        const std::function<uint64_t(uint32_t)>& rebase_fn,
                        const std::vector<AddrRange>& non_code_ranges) {
  if (!view) return;
  for (const auto& sym : elf.syms) {
    if (sym.name.empty() || sym.st_shndx == 0 || sym.st_shndx >= 0xFF00u) continue;
    const uint8_t t = sym.type();
    if (t != 1 /* STT_OBJECT */ && t != 2 /* STT_FUNC */ && t != 0 /* STT_NOTYPE */) continue;
    // Skip compiler local labels like $L123 or .L123
    if (sym.name[0] == '$' || (sym.name.size() >= 2 && sym.name[0] == '.' && sym.name[1] == 'L')) continue;

    const uint64_t addr = rebase_fn ? rebase_fn(sym.st_value) : static_cast<uint64_t>(sym.st_value);
    if (!view->IsValidOffset(addr)) continue;

    if (t == 2 /* STT_FUNC */ && !in_any_range(addr, non_code_ranges) && view->IsOffsetExecutable(addr)) {
      view->DefineAutoSymbol(new Symbol(FunctionSymbol, sym.name, addr));
      if (plat) view->AddFunctionForAnalysis(plat, addr);
    } else {
      if (t == 0 /* STT_NOTYPE */) {
        if (auto existing = view->GetSymbolByAddress(addr);
            existing && (existing->GetType() == FunctionSymbol || existing->GetType() == ImportedFunctionSymbol)) {
          continue;
        }
      }
      view->DefineAutoSymbol(new Symbol(DataSymbol, sym.name, addr));
    }
  }
}

void import_elf_symbols(BinaryView* view, Platform* plat, const Elf32Image& elf, uint64_t rebase,
                        const std::vector<AddrRange>& non_code_ranges) {
  import_elf_symbols(
      view, plat, elf, [rebase](uint32_t v) -> uint64_t { return static_cast<uint64_t>(v) + rebase; }, non_code_ranges);
}

}  // namespace ps2psp::loader
