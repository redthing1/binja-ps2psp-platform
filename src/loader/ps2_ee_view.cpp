#include "loader/ps2_ee_view.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "data/mmio_tables.hpp"
#include "loader/elf_common.hpp"
#include "vu/vu_types.hpp"

using namespace BinaryNinja;

namespace ps2psp::loader {

namespace {

bool is_ps2_ee_elf(BinaryView* raw, Elf32Ehdr& ehdr) {
  if (!parse_elf32_ehdr(raw, ehdr)) return false;
  if (ehdr.e_machine != kElfEmMips) return false;
  if (ehdr.e_type == kElfEtSceEeRelExec || ehdr.e_type == kElfEtSceEeRelExec2) return true;
  const uint8_t mach = static_cast<uint8_t>((ehdr.e_flags >> 16) & 0xFFu);
  return mach == 0x92u;  // E_MIPS_MACH_5900
}

bool is_ro_section_name(const std::string& name) {
  return name.rfind(".rodata", 0) == 0 || name == ".lit4" || name == ".lit8" || name == ".sdata2" ||
         name == ".reginfo" || name == ".vutext" || name == ".vudata" || name.rfind(".DVP.", 0) == 0;
}

bool is_vu_non_code_section(const Elf32Shdr& sh) {
  return sh.name == ".vutext" || sh.name == ".vudata" || sh.name.rfind(".DVP.", 0) == 0 ||
         sh.sh_type == kShtDvpOvlytab || sh.sh_type == kShtDvpOverlay;
}

struct VuOverlayEntry {
  std::string name;
  uint32_t lma = 0;
  uint32_t vma = 0;
  uint64_t file_offset = 0;
  uint32_t size = 0;
  uint32_t unit = 1;  // Default VU1; VU0 if vma < 0x1000 and name hints vu0
};

std::vector<VuOverlayEntry> discover_vu_overlays(BinaryView* raw, const Elf32Image& elf) {
  std::vector<VuOverlayEntry> out;
  const uint64_t file_len = raw->GetLength();

  // Priority 1: .DVP.ovlytab (sh_type == 0x7FFFF420 or name == ".DVP.ovlytab")
  const Elf32Shdr* ovly = elf.find_section(".DVP.ovlytab");
  if (!ovly) {
    for (const auto& s : elf.shdrs) {
      if (s.sh_type == kShtDvpOvlytab) {
        ovly = &s;
        break;
      }
    }
  }
  const Elf32Shdr* vutext = elf.find_section(".vutext");
  const uint64_t vutext_end = vutext ? (static_cast<uint64_t>(vutext->sh_addr) + vutext->sh_size) : 0u;

  if (ovly && ovly->sh_size >= 12 && ovly->sh_offset <= file_len && ovly->sh_size <= file_len - ovly->sh_offset) {
    const Elf32Shdr* ovly_str = elf.find_section(".DVP.ovlystrtab");
    if (!ovly_str && ovly->sh_link < elf.shdrs.size()) ovly_str = &elf.shdrs[ovly->sh_link];
    DataBuffer sbuf;
    if (ovly_str && ovly_str->sh_offset <= file_len && ovly_str->sh_size <= file_len - ovly_str->sh_offset) {
      sbuf = raw->ReadBuffer(ovly_str->sh_offset, ovly_str->sh_size);
    }
    const auto* sp = static_cast<const char*>(sbuf.GetData());
    const size_t slen = sbuf.GetLength();

    DataBuffer tbuf = raw->ReadBuffer(ovly->sh_offset, ovly->sh_size);
    const auto* tp = static_cast<const uint8_t*>(tbuf.GetData());
    const size_t cnt = tbuf.GetLength() / 12;

    for (size_t i = 0; i < cnt; ++i) {
      const uint32_t name_off = rd_u32_le(tp + i * 12 + 0);
      const uint32_t lma = rd_u32_le(tp + i * 12 + 4);
      const uint32_t vma = rd_u32_le(tp + i * 12 + 8);
      if (lma == 0) continue;
      uint64_t foff = 0;
      if (!elf.vaddr_to_file_off(lma, foff)) continue;
      VuOverlayEntry e;
      e.lma = lma;
      e.vma = vma;
      e.file_offset = foff;
      if (sp && name_off < slen) {
        const void* nul = std::memchr(sp + name_off, '\0', slen - name_off);
        e.name.assign(sp + name_off, nul ? static_cast<size_t>(static_cast<const char*>(nul) - (sp + name_off))
                                         : (slen - name_off));
      }
      if (e.name.empty()) e.name = "vu_overlay_" + std::to_string(i);
      e.unit = (e.name.find("vu0") != std::string::npos || e.name.find("VU0") != std::string::npos) ? 0 : 1;
      out.push_back(std::move(e));
    }

    // Derive each overlay's exact byte size:
    //   1) matching SHT_DVP_OVERLAY (0x7FFFF421) section sh_size (exact dvp-as size),
    //   2) VIF MPG header immediately preceding lma (file_offset - 4),
    //   3) fallback to next sorted LMA (or .vutext end), trimming any trailing 4-byte MPG prefix cleanly.
    std::sort(out.begin(), out.end(), [](const VuOverlayEntry& a, const VuOverlayEntry& b) { return a.lma < b.lma; });
    for (size_t i = 0; i < out.size(); ++i) {
      uint64_t end_lma = 0;
      if (i + 1 < out.size()) {
        end_lma = out[i + 1].lma;
      } else if (vutext_end > out[i].lma) {
        end_lma = vutext_end;
      }
      const uint64_t raw_span = (end_lma > out[i].lma) ? (end_lma - out[i].lma) : 0u;
      const uint32_t max_span = static_cast<uint32_t>(raw_span & ~7ull);

      uint32_t exact_sz = 0;
      if (const Elf32Shdr* osh = elf.find_section(out[i].name);
          osh && osh->sh_type == kShtDvpOverlay && osh->sh_size >= 8) {
        exact_sz = osh->sh_size & ~7u;
      }
      if (exact_sz == 0 && out[i].file_offset >= 4 && out[i].file_offset <= file_len) {
        uint8_t tb[4];
        if (raw->Read(tb, out[i].file_offset - 4, 4) == 4) {
          const uint32_t tag = rd_u32_le(tb);
          if (((tag >> 24) & 0x7Fu) == 0x4Au) {
            const uint32_t num = (tag >> 16) & 0xFFu;
            exact_sz = (num ? num : 256u) * 8u;
          }
        }
      }
      if (exact_sz > 0) {
        if (max_span > 0 && exact_sz > max_span) exact_sz = max_span;
        out[i].size = exact_sz;
      } else if (raw_span >= 8) {
        uint64_t span = raw_span;
        if (i + 1 < out.size() && span > 4 && out[i + 1].file_offset >= 4 && out[i + 1].file_offset <= file_len) {
          uint8_t ntb[4];
          if (raw->Read(ntb, out[i + 1].file_offset - 4, 4) == 4 &&
              (((rd_u32_le(ntb) >> 24) & 0x7Fu) == 0x4Au)) {
            span -= 4u;
          }
        }
        out[i].size = static_cast<uint32_t>(span & ~7ull);
      }
    }
    return out;
  }

  // Fallback: scan .vutext for VIF MPG (cmd 0x4A) packets when .DVP.ovlytab is stripped.
  if (vutext && vutext->sh_size >= 16 && vutext->sh_offset <= file_len &&
      vutext->sh_size <= file_len - vutext->sh_offset) {
    DataBuffer vbuf = raw->ReadBuffer(vutext->sh_offset, vutext->sh_size);
    const auto* vp = static_cast<const uint8_t*>(vbuf.GetData());
    const size_t vlen = vbuf.GetLength();
    for (size_t off = 0; off + 12 <= vlen; off += 4) {
      const uint32_t code = rd_u32_le(vp + off);
      // Require exact VIF MPG opcode byte 0x4A (no spurious 0xCA VU data/code false positives).
      if ((code >> 24) != 0x4Au) continue;
      uint32_t num = (code >> 16) & 0xFFu;
      if (num == 0) num = 256;
      const uint32_t bytes = num * 8u;
      const uint32_t load_addr = (code & 0xFFFFu) * 8u;
      if (load_addr + bytes > 0x4000u || off + 4 + bytes > vlen) continue;
      // Validate up to the first 4 VU packets decode cleanly (and aren't all-zero padding).
      const size_t check_pkts = std::min<size_t>(num, 4);
      bool ok = true;
      bool any_nonzero = false;
      for (size_t pi = 0; pi < check_pkts; ++pi) {
        const uint32_t lo = rd_u32_le(vp + off + 4 + pi * 8);
        const uint32_t hi = rd_u32_le(vp + off + 4 + pi * 8 + 4);
        if (lo != 0 || hi != 0) any_nonzero = true;
        vu::VuPacket pkt;
        if (!vu::decode_vu_packet(lo, hi, load_addr + pi * 8, pkt)) {
          ok = false;
          break;
        }
      }
      if (!ok || !any_nonzero) continue;
      VuOverlayEntry e;
      e.name = "vu_mpg_" + std::to_string(out.size());
      e.lma = vutext->sh_addr + static_cast<uint32_t>(off + 4);
      e.vma = load_addr;
      e.file_offset = vutext->sh_offset + off + 4;
      e.size = bytes;
      e.unit = 1;
      out.push_back(std::move(e));
      off += bytes;  // Advance past MPG payload
    }
  }

  return out;
}

class Ps2EeBinaryView final : public BinaryView {
  uint64_t m_entry = 0;

 public:
  explicit Ps2EeBinaryView(BinaryView* data) : BinaryView("PS2 EE", data->GetFile(), data) {}

  bool Init() override { return populate_ps2_ee_view(this, false, m_entry); }

  bool PerformIsExecutable() const override { return true; }
  uint64_t PerformGetEntryPoint() const override { return m_entry; }
  BNEndianness PerformGetDefaultEndianness() const override { return LittleEndian; }
  size_t PerformGetAddressSize() const override { return 4; }
};

class Ps2EeBinaryViewType final : public BinaryViewType {
 public:
  Ps2EeBinaryViewType() : BinaryViewType("PS2 EE", "PS2 EE") {}

  Ref<BinaryView> Create(BinaryView* data) override { return new Ps2EeBinaryView(data); }

  bool IsTypeValidForData(BinaryView* data) override {
    Elf32Ehdr ehdr;
    return is_ps2_ee_elf(data, ehdr);
  }
};

}  // namespace

bool populate_ps2_ee_view(BinaryView* view, bool clear_existing, uint64_t& out_entry) {
  if (!view) return false;
  const bool backed = view->GetFile() && view->GetFile()->IsBackedByDatabase(view->GetTypeName());
  Ref<BinaryView> raw = view->GetParentView();
  if (!raw) return false;

  Elf32Image elf;
  if (!parse_elf32(raw, elf, !backed)) return false;

  Ref<Architecture> arch = Architecture::GetByName("ps2-r5900");
  Ref<Platform> plat = Platform::GetByName("ps2-ee");
  if (!arch || !plat) return false;

  if (!clear_existing) {
    view->SetDefaultArchitecture(arch);
    view->SetDefaultPlatform(plat);
  } else {
    clear_auto_segments_and_sections(view, !backed);
  }

  // Build precise per-section permission ranges so .text stays RX (non-writable), .rodata/.vutext
  // stay RO non-code, and .data/.ctors/.dtors/.sdata stay RW non-executable even under RWX PT_LOADs.
  std::vector<SectionPermRange> sec_perms;
  std::vector<AddrRange> non_code_ranges;
  for (const auto& sh : elf.shdrs) {
    if (sh.sh_size == 0 || sh.sh_addr == 0 || !(sh.sh_flags & kShfAlloc)) continue;
    const bool force_ro = is_vu_non_code_section(sh) || is_ro_section_name(sh.name);
    sec_perms.push_back(
        {sh.sh_addr, static_cast<uint64_t>(sh.sh_addr) + sh.sh_size, elf_shf_to_bn_flags(sh.sh_flags, force_ro)});
    if (is_vu_non_code_section(sh)) {
      non_code_ranges.push_back({sh.sh_addr, static_cast<uint64_t>(sh.sh_addr) + sh.sh_size});
    }
  }

  // Always map PT_LOAD segments, sections, and hardware regions (required on .bndb reopen too!).
  size_t seg_idx = 0;
  for (const auto& ph : elf.phdrs) {
    if (ph.p_type != kPtLoad || ph.p_memsz == 0) continue;
    map_pt_load_with_sections(view, ph, ph.p_vaddr, sec_perms, "ee_seg" + std::to_string(seg_idx++), nullptr);
  }

  for (const auto& sh : elf.shdrs) {
    if (sh.name.empty() || sh.sh_size == 0 || !(sh.sh_flags & kShfAlloc)) continue;
    BNSectionSemantics sem = DefaultSectionSemantics;
    if (is_vu_non_code_section(sh) || is_ro_section_name(sh.name)) {
      sem = ReadOnlyDataSectionSemantics;
    } else if (sh.sh_flags & kShfExecinstr) {
      sem = ReadOnlyCodeSectionSemantics;
    } else if ((sh.sh_flags & kShfWrite) || sh.sh_type == kShtNobits) {
      sem = ReadWriteDataSectionSemantics;
    } else {
      sem = ReadOnlyDataSectionSemantics;
    }
    view->AddAutoSection(sh.name, sh.sh_addr, sh.sh_size, sem);
  }

  add_unbacked_region_if_free(view, "EE_SCRATCHPAD", 0x70000000, 0x4000,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);
  add_unbacked_region_if_free(view, "EE_MMIO", 0x10000000, 0x10000,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);
  add_unbacked_region_if_free(view, "VU_MEM", 0x11000000, 0x10000,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);
  add_unbacked_region_if_free(view, "GS_PRIV", 0x12000000, 0x2000,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);

  if (clear_existing) {
    prune_unmapped_auto_artifacts(view);
  }

  out_entry = elf.ehdr.e_entry;
  if (backed) return true;

  // Detect N32 (modern ps2sdk EF_MIPS_ABI2 = 0x20) vs commercial Sony EABI64.
  const bool is_n32 = (elf.ehdr.e_flags & 0x20u) != 0;
  view->StoreMetadata("ps2psp.ee_abi", new Metadata(std::string(is_n32 ? "ps2-n32" : "ps2-eabi64")));

  // Extract _gp from PT_MIPS_REGINFO (+20) -> .reginfo section (+20) -> _gp ELF symbol.
  uint64_t gp_val = 0;
  if (const auto* ri = elf.find_phdr(kPtMipsReginfo); ri && ri->p_filesz >= 24) {
    uint8_t buf[24];
    if (raw->Read(buf, ri->p_offset, 24) == 24) gp_val = rd_u32_le(buf + 20);
  }
  if (gp_val == 0) {
    if (const auto* rsh = elf.find_section(".reginfo"); rsh && rsh->sh_size >= 24) {
      uint8_t buf[24];
      if (raw->Read(buf, rsh->sh_offset, 24) == 24) gp_val = rd_u32_le(buf + 20);
    }
  }
  if (gp_val == 0) {
    for (const auto& s : elf.syms) {
      if (s.name == "_gp" && s.st_value != 0) {
        gp_val = s.st_value;
        break;
      }
    }
  }
  if (gp_val != 0) {
    view->StoreMetadata("ps2psp.gp", new Metadata(gp_val));
  }

  data::apply_mmio_table(view, data::ps2_ee_mmio_begin(), data::ps2_ee_mmio_end());

  // Import all 14 EE SDK typedefs/structs into view so prototypes & HLIL/Data renderers resolve cleanly.
  if (auto libs = plat->GetTypeLibrariesByName("SYSCALLS"); !libs.empty()) {
    for (const char* tname :
         {"u_long128", "sceVu0FVECTOR", "sceVu0FMATRIX", "Ps2VifCode", "Ps2DmaTag", "Ps2GifTag",
          "ee_thread_t", "ee_thread_status_t", "ee_sema_t", "SifDmaTransfer_t", "SifCmdHeader_t",
          "SifRpcHeader_t", "SifRpcClientData_t", "SifRpcServerData_t"}) {
      QualifiedName qn(tname);
      if (!view->GetTypeByName(qn)) {
        if (Ref<Type> t = libs[0]->GetNamedType(qn)) {
          view->DefineType(Type::GenerateAutoTypeId("ps2psp", qn), qn, t);
        }
      }
    }
  }

  // Inventory DVP / MPG VU overlays into ps2psp.vu_overlays metadata + DataSymbols at each LMA!
  const auto overlays = discover_vu_overlays(raw, elf);
  if (!overlays.empty()) {
    std::vector<Ref<Metadata>> md_list;
    md_list.reserve(overlays.size());
    for (const auto& ov : overlays) {
      std::map<std::string, Ref<Metadata>> kv;
      kv["name"] = new Metadata(ov.name);
      kv["lma"] = new Metadata(static_cast<uint64_t>(ov.lma));
      kv["vma"] = new Metadata(static_cast<uint64_t>(ov.vma));
      kv["file_offset"] = new Metadata(ov.file_offset);
      kv["size"] = new Metadata(static_cast<uint64_t>(ov.size));
      kv["unit"] = new Metadata(static_cast<uint64_t>(ov.unit));
      md_list.push_back(new Metadata(kv));
      if (view->IsValidOffset(ov.lma)) {
        view->DefineAutoSymbol(new Symbol(DataSymbol, "vu_overlay_" + ov.name, ov.lma));
      }
    }
    view->StoreMetadata("ps2psp.vu_overlays", new Metadata(md_list));
  }

  // Import ELF symbols (excluding .vutext non-code ranges)
  import_elf_symbols(view, plat, elf, 0, non_code_ranges);

  view->StoreMetadata("ps2psp.entry", new Metadata(out_entry));
  if (out_entry != 0 && view->IsValidOffset(out_entry)) {
    if (!view->GetSymbolByAddress(out_entry)) {
      view->DefineAutoSymbol(new Symbol(FunctionSymbol, "_start", out_entry));
    }
    view->AddEntryPointForAnalysis(plat, out_entry);
  }
  return true;
}

void register_ps2_ee_view() { BinaryViewType::Register(new Ps2EeBinaryViewType()); }

}  // namespace ps2psp::loader
