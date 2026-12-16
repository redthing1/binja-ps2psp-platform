#include "loader/psp_view.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "data/mmio_tables.hpp"
#include "data/psp_nids.hpp"
#include "loader/elf_common.hpp"

using namespace BinaryNinja;

namespace ps2psp::loader {

namespace {

constexpr uint32_t kPspUserDefaultBase = 0x08804000u;
constexpr uint32_t kPspKernelDefaultBase = 0x88000000u;

struct SceModuleInfoData {
  bool valid = false;
  uint64_t file_offset = 0;
  uint64_t vaddr = 0;
  uint16_t mod_attribute = 0;
  uint8_t mod_version[2] = {0, 0};
  std::string mod_name;
  uint32_t gp_value = 0;
  uint32_t ent_top = 0;
  uint32_t ent_end = 0;
  uint32_t stub_top = 0;
  uint32_t stub_end = 0;
};

bool is_psp_encrypted_magic(BinaryView* raw, std::string& kind_out) {
  if (!raw || raw->GetLength() < 4) return false;
  uint8_t m[4];
  if (raw->Read(m, 0, 4) < 4) return false;
  if (std::memcmp(m, "~PSP", 4) == 0) {
    kind_out = "~PSP";
    return true;
  }
  if (std::memcmp(m, "~SCE", 4) == 0) {
    kind_out = "~SCE";
    return true;
  }
  return false;
}

bool is_psp_elf(BinaryView* raw) {
  std::string enc_kind;
  if (is_psp_encrypted_magic(raw, enc_kind)) {
    LogWarn("PSP module is encrypted (%s header); decrypt (e.g. with pspdecrypt) before loading in Binary Ninja.",
            enc_kind.c_str());
    return false;
  }
  Elf32Ehdr ehdr;
  if (!parse_elf32_ehdr(raw, ehdr)) return false;
  if (ehdr.e_machine != kElfEmMips) return false;
  if (ehdr.e_type == kElfEtScePrx) return true;
  const uint8_t mach = static_cast<uint8_t>((ehdr.e_flags >> 16) & 0xFFu);
  if (mach == 0xA2u) return true;  // E_MIPS_MACH_ALLEGREX
  // Fallback: check for .rodata.sceModuleInfo section in static PSP ELF
  Elf32Image elf;
  if (parse_elf32(raw, elf, false) && elf.find_section(".rodata.sceModuleInfo")) return true;
  return false;
}

uint32_t align_up_u32(uint32_t v, uint32_t a) {
  if (a <= 1) return v;
  return (v + (a - 1u)) & ~(a - 1u);
}

bool parse_modinfo_at(BinaryView* raw, uint64_t foff, bool validate_fields, SceModuleInfoData& info,
                      bool& kernel_flag) {
  if (foff + 52 > raw->GetLength()) return false;
  uint8_t b[52];
  if (raw->Read(b, foff, 52) < 52) return false;

  const char* np = reinterpret_cast<const char*>(b + 4);
  const void* nul = std::memchr(np, '\0', 28);
  const size_t nlen = nul ? static_cast<size_t>(static_cast<const char*>(nul) - np) : 28u;
  const uint32_t ent_top = rd_u32_le(b + 0x24);
  const uint32_t ent_end = rd_u32_le(b + 0x28);
  const uint32_t stub_top = rd_u32_le(b + 0x2C);
  const uint32_t stub_end = rd_u32_le(b + 0x30);

  if (validate_fields) {
    if (nlen == 0) return false;
    for (size_t i = 0; i < nlen; ++i) {
      const uint8_t c = static_cast<uint8_t>(np[i]);
      if (c < 0x20 || c > 0x7E) return false;
    }
    if (ent_top > ent_end || (ent_end - ent_top) > 0x100000u) return false;
    if (stub_top > stub_end || (stub_end - stub_top) > 0x100000u) return false;
  }

  info.valid = true;
  info.file_offset = foff;
  info.mod_attribute = rd_u16_le(b + 0);
  info.mod_version[0] = b[2];
  info.mod_version[1] = b[3];
  info.mod_name.assign(np, nlen);
  info.gp_value = rd_u32_le(b + 0x20);
  info.ent_top = ent_top;
  info.ent_end = ent_end;
  info.stub_top = stub_top;
  info.stub_end = stub_end;
  if (info.mod_attribute & 0x1000u) kernel_flag = true;
  return true;
}

SceModuleInfoData locate_modinfo(BinaryView* raw, const Elf32Image& elf, bool& kernel_flag) {
  SceModuleInfoData info;
  kernel_flag = false;

  if (const auto* sh = elf.find_section(".rodata.sceModuleInfo"); sh && sh->sh_size >= 52) {
    parse_modinfo_at(raw, sh->sh_offset, false, info, kernel_flag);
    return info;
  }

  if (!elf.phdrs.empty() && elf.phdrs[0].p_type == kPtLoad && elf.phdrs[0].p_paddr != 0) {
    const uint32_t paddr = elf.phdrs[0].p_paddr;
    if (paddr & 0x80000000u) kernel_flag = true;
    const uint32_t masked = paddr & 0x7FFFFFFFu;
    // p_paddr in Sony PSP ELFs/PRXs is either a direct file offset (stripped PRX/BOOT.BIN) or vaddr.
    if (masked + 52 <= raw->GetLength() && parse_modinfo_at(raw, masked, true, info, kernel_flag)) {
      return info;
    }
    uint64_t foff = 0;
    if (elf.vaddr_to_file_off(masked, foff)) {
      parse_modinfo_at(raw, foff, true, info, kernel_flag);
    }
  }
  return info;
}

struct LoadedSeg {
  size_t phdr_index = 0;
  uint32_t orig_vaddr = 0;
  uint32_t mapped_vaddr = 0;
  uint32_t filesz = 0;
  uint32_t memsz = 0;
  std::vector<uint8_t> data;
};

// Helper to read/write inside loaded segments by (seg_index, rel_offset).
bool seg_read_u32(const std::vector<LoadedSeg>& segs, size_t seg_idx, uint32_t off, uint32_t& out) {
  if (seg_idx >= segs.size() || static_cast<uint64_t>(off) + 4u > segs[seg_idx].data.size()) return false;
  out = rd_u32_le(segs[seg_idx].data.data() + off);
  return true;
}

bool seg_write_u32(std::vector<LoadedSeg>& segs, size_t seg_idx, uint32_t off, uint32_t val) {
  if (seg_idx >= segs.size() || static_cast<uint64_t>(off) + 4u > segs[seg_idx].data.size()) return false;
  wr_u32_le(segs[seg_idx].data.data() + off, val);
  return true;
}

// Map ELF PT_LOAD phdr index -> index in `segs`.
bool find_loaded_seg(const std::vector<LoadedSeg>& segs, size_t phdr_idx, size_t& out_idx) {
  for (size_t i = 0; i < segs.size(); ++i) {
    if (segs[i].phdr_index == phdr_idx) {
      out_idx = i;
      return true;
    }
  }
  return false;
}

// Apply PSP Type A (0x700000A0) relocations from a raw buffer of 8-byte Elf32_Rel entries.
// Pre-reads original target words, pairs HI16 with next LO16 OR R_MIPS_16, UB-safe signed carry!
void apply_psp_type_a(const uint8_t* rp, size_t byte_len, std::vector<LoadedSeg>& segs) {
  struct RelEnt {
    uint32_t off;
    uint8_t type;
    uint8_t ofs_seg;
    uint8_t addr_seg;
  };
  const size_t n = byte_len / 8;
  std::vector<RelEnt> rels;
  rels.reserve(n);
  // Pre-read all original words so overlapping/chained relocs read authentic original immediates.
  std::unordered_map<uint64_t, uint32_t> orig_words;
  orig_words.reserve(n);

  for (size_t i = 0; i < n; ++i) {
    const uint32_t r_off = rd_u32_le(rp + i * 8 + 0);
    const uint32_t r_info = rd_u32_le(rp + i * 8 + 4);
    RelEnt e{
        r_off,
        static_cast<uint8_t>(r_info & 0xFFu),
        static_cast<uint8_t>((r_info >> 8) & 0xFFu),
        static_cast<uint8_t>((r_info >> 16) & 0xFFu),
    };
    rels.push_back(e);
    size_t si = 0;
    uint32_t w = 0;
    if (find_loaded_seg(segs, e.ofs_seg, si) && seg_read_u32(segs, si, e.off, w)) {
      orig_words[(static_cast<uint64_t>(si) << 32) | e.off] = w;
    }
  }

  // O(N) backward pass to pair each R_MIPS_HI16 with the next LO16 (6) or R_MIPS_16 (1),
  // skipping intervening non-LO relocs (e.g. R_MIPS_NONE/26/32/HI16) per PPSSPP/LoadCore.
  std::vector<size_t> next_lo(rels.size(), rels.size());
  size_t next_lo_any = rels.size();
  size_t next_lo_by_seg[256];
  std::fill(std::begin(next_lo_by_seg), std::end(next_lo_by_seg), rels.size());
  for (size_t i = rels.size(); i-- > 0;) {
    const auto& r = rels[i];
    if (r.type == 6 || r.type == 1) {
      next_lo_any = i;
      next_lo_by_seg[r.addr_seg] = i;
    } else if (r.type == 5) {
      next_lo[i] = (next_lo_by_seg[r.addr_seg] != rels.size()) ? next_lo_by_seg[r.addr_seg] : next_lo_any;
    }
  }

  for (size_t i = 0; i < rels.size(); ++i) {
    const auto& r = rels[i];
    if (r.type == 0) continue;
    size_t osi = 0, asi = 0;
    if (!find_loaded_seg(segs, r.ofs_seg, osi) || !find_loaded_seg(segs, r.addr_seg, asi)) continue;
    // Per Sony LoadCore / PPSSPP ElfReader, PRX Type A words targeting addr_seg are segment-relative (base 0).
    const uint32_t rel_base = segs[asi].mapped_vaddr;
    uint32_t w = 0;
    if (!seg_read_u32(segs, osi, r.off, w)) continue;

    switch (r.type) {
      case 1:  // R_MIPS_16
      case 6:  // R_MIPS_LO16
        w = (w & 0xFFFF0000u) | static_cast<uint16_t>((w + rel_base) & 0xFFFFu);
        seg_write_u32(segs, osi, r.off, w);
        break;
      case 7:  // R_MIPS_GPREL16: $gp-relative offset is invariant under module relocation.
        break;
      case 2:  // R_MIPS_32 (unaligned allowed!)
        seg_write_u32(segs, osi, r.off, w + rel_base);
        break;
      case 4: {  // R_MIPS_26
        const uint32_t tgt = ((w & 0x03FFFFFFu) + (rel_base >> 2)) & 0x03FFFFFFu;
        seg_write_u32(segs, osi, r.off, (w & 0xFC000000u) | tgt);
        break;
      }
      case 5: {  // R_MIPS_HI16: pair with next LO16 (6) or R_MIPS_16 (1)
        const size_t j = next_lo[i];
        if (j >= rels.size()) break;  // Unpaired HI16: leave instruction untouched
        int32_t lo_addend = 0;
        size_t lsi = 0;
        if (find_loaded_seg(segs, rels[j].ofs_seg, lsi)) {
          const uint64_t key = (static_cast<uint64_t>(lsi) << 32) | rels[j].off;
          if (auto it = orig_words.find(key); it != orig_words.end()) {
            lo_addend = sext16(it->second & 0xFFFFu);
          }
        }
        // UB-safe unsigned carry arithmetic (critical for 0x88000000 kernel addresses!).
        const uint32_t orig_full = ((w & 0xFFFFu) << 16) + static_cast<uint32_t>(lo_addend);
        const uint32_t new_full = orig_full + rel_base;
        const uint16_t new_hi = static_cast<uint16_t>((new_full + 0x8000u) >> 16);
        seg_write_u32(segs, osi, r.off, (w & 0xFFFF0000u) | new_hi);
        break;
      }
      default:
        break;
    }
  }
}

// Apply PSP Type B (0x700000A1) compressed relocation bytecode (matches PPSSPP & uofw LoadCore!).
void apply_psp_type_b(const uint8_t* buf, size_t len, size_t rel_seg_idx, bool is_reboot_core,
                      std::vector<LoadedSeg>& segs) {
  const uint8_t* p = buf;
  const uint8_t* end = buf + len;
  auto have = [&](size_t n) { return static_cast<size_t>(end - p) >= n; };
  if (!have(4)) return;

  const uint32_t flag_bits = p[2];
  const uint32_t type_bits = p[3];
  uint32_t seg_bits = 1;
  while ((1u << seg_bits) < rel_seg_idx) ++seg_bits;
  if (flag_bits + seg_bits + type_bits > 16) return;
  p += 4;

  if (!have(1)) return;
  const uint8_t* flag_table = p;
  const uint8_t flag_table_size = flag_table[0];
  if (flag_table_size < 1 || !have(flag_table_size)) return;
  p += flag_table_size;

  if (!have(1)) return;
  const uint8_t* type_table = p;
  const uint8_t type_table_size = type_table[0];
  if (type_table_size < 1 || !have(type_table_size)) return;
  p += type_table_size;

  // uofw reboot.bin special type remapping for sysmem/loadcore
  static constexpr uint8_t kRebootTypeMap[8] = {0, 3, 6, 7, 1, 2, 4, 5};

  uint32_t off_seg = 0;
  uint32_t rel_base = 0;
  int last_type = -1;
  int32_t lo16 = 0;

  while (p < end) {
    if (!have(2)) return;
    // Byte-wise little-endian read (odd-aligned u16 stream after odd-length tables!)
    const uint16_t cmd = static_cast<uint16_t>(p[0] | (p[1] << 8));
    p += 2;

    const uint32_t f_idx = flag_bits ? (cmd & ((1u << flag_bits) - 1u)) : 0u;
    if (f_idx >= flag_table_size) return;
    const uint8_t flag = flag_table[f_idx];

    const uint32_t seg = seg_bits ? ((cmd >> flag_bits) & ((1u << seg_bits) - 1u)) : 0u;

    if ((flag & 0x01u) == 0) {
      // Base-set command: preserves `last_type`!
      off_seg = seg;
      if ((flag & 0x06u) == 0) {
        rel_base = cmd >> (seg_bits + flag_bits);
      } else if ((flag & 0x06u) == 4) {
        if (!have(4)) return;
        rel_base = rd_u32_le(p);
        p += 4;
      } else {
        rel_base = 0;
      }
      continue;
    }

    const uint32_t t_idx = type_bits ? ((cmd >> (flag_bits + seg_bits)) & ((1u << type_bits) - 1u)) : 0u;
    if (t_idx >= type_table_size) return;
    uint8_t rtype = type_table[t_idx];
    if (is_reboot_core && rtype < 8) rtype = kRebootTypeMap[rtype];

    const uint32_t addr_seg = seg;
    const uint32_t shift_total = flag_bits + seg_bits + type_bits;

    if ((flag & 0x06u) == 0x00u) {
      const int32_t signed_cmd = static_cast<int16_t>(cmd);
      const int32_t delta = signed_cmd >> shift_total;
      rel_base += static_cast<uint32_t>(delta);
    } else if ((flag & 0x06u) == 0x02u) {
      if (!have(2)) return;
      const int32_t hi = static_cast<int16_t>(cmd) >> shift_total;
      const uint16_t lo = static_cast<uint16_t>(p[0] | (p[1] << 8));
      p += 2;
      const uint32_t delta = (static_cast<uint32_t>(hi) << 16) | lo;
      rel_base += delta;
    } else if ((flag & 0x06u) == 0x04u) {
      if (!have(4)) return;
      rel_base = rd_u32_le(p);
      p += 4;
    }

    if ((flag & 0x38u) == 0x00u) {
      lo16 = 0;
    } else if ((flag & 0x38u) == 0x08u) {
      // Reuse previous lo16 ONLY if last_type == 4 (HI16)!
      if (last_type != 4) lo16 = 0;
    } else if ((flag & 0x38u) == 0x10u) {
      if (!have(2)) return;
      lo16 = static_cast<int16_t>(p[0] | (p[1] << 8));
      p += 2;
    }

    size_t osi = 0, asi = 0;
    if (find_loaded_seg(segs, off_seg, osi) && find_loaded_seg(segs, addr_seg, asi)) {
      const uint32_t relocate_to = segs[asi].mapped_vaddr;
      uint32_t op = 0;
      if (seg_read_u32(segs, osi, rel_base, op)) {
        switch (rtype) {
          case 0:  // R_MIPS_NONE (falls through to set last_type = 0!)
            break;
          case 2:  // R_MIPS_32
            op += relocate_to;
            seg_write_u32(segs, osi, rel_base, op);
            break;
          case 3:  // R_MIPS_26
          case 6:  // R_MIPS_J26
          case 7: {  // R_MIPS_JAL26
            op = (op & 0xFC000000u) | (((op & 0x03FFFFFFu) + (relocate_to >> 2)) & 0x03FFFFFFu);
            if (rtype == 6) op = (op & 0x03FFFFFFu) | 0x08000000u;
            else if (rtype == 7) op = (op & 0x03FFFFFFu) | 0x0C000000u;
            seg_write_u32(segs, osi, rel_base, op);
            break;
          }
          case 4: {  // R_MIPS_HI16
            const uint32_t addr = ((op & 0xFFFFu) << 16) + static_cast<uint32_t>(lo16) + relocate_to;
            const uint16_t hi = static_cast<uint16_t>((addr + 0x8000u) >> 16);
            op = (op & 0xFFFF0000u) | hi;
            seg_write_u32(segs, osi, rel_base, op);
            break;
          }
          case 1:
          case 5: {  // R_MIPS_LO16
            op = (op & 0xFFFF0000u) | static_cast<uint16_t>((op + relocate_to) & 0xFFFFu);
            seg_write_u32(segs, osi, rel_base, op);
            break;
          }
          default:
            break;
        }
      }
    }
    last_type = rtype;
  }
}

std::string read_cstr(BinaryView* view, uint64_t addr, size_t max_len = 128) {
  if (!view || addr == 0 || !view->IsValidOffset(addr)) return {};
  DataBuffer buf = view->ReadBuffer(addr, max_len);
  const auto* p = static_cast<const char*>(buf.GetData());
  const void* nul = std::memchr(p, '\0', buf.GetLength());
  return std::string(p, nul ? static_cast<size_t>(static_cast<const char*>(nul) - p) : buf.GetLength());
}

class PspBinaryView final : public BinaryView {
  uint64_t m_entry = 0;

 public:
  explicit PspBinaryView(BinaryView* data) : BinaryView("PSP", data->GetFile(), data) {}

  bool Init() override { return populate_psp_view(this, false, m_entry); }

  bool PerformIsExecutable() const override { return true; }
  uint64_t PerformGetEntryPoint() const override { return m_entry; }
  BNEndianness PerformGetDefaultEndianness() const override { return LittleEndian; }
  size_t PerformGetAddressSize() const override { return 4; }
};

class PspBinaryViewType final : public BinaryViewType {
 public:
  PspBinaryViewType() : BinaryViewType("PSP", "PSP") {}

  Ref<BinaryView> Create(BinaryView* data) override { return new PspBinaryView(data); }

  bool IsTypeValidForData(BinaryView* data) override { return is_psp_elf(data); }
};

}  // namespace

bool populate_psp_view(BinaryView* view, bool clear_existing, uint64_t& out_entry) {
  if (!view) return false;
  const bool backed = view->GetFile() && view->GetFile()->IsBackedByDatabase(view->GetTypeName());
  Ref<BinaryView> raw = view->GetParentView();
  if (!raw) return false;

  Elf32Image elf;
  if (!parse_elf32(raw, elf, !backed)) return false;

  Ref<Architecture> arch = Architecture::GetByName("psp-allegrex");
  Ref<Platform> plat = Platform::GetByName("psp-allegrex");
  if (!arch || !plat) return false;

  if (!clear_existing) {
    view->SetDefaultArchitecture(arch);
    view->SetDefaultPlatform(plat);
  } else {
    clear_auto_segments_and_sections(view, !backed);
  }

  bool is_kernel = false;
  SceModuleInfoData mod = locate_modinfo(raw, elf, is_kernel);
  const bool is_prx = (elf.ehdr.e_type == kElfEtScePrx);

  uint32_t prx_base = 0;
  if (is_prx) {
    const uint32_t align = (!elf.phdrs.empty() && elf.phdrs[0].p_align > 0x100u &&
                            elf.phdrs[0].p_align <= 0x100000u &&
                            (elf.phdrs[0].p_align & (elf.phdrs[0].p_align - 1u)) == 0)
                               ? elf.phdrs[0].p_align
                               : 0x100u;
    prx_base = align_up_u32(is_kernel ? kPspKernelDefaultBase : kPspUserDefaultBase, align);
  }

  const uint64_t raw_len = raw->GetLength();
  std::vector<LoadedSeg> segs;
  uint64_t next_vaddr = prx_base;
  for (size_t pi = 0; pi < elf.phdrs.size(); ++pi) {
    const auto& ph = elf.phdrs[pi];
    if (ph.p_type != kPtLoad || ph.p_memsz == 0) continue;
    LoadedSeg ls;
    ls.phdr_index = pi;
    ls.orig_vaddr = ph.p_vaddr;
    if (is_prx) {
      const uint32_t align = (ph.p_align > 1 && ph.p_align <= 0x100000u &&
                              (ph.p_align & (ph.p_align - 1u)) == 0)
                                 ? ph.p_align
                                 : 16u;
      const uint64_t cand = static_cast<uint64_t>(prx_base) + ph.p_vaddr;
      const uint64_t aligned_next = (next_vaddr + (align - 1u)) & ~static_cast<uint64_t>(align - 1u);
      const uint64_t mapped = (segs.empty() || cand >= next_vaddr) ? cand : aligned_next;
      if (mapped + ph.p_memsz > 0x100000000ull) continue;
      ls.mapped_vaddr = static_cast<uint32_t>(mapped);
      next_vaddr = mapped + ph.p_memsz;
    } else {
      ls.mapped_vaddr = ph.p_vaddr;
    }
    const uint64_t eff_filesz = std::min<uint64_t>(
        std::min<uint64_t>(ph.p_filesz, ph.p_memsz), ph.p_offset < raw_len ? (raw_len - ph.p_offset) : 0u);
    ls.filesz = static_cast<uint32_t>(eff_filesz);
    ls.memsz = ph.p_memsz;
    if (is_prx && eff_filesz > 0) {
      DataBuffer fbuf = raw->ReadBuffer(ph.p_offset, eff_filesz);
      ls.data.assign(static_cast<const uint8_t*>(fbuf.GetData()),
                     static_cast<const uint8_t*>(fbuf.GetData()) + fbuf.GetLength());
      if (ls.data.size() < eff_filesz) ls.data.resize(static_cast<size_t>(eff_filesz), 0);
    }
    segs.push_back(std::move(ls));
  }
  if (segs.empty()) return false;

  const uint32_t primary_rebase = segs[0].mapped_vaddr - segs[0].orig_vaddr;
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
    return static_cast<uint64_t>(orig_v) + primary_rebase;
  };

  if (is_prx) {
    bool applied_sec_relA = false;
    for (const auto& sh : elf.shdrs) {
      if (sh.sh_type != kShtPspRel1 || sh.sh_size < 8) continue;
      if (sh.sh_info != 0 && sh.sh_info < elf.shdrs.size() && !(elf.shdrs[sh.sh_info].sh_flags & kShfAlloc)) continue;
      if (sh.sh_offset <= raw->GetLength() && sh.sh_size <= raw->GetLength() - sh.sh_offset) {
        DataBuffer rbuf = raw->ReadBuffer(sh.sh_offset, sh.sh_size);
        apply_psp_type_a(static_cast<const uint8_t*>(rbuf.GetData()), rbuf.GetLength(), segs);
        applied_sec_relA = true;
      }
    }
    // Only sysmem.prx and loadcore.prx are relocated by reboot.bin's alternate Type B type map.
    const bool is_reboot_core = (mod.mod_name == "sceSystemMemoryManager" || mod.mod_name == "sceLoaderCore");
    for (size_t pi = 0; pi < elf.phdrs.size(); ++pi) {
      const auto& ph = elf.phdrs[pi];
      if (ph.p_type == kPtPspRel1 && !applied_sec_relA && ph.p_filesz >= 8 &&
          ph.p_offset <= raw->GetLength() && ph.p_filesz <= raw->GetLength() - ph.p_offset) {
        DataBuffer rbuf = raw->ReadBuffer(ph.p_offset, ph.p_filesz);
        apply_psp_type_a(static_cast<const uint8_t*>(rbuf.GetData()), rbuf.GetLength(), segs);
      } else if (ph.p_type == kPtPspRel2 && ph.p_filesz >= 6 &&
                 ph.p_offset <= raw->GetLength() && ph.p_filesz <= raw->GetLength() - ph.p_offset) {
        DataBuffer rbuf = raw->ReadBuffer(ph.p_offset, ph.p_filesz);
        apply_psp_type_b(static_cast<const uint8_t*>(rbuf.GetData()), rbuf.GetLength(), pi, is_reboot_core, segs);
      }
    }
  }

  // Build precise per-section permission ranges so .text stays RX (non-writable for jump-table recovery),
  // .rodata/.lib.* stay RO, and .data stays RW (non-executable so linear sweep skips strings/data).
  std::vector<SectionPermRange> sec_perms;
  for (const auto& sh : elf.shdrs) {
    if (sh.sh_size == 0 || !(sh.sh_flags & kShfAlloc)) continue;
    const bool force_ro = sh.name.rfind(".rodata", 0) == 0 || sh.name.rfind(".lib.ent", 0) == 0 ||
                          sh.name.rfind(".lib.stub", 0) == 0 || sh.name == ".lit4" || sh.name == ".lit8";
    const uint64_t s = rebase_vaddr(sh.sh_addr);
    sec_perms.push_back({s, s + sh.sh_size, elf_shf_to_bn_flags(sh.sh_flags, force_ro)});
  }

  // Always rebuild segments, sections, and hardware regions (required on .bndb reopen too!).
  for (size_t i = 0; i < segs.size(); ++i) {
    const auto& ph = elf.phdrs[segs[i].phdr_index];
    map_pt_load_with_sections(view, ph, segs[i].mapped_vaddr, sec_perms, "psp_seg" + std::to_string(i),
                              is_prx ? &segs[i].data : nullptr);
  }

  bool has_nonzero_bss_sec = false;
  for (const auto& sh : elf.shdrs) {
    if (sh.name.empty() || sh.sh_size == 0 || !(sh.sh_flags & kShfAlloc)) continue;
    const uint64_t s = rebase_vaddr(sh.sh_addr);
    BNSectionSemantics sem = ReadOnlyDataSectionSemantics;
    if (sh.name.rfind(".rodata", 0) == 0 || sh.name.rfind(".lib.ent", 0) == 0 ||
        sh.name.rfind(".lib.stub", 0) == 0 || sh.name == ".lit4" || sh.name == ".lit8") {
      sem = ReadOnlyDataSectionSemantics;
    } else if (sh.sh_flags & kShfExecinstr) {
      sem = ReadOnlyCodeSectionSemantics;
    } else if ((sh.sh_flags & kShfWrite) || sh.sh_type == kShtNobits) {
      sem = ReadWriteDataSectionSemantics;
    }
    if (sh.name == ".bss" || sh.sh_type == kShtNobits) has_nonzero_bss_sec = true;
    view->AddAutoSection(sh.name, s, sh.sh_size, sem);
  }
  if (!has_nonzero_bss_sec) {
    for (const auto& ls : segs) {
      if (ls.memsz > ls.filesz) {
        view->AddAutoSection(".bss", static_cast<uint64_t>(ls.mapped_vaddr) + ls.filesz, ls.memsz - ls.filesz,
                             ReadWriteDataSectionSemantics);
      }
    }
  }

  add_unbacked_region_if_free(view, "PSP_SCRATCHPAD", 0x00010000, 0x4000,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);
  add_unbacked_region_if_free(view, "PSP_VRAM", 0x04000000, 0x200000,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);
  add_unbacked_region_if_free(view, "PSP_MMIO_SYS", 0xBC100000, 0x800000,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);
  add_unbacked_region_if_free(view, "PSP_MMIO_GE", 0xBD400000, 0x1000,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);
  add_unbacked_region_if_free(view, "PSP_MMIO_KIRK", 0xBDE00000, 0x1000,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);
  add_unbacked_region_if_free(view, "PSP_MMIO_IO", 0xBE000000, 0x300000,
                              SegmentReadable | SegmentWritable | SegmentContainsData,
                              ReadWriteDataSectionSemantics);

  if (clear_existing) {
    prune_unmapped_auto_artifacts(view);
  }

  out_entry = (elf.ehdr.e_entry != 0) ? rebase_vaddr(elf.ehdr.e_entry) : 0;
  if (backed) {
    if (auto md = view->QueryMetadata("ps2psp.entry"); md && md->IsUnsignedInteger()) {
      out_entry = md->GetUnsignedInteger();
    }
    return true;
  }

  view->StoreMetadata("ps2psp.module_base", new Metadata(static_cast<uint64_t>(segs[0].mapped_vaddr)));
  view->StoreMetadata("ps2psp.is_prx", new Metadata(is_prx));
  data::apply_mmio_table(view, data::psp_mmio_begin(), data::psp_mmio_end());

  // Import core PSP SDK typedefs/structs into view so prototypes & HLIL/Data renderers preserve names.
  if (auto libs = plat->GetTypeLibrariesByName("psp-sdk"); !libs.empty()) {
    for (const char* tname :
         {"SceResult", "PspGeCmd", "SceUID", "SceSize", "SceSSize", "SceOff", "SceMode", "SceModuleInfo",
          "SceKernelThreadInfo", "SceKernelSemaInfo", "SceIoStat", "SceIoDirent", "SceCtrlData", "SceGeContext",
          "ScePspFVector4", "ScePspFMatrix4"}) {
      QualifiedName qn(tname);
      if (!view->GetTypeByName(qn)) {
        if (Ref<Type> t = libs[0]->GetNamedType(qn)) {
          view->DefineType(Type::GenerateAutoTypeId("ps2psp", qn), qn, t);
        }
      }
    }
  }

  uint64_t modinfo_vaddr = 0;
  if (mod.valid) {
    if (const auto* msh = elf.find_section(".rodata.sceModuleInfo"); msh && msh->sh_addr != 0) {
      modinfo_vaddr = rebase_vaddr(msh->sh_addr);
    } else {
      uint64_t orig_v = 0;
      if (elf.file_off_to_vaddr(mod.file_offset, orig_v)) {
        modinfo_vaddr = rebase_vaddr(static_cast<uint32_t>(orig_v));
      }
    }
  }

  if (modinfo_vaddr != 0 && view->IsValidOffset(modinfo_vaddr)) {
    view->StoreMetadata("ps2psp.modinfo_addr", new Metadata(modinfo_vaddr));
    uint8_t mb[52];
    if (view->Read(mb, modinfo_vaddr, 52) == 52) {
      uint32_t gp = rd_u32_le(mb + 0x20);
      if (gp != 0) {
        if (is_prx && gp < segs[0].mapped_vaddr) {
          gp = static_cast<uint32_t>(rebase_vaddr(gp));
        }
        view->StoreMetadata("ps2psp.gp", new Metadata(static_cast<uint64_t>(gp)));
      }
    }
    if (!mod.mod_name.empty()) {
      view->StoreMetadata("ps2psp.psp_module_name", new Metadata(mod.mod_name));
    }
    resolve_psp_module_tables(view, plat, modinfo_vaddr);
  }

  import_elf_symbols(view, plat, elf, rebase_vaddr);

  if (out_entry != 0 && view->IsValidOffset(out_entry) && view->IsOffsetExecutable(out_entry)) {
    if (!view->GetSymbolByAddress(out_entry)) {
      view->DefineAutoSymbol(new Symbol(FunctionSymbol, "_start", out_entry));
    }
    view->AddEntryPointForAnalysis(plat, out_entry);
  } else {
    out_entry = 0;
  }
  if (out_entry == 0) {
    if (auto sym = view->GetSymbolByRawName("module_start")) {
      out_entry = sym->GetAddress();
    }
  }
  if (out_entry != 0) view->StoreMetadata("ps2psp.entry", new Metadata(out_entry));
  return true;
}

void resolve_psp_module_tables(BinaryView* view, Platform* plat, uint64_t modinfo_addr) {
  if (!view || !plat || modinfo_addr == 0 || !view->IsValidOffset(modinfo_addr)) return;

  uint8_t mb[52];
  if (view->Read(mb, modinfo_addr, 52) < 52) return;

  Ref<TypeLibrary> sdk_tl;
  auto libs = plat->GetTypeLibrariesByName("psp-sdk");
  if (!libs.empty()) sdk_tl = libs[0];

  view->DefineAutoSymbol(new Symbol(DataSymbol, "module_info", modinfo_addr));
  if (sdk_tl) {
    if (Ref<Type> mi_ty = sdk_tl->GetNamedType(QualifiedName("SceModuleInfo"))) {
      QualifiedName qn("SceModuleInfo");
      if (!view->GetTypeByName(qn)) {
        view->DefineType(Type::GenerateAutoTypeId("ps2psp", qn), qn, mi_ty);
      }
      view->DefineDataVariable(modinfo_addr, Confidence<Ref<Type>>(Type::NamedType(view, qn), BN_DEFAULT_CONFIDENCE));
    }
  }

  // Resolve module load base and PRX status from metadata (never view->GetSegments()[0] which hits PSP_SCRATCHPAD!).
  uint64_t module_base = 0;
  if (auto md = view->QueryMetadata("ps2psp.module_base"); md && md->IsUnsignedInteger()) {
    module_base = md->GetUnsignedInteger();
  } else {
    for (const auto& seg : view->GetSegments()) {
      if (seg && (seg->GetFlags() & SegmentExecutable)) {
        module_base = seg->GetStart();
        break;
      }
    }
  }
  bool is_prx = true;
  if (auto md = view->QueryMetadata("ps2psp.is_prx"); md && md->IsBoolean()) {
    is_prx = md->GetBoolean();
  }
  auto fix_ptr = [&](uint32_t raw_ptr) -> uint64_t {
    if (raw_ptr == 0) return 0;
    if (is_prx && module_base != 0 && raw_ptr < module_base && view->IsValidOffset(module_base + raw_ptr)) {
      return module_base + raw_ptr;
    }
    return raw_ptr;
  };

  const uint64_t ent_top = fix_ptr(rd_u32_le(mb + 0x24));
  const uint64_t ent_end = fix_ptr(rd_u32_le(mb + 0x28));
  const uint64_t stub_top = fix_ptr(rd_u32_le(mb + 0x2C));
  const uint64_t stub_end = fix_ptr(rd_u32_le(mb + 0x30));

  // 1. Parse .lib.ent exports (including syslib module_start/module_stop/module_info)
  if (ent_top != 0 && ent_end > ent_top && ent_end - ent_top <= 0x100000) {
    for (uint64_t cur = ent_top; cur + 16 <= ent_end;) {
      uint8_t eb[20];
      if (view->Read(eb, cur, 16) < 16) break;
      const uint32_t name_ptr = rd_u32_le(eb + 0);
      const uint8_t len_words = eb[8];
      const uint8_t vcount = eb[9];
      const uint16_t fcount = rd_u16_le(eb + 10);
      const uint64_t entry_tbl = fix_ptr(rd_u32_le(eb + 12));
      const uint64_t stride = (len_words >= 4 && len_words <= 8) ? static_cast<uint64_t>(len_words) * 4u : 16u;

      const std::string lib_name = (name_ptr == 0) ? "syslib" : read_cstr(view, fix_ptr(name_ptr));
      const uint32_t total = static_cast<uint32_t>(fcount) + vcount;
      if (entry_tbl != 0 && total > 0 && total <= 4096 && view->IsValidOffset(entry_tbl)) {
        DataBuffer tbuf = view->ReadBuffer(entry_tbl, static_cast<size_t>(total) * 8);
        if (tbuf.GetLength() >= static_cast<size_t>(total) * 8) {
          const auto* tp = static_cast<const uint8_t*>(tbuf.GetData());
          for (uint32_t i = 0; i < total; ++i) {
            const uint32_t nid = rd_u32_le(tp + i * 4);
            const uint64_t target = fix_ptr(rd_u32_le(tp + (total + i) * 4));
            if (target == 0 || !view->IsValidOffset(target)) continue;

            std::string_view resolved = data::lookup_psp_nid(lib_name, nid);
            if (resolved.empty()) resolved = data::lookup_psp_nid_any_lib(nid);
            std::string sym_name;
            if (!resolved.empty()) {
              sym_name.assign(resolved.data(), resolved.size());
            } else {
              char nid_hex[16];
              std::snprintf(nid_hex, sizeof(nid_hex), "_%08X", nid);
              sym_name = (lib_name.empty() ? std::string("export") : lib_name) + nid_hex;
            }

            if (i < fcount && view->IsOffsetExecutable(target)) {
              view->DefineAutoSymbol(new Symbol(FunctionSymbol, sym_name, target));
              Ref<Type> fty = sdk_tl ? sdk_tl->GetNamedObject(QualifiedName(sym_name)) : nullptr;
              Ref<Function> fn = view->AddFunctionForAnalysis(plat, target, false, fty);
              if (!fn) fn = view->GetAnalysisFunction(plat, target);
              if (fn && !fn->HasUserType() && fty) fn->SetAutoType(fty);
            } else {
              view->DefineAutoSymbol(new Symbol(DataSymbol, sym_name, target));
            }
          }
        }
      }
      cur += stride;
    }
  }

  // 2. Parse .lib.stub imports (len=5/6/7, nidTable, stubTable, optional vStubTable)
  if (stub_top != 0 && stub_end > stub_top && stub_end - stub_top <= 0x100000) {
    for (uint64_t cur = stub_top; cur + 20 <= stub_end;) {
      uint8_t sb[28];
      if (view->Read(sb, cur, 20) < 20) break;
      const uint32_t name_ptr = rd_u32_le(sb + 0);
      const uint8_t len_words = sb[8];
      const uint8_t vcount = sb[9];
      const uint16_t fcount = rd_u16_le(sb + 10);
      const uint64_t nid_tbl = fix_ptr(rd_u32_le(sb + 12));
      const uint64_t stub_tbl = fix_ptr(rd_u32_le(sb + 16));
      const uint64_t stride = (len_words >= 5 && len_words <= 8) ? static_cast<uint64_t>(len_words) * 4u : 20u;

      const std::string lib_name = read_cstr(view, fix_ptr(name_ptr));
      if (!lib_name.empty()) {
        view->DefineAutoSymbol(new Symbol(DataSymbol, "lib_stub_" + lib_name, cur));
      }

      if (nid_tbl != 0 && stub_tbl != 0 && fcount > 0 && fcount <= 4096 && view->IsValidOffset(nid_tbl)) {
        DataBuffer nbuf = view->ReadBuffer(nid_tbl, static_cast<size_t>(fcount) * 4);
        if (nbuf.GetLength() >= static_cast<size_t>(fcount) * 4) {
          const auto* np = static_cast<const uint8_t*>(nbuf.GetData());
          for (uint16_t i = 0; i < fcount; ++i) {
            const uint32_t nid = rd_u32_le(np + i * 4);
            const uint64_t stub_addr = stub_tbl + static_cast<uint64_t>(i) * 8u;
            if (!view->IsValidOffset(stub_addr)) continue;

            std::string_view resolved = data::lookup_psp_nid(lib_name, nid);
            if (resolved.empty()) resolved = data::lookup_psp_nid_any_lib(nid);
            std::string sym_name;
            if (!resolved.empty()) {
              sym_name.assign(resolved.data(), resolved.size());
            } else {
              char nid_hex[16];
              std::snprintf(nid_hex, sizeof(nid_hex), "_%08X", nid);
              sym_name = (lib_name.empty() ? std::string("unk") : lib_name) + nid_hex;
            }

            Ref<Symbol> sym = new Symbol(ImportedFunctionSymbol, sym_name, stub_addr);
            view->DefineAutoSymbol(sym);
            Ref<Type> fty = sdk_tl ? sdk_tl->GetNamedObject(QualifiedName(sym_name)) : nullptr;
            const auto* pe = data::lookup_psp_proto(sym_name);
            const bool is_noreturn = (pe && pe->noreturn) || (fty && !fty->CanReturn().GetValue());

            Ref<Function> fn = view->AddFunctionForAnalysis(plat, stub_addr, false, fty);
            if (!fn) fn = view->GetAnalysisFunction(plat, stub_addr);
            if (fn && !fn->HasUserType()) {
              if (fty) {
                fn->ApplyImportedTypes(sym, fty);
              }
              fn->SetAutoPure(Confidence<bool>(false, BN_FULL_CONFIDENCE));
              if (is_noreturn) {
                fn->SetAutoCanReturn(Confidence<bool>(false, BN_FULL_CONFIDENCE));
              }
            }
          }
        }
      }

      // Optional vStubTable (len >= 6, vcount > 0)
      if (len_words >= 6 && vcount > 0 && cur + 24 <= stub_end) {
        uint8_t vb[4];
        if (view->Read(vb, cur + 20, 4) == 4) {
          const uint64_t vtbl = fix_ptr(rd_u32_le(vb));
          if (vtbl != 0 && view->IsValidOffset(vtbl)) {
            DataBuffer vbuf = view->ReadBuffer(vtbl, static_cast<size_t>(vcount) * 8);
            const auto* vp = static_cast<const uint8_t*>(vbuf.GetData());
            for (uint8_t i = 0; i < vcount && static_cast<size_t>(i + 1) * 8u <= vbuf.GetLength(); ++i) {
              const uint64_t vaddr = fix_ptr(rd_u32_le(vp + i * 8));
              const uint32_t nid = rd_u32_le(vp + i * 8 + 4);
              if (vaddr == 0 || !view->IsValidOffset(vaddr)) continue;
              std::string_view resolved = data::lookup_psp_nid(lib_name, nid);
              if (!resolved.empty()) {
                view->DefineAutoSymbol(new Symbol(DataSymbol, std::string(resolved), vaddr));
              }
            }
          }
        }
      }

      cur += stride;
    }
  }
}

void register_psp_view() { BinaryViewType::Register(new PspBinaryViewType()); }

}  // namespace ps2psp::loader
