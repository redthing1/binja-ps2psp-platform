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

SceModuleInfoData locate_modinfo(BinaryView* raw, const Elf32Image& elf, bool& kernel_flag) {
  SceModuleInfoData info;
  kernel_flag = false;
  uint64_t foff = 0;
  bool found = false;

  if (const auto* sh = elf.find_section(".rodata.sceModuleInfo"); sh && sh->sh_size >= 52) {
    foff = sh->sh_offset;
    found = true;
  } else if (!elf.phdrs.empty() && elf.phdrs[0].p_type == kPtLoad && elf.phdrs[0].p_paddr != 0) {
    const uint32_t paddr = elf.phdrs[0].p_paddr;
    if (paddr & 0x80000000u) kernel_flag = true;
    const uint32_t masked = paddr & 0x7FFFFFFFu;
    // p_paddr in Sony PSP ELFs/PRXs is either a direct file offset (stripped PRX/BOOT.BIN) or vaddr.
    if (masked + 52 <= raw->GetLength()) {
      foff = masked;
      found = true;
    } else if (elf.vaddr_to_file_off(masked, foff)) {
      found = true;
    }
  }
  if (!found || foff + 52 > raw->GetLength()) return info;

  uint8_t b[52];
  if (raw->Read(b, foff, 52) < 52) return info;

  info.valid = true;
  info.file_offset = foff;
  info.mod_attribute = rd_u16_le(b + 0);
  info.mod_version[0] = b[2];
  info.mod_version[1] = b[3];
  const char* np = reinterpret_cast<const char*>(b + 4);
  const void* nul = std::memchr(np, '\0', 28);
  info.mod_name.assign(np, nul ? static_cast<size_t>(static_cast<const char*>(nul) - np) : 28);
  info.gp_value = rd_u32_le(b + 0x20);
  info.ent_top = rd_u32_le(b + 0x24);
  info.ent_end = rd_u32_le(b + 0x28);
  info.stub_top = rd_u32_le(b + 0x2C);
  info.stub_end = rd_u32_le(b + 0x30);
  if (info.mod_attribute & 0x1000u) kernel_flag = true;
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
  if (seg_idx >= segs.size() || off + 4 > segs[seg_idx].data.size()) return false;
  out = rd_u32_le(segs[seg_idx].data.data() + off);
  return true;
}

bool seg_write_u32(std::vector<LoadedSeg>& segs, size_t seg_idx, uint32_t off, uint32_t val) {
  if (seg_idx >= segs.size() || off + 4 > segs[seg_idx].data.size()) return false;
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

  for (size_t i = 0; i < rels.size(); ++i) {
    const auto& r = rels[i];
    if (r.type == 0) continue;
    size_t osi = 0, asi = 0;
    if (!find_loaded_seg(segs, r.ofs_seg, osi) || !find_loaded_seg(segs, r.addr_seg, asi)) continue;
    const uint32_t rel_base = segs[asi].mapped_vaddr - segs[asi].orig_vaddr;
    uint32_t w = 0;
    if (!seg_read_u32(segs, osi, r.off, w)) continue;

    switch (r.type) {
      case 1:  // R_MIPS_16
      case 6:  // R_MIPS_LO16
      case 7:  // R_MIPS_GPREL16
        w = (w & 0xFFFF0000u) | static_cast<uint16_t>((w + rel_base) & 0xFFFFu);
        seg_write_u32(segs, osi, r.off, w);
        break;
      case 2:  // R_MIPS_32 (unaligned allowed!)
        seg_write_u32(segs, osi, r.off, w + rel_base);
        break;
      case 4: {  // R_MIPS_26
        const uint32_t tgt = ((w & 0x03FFFFFFu) + (rel_base >> 2)) & 0x03FFFFFFu;
        seg_write_u32(segs, osi, r.off, (w & 0xFC000000u) | tgt);
        break;
      }
      case 5: {  // R_MIPS_HI16: pair with next LO16 (6) or R_MIPS_16 (1), skipping intervening HI16s
        int32_t lo_addend = 0;
        for (size_t j = i + 1; j < rels.size(); ++j) {
          if (rels[j].type == 5) continue;
          if (rels[j].type == 6 || rels[j].type == 1) {
            size_t lsi = 0;
            if (find_loaded_seg(segs, rels[j].ofs_seg, lsi)) {
              const uint64_t key = (static_cast<uint64_t>(lsi) << 32) | rels[j].off;
              if (auto it = orig_words.find(key); it != orig_words.end()) {
                lo_addend = sext16(it->second & 0xFFFFu);
              }
            }
          }
          break;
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
  if (!have(flag_table_size)) return;
  p += flag_table_size;

  if (!have(1)) return;
  const uint8_t* type_table = p;
  const uint8_t type_table_size = type_table[0];
  if (!have(type_table_size)) return;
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
      rel_base = static_cast<uint32_t>(static_cast<int32_t>(rel_base) + delta);
    } else if ((flag & 0x06u) == 0x02u) {
      if (!have(2)) return;
      const int32_t hi = static_cast<int16_t>(cmd) >> shift_total;
      const uint16_t lo = static_cast<uint16_t>(p[0] | (p[1] << 8));
      p += 2;
      const int32_t delta = (hi << 16) | lo;
      rel_base = static_cast<uint32_t>(static_cast<int32_t>(rel_base) + delta);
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
      const uint32_t relocate_to = segs[asi].mapped_vaddr - segs[asi].orig_vaddr;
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

  bool Init() override {
    if (GetFile() && GetFile()->IsBackedByDatabase()) {
      if (auto md = QueryMetadata("ps2psp.entry"); md && md->IsUnsignedInteger()) {
        m_entry = md->GetUnsignedInteger();
      }
      return true;
    }

    Ref<BinaryView> raw = GetParentView();
    Elf32Image elf;
    if (!parse_elf32(raw, elf, true)) return false;

    Ref<Architecture> arch = Architecture::GetByName("psp-allegrex");
    Ref<Platform> plat = Platform::GetByName("psp-allegrex");
    if (!arch || !plat) return false;

    SetDefaultArchitecture(arch);
    SetDefaultPlatform(plat);

    bool is_kernel = false;
    SceModuleInfoData mod = locate_modinfo(raw, elf, is_kernel);
    const bool is_prx = (elf.ehdr.e_type == kElfEtScePrx);

    // Choose base address for PRX (honoring phdr[0].p_align!)
    uint32_t prx_base = 0;
    if (is_prx) {
      const uint32_t align = (!elf.phdrs.empty() && elf.phdrs[0].p_align > 0x100u &&
                              (elf.phdrs[0].p_align & (elf.phdrs[0].p_align - 1u)) == 0)
                                 ? elf.phdrs[0].p_align
                                 : 0x100u;
      prx_base = align_up_u32(is_kernel ? kPspKernelDefaultBase : kPspUserDefaultBase, align);
    }

    // Load PT_LOAD segments into memory buffers so Type A / Type B PRX relocs patch cleanly without mutating Raw.
    std::vector<LoadedSeg> segs;
    uint32_t next_vaddr = prx_base;
    for (size_t pi = 0; pi < elf.phdrs.size(); ++pi) {
      const auto& ph = elf.phdrs[pi];
      if (ph.p_type != kPtLoad || ph.p_memsz == 0) continue;
      LoadedSeg ls;
      ls.phdr_index = pi;
      ls.orig_vaddr = ph.p_vaddr;
      if (is_prx) {
        const uint32_t align = (ph.p_align > 1 && (ph.p_align & (ph.p_align - 1u)) == 0) ? ph.p_align : 16u;
        ls.mapped_vaddr = (segs.empty() ? prx_base : align_up_u32(next_vaddr, align));
        // If multi-PT_LOAD PRX uses relative p_vaddr from 0, preserve exact delta when >= orig_vaddr.
        if (segs.empty()) {
          ls.mapped_vaddr = prx_base + ph.p_vaddr;
        }
        next_vaddr = ls.mapped_vaddr + ph.p_memsz;
      } else {
        ls.mapped_vaddr = ph.p_vaddr;
      }
      ls.filesz = ph.p_filesz;
      ls.memsz = ph.p_memsz;
      if (ph.p_filesz > 0) {
        DataBuffer fbuf = raw->ReadBuffer(ph.p_offset, ph.p_filesz);
        ls.data.assign(static_cast<const uint8_t*>(fbuf.GetData()),
                       static_cast<const uint8_t*>(fbuf.GetData()) + fbuf.GetLength());
        if (ls.data.size() < ph.p_filesz) ls.data.resize(ph.p_filesz, 0);
      }
      segs.push_back(std::move(ls));
    }
    if (segs.empty()) return false;

    const uint32_t primary_rebase = segs[0].mapped_vaddr - segs[0].orig_vaddr;

    // Apply PRX relocations (section Type A on SHF_ALLOC targets take precedence over PT_PSPREL1!).
    if (is_prx) {
      bool applied_sec_relA = false;
      for (const auto& sh : elf.shdrs) {
        if (sh.sh_type != kShtPspRel1 || sh.sh_size < 8) continue;
        if (sh.sh_info < elf.shdrs.size() && !(elf.shdrs[sh.sh_info].sh_flags & kShfAlloc)) continue;
        if (sh.sh_offset <= raw->GetLength() && sh.sh_size <= raw->GetLength() - sh.sh_offset) {
          DataBuffer rbuf = raw->ReadBuffer(sh.sh_offset, sh.sh_size);
          apply_psp_type_a(static_cast<const uint8_t*>(rbuf.GetData()), rbuf.GetLength(), segs);
          applied_sec_relA = true;
        }
      }
      const bool is_reboot_core = (mod.mod_name == "sceSystemMemoryManager" || mod.mod_name == "sceModuleManager" ||
                                   mod.mod_name == "sceLoaderCore");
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

    // Collect read-only data ranges (.rodata*, .lib.ent*, .lib.stub*, .xtab*) so jump tables resolve cleanly!
    std::vector<AddrRange> ro_ranges;
    for (const auto& sh : elf.shdrs) {
      if (sh.sh_size == 0 || !(sh.sh_flags & kShfAlloc)) continue;
      const bool is_ro = sh.name.rfind(".rodata", 0) == 0 || sh.name.rfind(".lib.ent", 0) == 0 ||
                         sh.name.rfind(".lib.stub", 0) == 0 || !(sh.sh_flags & (kShfWrite | kShfExecinstr));
      if (is_ro) {
        const uint64_t s = static_cast<uint64_t>(sh.sh_addr) + primary_rebase;
        ro_ranges.push_back({s, s + sh.sh_size});
      }
    }

    // Map all PT_LOAD segments (using MemoryMap::AddDataMemoryRegion when PRX relocated, else AddAutoSegment).
    for (size_t i = 0; i < segs.size(); ++i) {
      const auto& ph = elf.phdrs[segs[i].phdr_index];
      map_pt_load_splitting_ro(this, ph, segs[i].mapped_vaddr, ro_ranges, "psp_seg" + std::to_string(i),
                               is_prx ? &segs[i].data : nullptr);
    }

    // Add ELF sections (fixing the BSS trap: if .bss sh_size==0 while p_memsz > p_filesz, synthesize .bss!)
    bool has_nonzero_bss_sec = false;
    for (const auto& sh : elf.shdrs) {
      if (sh.name.empty() || sh.sh_size == 0 || !(sh.sh_flags & kShfAlloc)) continue;
      const uint64_t s = static_cast<uint64_t>(sh.sh_addr) + primary_rebase;
      BNSectionSemantics sem = ReadOnlyDataSectionSemantics;
      if (sh.sh_flags & kShfExecinstr) sem = ReadOnlyCodeSectionSemantics;
      else if ((sh.sh_flags & kShfWrite) || sh.sh_type == kShtNobits) sem = ReadWriteDataSectionSemantics;
      if (sh.name == ".bss" || sh.sh_type == kShtNobits) has_nonzero_bss_sec = true;
      AddAutoSection(sh.name, s, sh.sh_size, sem);
    }
    if (!has_nonzero_bss_sec) {
      for (const auto& ls : segs) {
        if (ls.memsz > ls.filesz) {
          AddAutoSection(".bss", static_cast<uint64_t>(ls.mapped_vaddr) + ls.filesz, ls.memsz - ls.filesz,
                         ReadWriteDataSectionSemantics);
        }
      }
    }

    // Map PSP Scratchpad, VRAM, and KSEG1 MMIO where non-overlapping
    add_unbacked_region_if_free(this, "PSP_SCRATCHPAD", 0x00010000, 0x4000,
                                SegmentReadable | SegmentWritable | SegmentContainsData,
                                ReadWriteDataSectionSemantics);
    add_unbacked_region_if_free(this, "PSP_VRAM", 0x04000000, 0x200000,
                                SegmentReadable | SegmentWritable | SegmentContainsData,
                                ReadWriteDataSectionSemantics);
    add_unbacked_region_if_free(this, "PSP_MMIO_SYS", 0xBC100000, 0x600000,
                                SegmentReadable | SegmentWritable | SegmentContainsData,
                                ReadWriteDataSectionSemantics);
    add_unbacked_region_if_free(this, "PSP_MMIO_GE", 0xBD400000, 0x1000,
                                SegmentReadable | SegmentWritable | SegmentContainsData,
                                ReadWriteDataSectionSemantics);
    add_unbacked_region_if_free(this, "PSP_MMIO_KIRK", 0xBDE00000, 0x1000,
                                SegmentReadable | SegmentWritable | SegmentContainsData,
                                ReadWriteDataSectionSemantics);
    add_unbacked_region_if_free(this, "PSP_MMIO_IO", 0xBE000000, 0x750000,
                                SegmentReadable | SegmentWritable | SegmentContainsData,
                                ReadWriteDataSectionSemantics);
    data::apply_mmio_table(this, data::psp_mmio_begin(), data::psp_mmio_end());

    // Locate SceModuleInfo vaddr in mapped view (so we read relocated gp/ent/stub pointers!).
    uint64_t modinfo_vaddr = 0;
    if (mod.valid) {
      if (const auto* msh = elf.find_section(".rodata.sceModuleInfo"); msh && msh->sh_addr != 0) {
        modinfo_vaddr = static_cast<uint64_t>(msh->sh_addr) + primary_rebase;
      } else {
        uint64_t orig_v = 0;
        if (elf.file_off_to_vaddr(mod.file_offset, orig_v)) {
          modinfo_vaddr = orig_v + primary_rebase;
        }
      }
    }

    // Seed metadata (gp_value, module name, modinfo vaddr)
    if (modinfo_vaddr != 0 && IsValidOffset(modinfo_vaddr)) {
      StoreMetadata("ps2psp.modinfo_addr", new Metadata(modinfo_vaddr));
      uint8_t mb[52];
      if (Read(mb, modinfo_vaddr, 52) == 52) {
        uint32_t gp = rd_u32_le(mb + 0x20);
        if (gp != 0) {
          if (is_prx && gp < prx_base && IsValidOffset(static_cast<uint64_t>(gp) + primary_rebase)) {
            gp += primary_rebase;
          }
          StoreMetadata("ps2psp.gp", new Metadata(static_cast<uint64_t>(gp)));
        }
      }
      if (!mod.mod_name.empty()) {
        StoreMetadata("ps2psp.psp_module_name", new Metadata(mod.mod_name));
      }
      resolve_psp_module_tables(this, plat, modinfo_vaddr);
    }

    // Import ELF symbols if unstripped
    import_elf_symbols(this, plat, elf, primary_rebase);

    // Entry point: ELF e_entry (rebased if PRX), or module_start resolved from .lib.ent
    if (elf.ehdr.e_entry != 0) {
      const uint64_t ep = static_cast<uint64_t>(elf.ehdr.e_entry) + primary_rebase;
      if (IsValidOffset(ep) && IsOffsetExecutable(ep)) {
        m_entry = ep;
        if (!GetSymbolByAddress(m_entry)) {
          DefineAutoSymbol(new Symbol(FunctionSymbol, "_start", m_entry));
        }
        AddEntryPointForAnalysis(plat, m_entry);
      }
    }
    if (m_entry == 0) {
      if (auto sym = GetSymbolByRawName("module_start")) {
        m_entry = sym->GetAddress();
      }
    }
    if (m_entry != 0) StoreMetadata("ps2psp.entry", new Metadata(m_entry));

    return true;
  }

  bool PerformIsExecutable() const override { return true; }
  uint64_t PerformGetEntryPoint() const override { return m_entry; }
  BNEndianness PerformGetDefaultEndianness() const override { return LittleEndian; }
  size_t PerformGetAddressSize() const override { return 4; }
};

class PspBinaryViewType final : public BinaryViewType {
 public:
  PspBinaryViewType() : BinaryViewType("PSP", "PSP") {}

  Ref<BinaryView> Create(BinaryView* data) override { return new PspBinaryView(data); }
  Ref<BinaryView> Parse(BinaryView* data) override { return new PspBinaryView(data); }

  bool IsTypeValidForData(BinaryView* data) override { return is_psp_elf(data); }
};

}  // namespace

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
      view->DefineDataVariable(modinfo_addr, Confidence<Ref<Type>>(mi_ty, BN_DEFAULT_CONFIDENCE));
    }
  }

  // Derive rebase offset in case a PRX had unrelocated relative pointers in SceModuleInfo
  uint64_t seg0_base = 0;
  if (auto segs = view->GetSegments(); !segs.empty()) {
    seg0_base = segs[0]->GetStart();
  }
  auto fix_ptr = [&](uint32_t raw_ptr) -> uint64_t {
    if (raw_ptr == 0) return 0;
    if (view->IsValidOffset(raw_ptr)) return raw_ptr;
    if (seg0_base != 0 && view->IsValidOffset(seg0_base + raw_ptr)) return seg0_base + raw_ptr;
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
              char buf[64];
              std::snprintf(buf, sizeof(buf), "%s_%08X", lib_name.empty() ? "export" : lib_name.c_str(), nid);
              sym_name = buf;
            }

            if (i < fcount && view->IsOffsetExecutable(target)) {
              view->DefineAutoSymbol(new Symbol(FunctionSymbol, sym_name, target));
              Ref<Type> fty = sdk_tl ? sdk_tl->GetNamedObject(QualifiedName(sym_name)) : nullptr;
              Ref<Function> fn = view->AddFunctionForAnalysis(plat, target, true, fty);
              if (!fn) fn = view->GetAnalysisFunction(plat, target);
              if (fn && fty) fn->SetAutoType(fty);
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
              char buf[80];
              std::snprintf(buf, sizeof(buf), "%s_%08X", lib_name.empty() ? "unk" : lib_name.c_str(), nid);
              sym_name = buf;
            }

            Ref<Symbol> sym = new Symbol(ImportedFunctionSymbol, sym_name, stub_addr);
            view->DefineAutoSymbol(sym);
            Ref<Type> fty = sdk_tl ? sdk_tl->GetNamedObject(QualifiedName(sym_name)) : nullptr;
            const auto* pe = data::lookup_psp_proto(sym_name);
            const bool is_noreturn = (pe && pe->noreturn) || (fty && !fty->CanReturn().GetValue());

            Ref<Function> fn = view->AddFunctionForAnalysis(plat, stub_addr, true, fty);
            if (!fn) fn = view->GetAnalysisFunction(plat, stub_addr);
            if (fn) {
              if (fty) {
                fn->ApplyImportedTypes(sym, fty);
              }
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
