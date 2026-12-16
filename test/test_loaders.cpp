#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "binaryninjaapi.h"
#include "loader/elf_common.hpp"
#include "mips/mips_types.hpp"
#include "test_harness.hpp"
#include "test_helpers.hpp"

using namespace BinaryNinja;
using namespace ps2psp::loader;
using namespace ps2psp::mips;
using ps2psp::rd_u32_le;

namespace {

void push_u16(std::vector<uint8_t>& b, uint16_t v) {
  b.push_back(static_cast<uint8_t>(v & 0xFFu));
  b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}
void push_u32(std::vector<uint8_t>& b, uint32_t v) {
  for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}
void write_u32_at(std::vector<uint8_t>& b, size_t off, uint32_t v) {
  for (int i = 0; i < 4; ++i) b[off + i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
}

struct SynthElf {
  std::vector<uint8_t> bytes;
  std::vector<Elf32Phdr> phdrs;
  std::vector<Elf32Shdr> shdrs;
  std::vector<uint8_t> shstrtab = {0};

  uint32_t add_shstr(const std::string& s) {
    const uint32_t off = static_cast<uint32_t>(shstrtab.size());
    shstrtab.insert(shstrtab.end(), s.begin(), s.end());
    shstrtab.push_back(0);
    return off;
  }

  std::vector<uint8_t> finalize(uint16_t e_type, uint32_t e_entry, uint32_t e_flags) {
    // Layout: [0..51] ehdr, [52..] phdrs, then payload `bytes`, then shstrtab, then shdrs
    const uint32_t phoff = phdrs.empty() ? 0u : 52u;
    const uint32_t payload_base = 52u + static_cast<uint32_t>(phdrs.size()) * 32u;

    std::vector<uint8_t> out(payload_base, 0);
    out.insert(out.end(), bytes.begin(), bytes.end());

    // Add .shstrtab section if we have sections
    uint16_t shstr_idx = 0;
    uint32_t shoff = 0;
    std::vector<Elf32Shdr> all_shdrs = shdrs;
    if (!all_shdrs.empty()) {
      shstr_idx = static_cast<uint16_t>(all_shdrs.size());
      Elf32Shdr sstr;
      sstr.sh_name = add_shstr(".shstrtab");
      sstr.sh_type = kShtStrtab;
      sstr.sh_offset = static_cast<uint32_t>(out.size());
      sstr.sh_size = static_cast<uint32_t>(shstrtab.size());
      out.insert(out.end(), shstrtab.begin(), shstrtab.end());
      all_shdrs.push_back(sstr);
      while (out.size() & 3u) out.push_back(0);
      shoff = static_cast<uint32_t>(out.size());
      for (const auto& s : all_shdrs) {
        push_u32(out, s.sh_name);
        push_u32(out, s.sh_type);
        push_u32(out, s.sh_flags);
        push_u32(out, s.sh_addr);
        push_u32(out, s.sh_offset);
        push_u32(out, s.sh_size);
        push_u32(out, s.sh_link);
        push_u32(out, s.sh_info);
        push_u32(out, s.sh_addralign);
        push_u32(out, s.sh_entsize);
      }
    }

    // Write ELF32 LE header
    out[0] = 0x7F;
    out[1] = 'E';
    out[2] = 'L';
    out[3] = 'F';
    out[4] = 1;
    out[5] = 1;
    out[6] = 1;
    out[16] = static_cast<uint8_t>(e_type & 0xFFu);
    out[17] = static_cast<uint8_t>(e_type >> 8);
    out[18] = kElfEmMips;
    out[19] = 0;
    write_u32_at(out, 20, 1);
    write_u32_at(out, 24, e_entry);
    write_u32_at(out, 28, phoff);
    write_u32_at(out, 32, shoff);
    write_u32_at(out, 36, e_flags);
    out[40] = 52;
    out[42] = 32;
    out[44] = static_cast<uint8_t>(phdrs.size());
    out[46] = 40;
    out[48] = static_cast<uint8_t>(all_shdrs.size());
    out[50] = static_cast<uint8_t>(shstr_idx & 0xFFu);
    out[51] = static_cast<uint8_t>(shstr_idx >> 8);

    // Write phdrs (shifting p_offset by payload_base where caller stored relative offset!)
    for (size_t i = 0; i < phdrs.size(); ++i) {
      const auto& p = phdrs[i];
      const size_t o = 52 + i * 32;
      write_u32_at(out, o + 0, p.p_type);
      write_u32_at(out, o + 4, p.p_offset);
      write_u32_at(out, o + 8, p.p_vaddr);
      write_u32_at(out, o + 12, p.p_paddr);
      write_u32_at(out, o + 16, p.p_filesz);
      write_u32_at(out, o + 20, p.p_memsz);
      write_u32_at(out, o + 24, p.p_flags);
      write_u32_at(out, o + 28, p.p_align);
    }
    return out;
  }
};

Ref<BinaryView> open_bytes_auto(const std::vector<uint8_t>& blob, const std::string& expected_type) {
  Ref<BinaryView> raw = new BinaryData(new FileMetadata(), blob.data(), blob.size());
  auto types = BinaryViewType::GetViewTypesForData(raw);
  Ref<BinaryViewType> chosen;
  for (auto& vt : types) {
    if (vt->GetName() == expected_type) {
      chosen = vt;
      break;
    }
  }
  if (!chosen) return nullptr;
  Ref<BinaryView> bv = chosen->Create(raw);
  if (!bv || !bv->Init()) return nullptr;
  bv->UpdateAnalysisAndWait();
  return bv;
}

}  // namespace

TEST_CASE("PS2 EE loader: splits .rodata RO under RW PHDR, seeds _gp, marks .vutext non-code, inventories DVP") {
  // Layout inside payload (after 52 + 2*32 = 116 bytes = 0x74; align to 0x80):
  //   0x0080 (vaddr 0x00100000): .text   (0x20 bytes: jr $ra; nop)
  //   0x00A0 (vaddr 0x00100020): .rodata (0x10 bytes: constant jump table inside SAME RWX PT_LOAD!)
  //   0x00B0 (vaddr 0x00100030): .vutext (0x10 bytes: VU1 microcode — MUST stay non-code!)
  //   0x00C0 (vaddr 0x00100040): .data   (0x10 bytes)
  //   0x00D0: .reginfo (24 bytes, gp = 0x00108000)
  //   0x00E8: .DVP.ovlystrtab ("\0vu1_skin\0")
  //   0x00F4: .DVP.ovlytab (12 bytes: name_off=1, lma=0x00100030, vma=0x0)
  SynthElf se;
  se.bytes.resize(0x0C, 0);  // pad 0x74 -> 0x80
  // .text @ 0x80 (vaddr 0x00100000)
  push_u32(se.bytes, (REG_RA << 21) | 0x08u);  // jr $ra
  push_u32(se.bytes, 0u);
  se.bytes.resize(0x0C + 0x20, 0);
  // .rodata @ 0xA0 (vaddr 0x00100020)
  push_u32(se.bytes, 0x00100000u);
  se.bytes.resize(0x0C + 0x30, 0);
  // .vutext @ 0xB0 (vaddr 0x00100030): 2 VU packets (16 bytes)
  push_u32(se.bytes, 0x8000033Cu);
  push_u32(se.bytes, 0x400002FFu);  // [E] nop | nop
  push_u32(se.bytes, 0x8000033Cu);
  push_u32(se.bytes, 0x000002FFu);
  // .data @ 0xC0 (vaddr 0x00100040)
  se.bytes.resize(0x0C + 0x50, 0);
  // .reginfo @ 0xD0 (24 bytes)
  const uint32_t ri_off = 0x74 + static_cast<uint32_t>(se.bytes.size());
  for (int i = 0; i < 5; ++i) push_u32(se.bytes, 0);
  push_u32(se.bytes, 0x00108000u);  // ri_gp_value
  // .DVP.ovlystrtab
  const uint32_t ostr_off = 0x74 + static_cast<uint32_t>(se.bytes.size());
  const char ostr[] = "\0vu1_skin";
  se.bytes.insert(se.bytes.end(), ostr, ostr + sizeof(ostr));
  while ((0x74 + se.bytes.size()) & 3u) se.bytes.push_back(0);
  // .DVP.ovlytab
  const uint32_t otab_off = 0x74 + static_cast<uint32_t>(se.bytes.size());
  push_u32(se.bytes, 1u);           // name_off -> "vu1_skin"
  push_u32(se.bytes, 0x00100030u);  // lma (.vutext)
  push_u32(se.bytes, 0x00000000u);  // vma

  // Single RWX PT_LOAD covering .text + .rodata + .vutext + .data (intentionally RWX to test RO splitting!)
  se.phdrs.push_back({kPtLoad, 0x80, 0x00100000, 0x00100000, 0x50, 0x60, kPfR | kPfW | kPfX, 0x10});
  se.phdrs.push_back({kPtMipsReginfo, ri_off, 0, 0, 24, 24, kPfR, 4});

  se.shdrs.push_back({});  // null shdr
  auto add_sh = [&](const char* name, uint32_t type, uint32_t flags, uint32_t addr, uint32_t off, uint32_t sz) {
    Elf32Shdr s;
    s.sh_name = se.add_shstr(name);
    s.sh_type = type;
    s.sh_flags = flags;
    s.sh_addr = addr;
    s.sh_offset = off;
    s.sh_size = sz;
    se.shdrs.push_back(s);
  };
  add_sh(".text", 1, kShfAlloc | kShfExecinstr, 0x00100000, 0x80, 0x20);
  add_sh(".rodata", 1, kShfAlloc, 0x00100020, 0xA0, 0x10);
  add_sh(".vutext", 1, kShfAlloc | kShfExecinstr, 0x00100030, 0xB0, 0x10);
  add_sh(".data", 1, kShfAlloc | kShfWrite, 0x00100040, 0xC0, 0x10);
  add_sh(".DVP.ovlystrtab", kShtStrtab, 0, 0, ostr_off, sizeof(ostr));
  add_sh(".DVP.ovlytab", kShtDvpOvlytab, 0, 0, otab_off, 12);

  auto blob = se.finalize(kElfEtExec, 0x00100000, 0x20924001u);
  auto bv = open_bytes_auto(blob, "ELF");
  REQUIRE(bv != nullptr);
  CHECK(bv->GetDefaultPlatform()->GetName() == "ps2-ee");

  // _gp metadata seeded from PT_MIPS_REGINFO
  auto gp = bv->QueryMetadata("ps2psp.gp");
  REQUIRE(gp && gp->IsUnsignedInteger());
  CHECK(gp->GetUnsignedInteger() == 0x00108000u);

  // .rodata MUST be non-writable despite living inside an RWX PT_LOAD!
  CHECK(!bv->IsOffsetWritable(0x00100020));
  CHECK(bv->IsOffsetReadable(0x00100020));

  // .vutext MUST NOT be marked code semantics or executable!
  CHECK(!bv->IsOffsetCodeSemantics(0x00100030));
  CHECK(!bv->IsOffsetExecutable(0x00100030));

  // DVP overlay inventory stored in ps2psp.vu_overlays
  auto ov = bv->QueryMetadata("ps2psp.vu_overlays");
  REQUIRE(ov && ov->IsArray() && ov->GetArray().size() == 1);
  auto kv = ov->GetArray()[0]->GetKeyValueStore();
  CHECK(kv["name"]->GetString() == "vu1_skin");
  CHECK(kv["lma"]->GetUnsignedInteger() == 0x00100030u);
  CHECK(kv["size"]->GetUnsignedInteger() == 0x10u);

  // EE MMIO symbol defined
  auto gif = bv->GetSymbolByRawName("GIF_CTRL");
  REQUIRE(gif != nullptr);
  CHECK(gif->GetAddress() == 0x10003000u);
}

TEST_CASE("PS2 IOP IRX loader: applies R_MIPS_32/26/HI16/LO16 + chained R_MIPSSCE_MHI16 and resolves thbase imports") {
  // 2 PHDRs (PT_SCE_IOPMOD + PT_LOAD): header = 52 + 64 = 116 (0x74), pad to 0x80.
  // PT_LOAD payload @ 0x80 (orig vaddr 0x0 -> rebased to 0x00010000!):
  //   +0x00: lui  $a0, +2        (MHI16 chain link #1: +2 insns -> +0x08! addend = 0x00008100 -> base+addend =
  //   0x00018100 -> hi=0x0002!) +0x04: addiu $a0, $a0, -0x7F00  (LO16 -> 0x8100) +0x08: lui  $a1, 0         (MHI16
  //   chain link #2, terminator 0 -> ALSO gets hi=0x0002!) +0x0C: jal  0x00000018     (R_MIPS_26 -> relocated to
  //   0x00010018) +0x10: nop +0x14: jr $ra +0x18: nop +0x1C: u32 ptr = 0x00000040 (R_MIPS_32 -> 0x00010040)
  //   +0x20..+0x33: 0x41E00000 import table for "thbase\0\0"
  //   +0x34..+0x3B: SleepThread stub (`jr $ra; addiu $zero, $zero, 24`)
  //   +0x3C..+0x43: 0, 0 terminator
  SynthElf se;
  se.bytes.resize(0x0C, 0);  // pad 0x74 -> 0x80
  const uint32_t load_off = 0x80;

  push_u32(se.bytes, (0x0Fu << 26) | (REG_A0 << 16) | 2u);  // +0x00: lui $a0, 2 (chain +2 insns -> +0x08)
  push_u32(se.bytes, (0x09u << 26) | (REG_A0 << 21) | (REG_A0 << 16) | 0x8100u);  // +0x04: addiu $a0, $a0, -0x7F00
  push_u32(se.bytes, (0x0Fu << 26) | (REG_A1 << 16) | 0u);                        // +0x08: lui $a1, 0 (chain end)
  push_u32(se.bytes, (0x03u << 26) | (0x18u >> 2));                               // +0x0C: jal 0x18
  push_u32(se.bytes, 0u);                                                         // +0x10: nop
  push_u32(se.bytes, (REG_RA << 21) | 0x08u);                                     // +0x14: jr $ra
  push_u32(se.bytes, 0u);                                                         // +0x18: nop
  push_u32(se.bytes, 0x00000040u);                                                // +0x1C: R_MIPS_32 -> 0x00010040
  // +0x20: 0x41E00000 import header for "thbase"
  push_u32(se.bytes, 0x41E00000u);
  push_u32(se.bytes, 0u);
  push_u32(se.bytes, 0x00000101u);
  const char thb[8] = {'t', 'h', 'b', 'a', 's', 'e', 0, 0};
  se.bytes.insert(se.bytes.end(), thb, thb + 8);
  // +0x34: SleepThread stub (ord 24)
  push_u32(se.bytes, 0x03E00008u);
  push_u32(se.bytes, 0x24000018u);
  push_u32(se.bytes, 0u);
  push_u32(se.bytes, 0u);
  const uint32_t load_sz = static_cast<uint32_t>(se.bytes.size() - 0x0C);

  // .iopmod (26 + 8 bytes)
  const uint32_t iopmod_off = 0x74 + static_cast<uint32_t>(se.bytes.size());
  push_u32(se.bytes, 0xFFFFFFFFu);  // mod_id
  push_u32(se.bytes, 0x00000000u);  // entry
  push_u32(se.bytes, 0x00008000u);  // gp
  push_u32(se.bytes, load_sz);      // text_size
  push_u32(se.bytes, 0u);           // data_size
  push_u32(se.bytes, 0x100u);       // bss_size
  push_u16(se.bytes, 0x0102u);      // version 1.2
  const char mname[] = "test_drv";
  se.bytes.insert(se.bytes.end(), mname, mname + sizeof(mname));
  while ((0x74 + se.bytes.size()) & 3u) se.bytes.push_back(0);

  // .rel.text: MHI16(0x00) + ADDEND(0x8100), LO16(0x04), MIPS_26(0x0C), MIPS_32(0x1C)
  const uint32_t rel_off = 0x74 + static_cast<uint32_t>(se.bytes.size());
  push_u32(se.bytes, 0x00u);
  push_u32(se.bytes, 250u);  // R_MIPSSCE_MHI16
  push_u32(se.bytes, 0x8100u);
  push_u32(se.bytes, 251u);  // R_MIPSSCE_ADDEND (0x00010000 + 0x8100 = 0x00018100 -> hi = 0x0002!)
  push_u32(se.bytes, 0x04u);
  push_u32(se.bytes, 6u);  // R_MIPS_LO16
  push_u32(se.bytes, 0x0Cu);
  push_u32(se.bytes, 4u);  // R_MIPS_26
  push_u32(se.bytes, 0x1Cu);
  push_u32(se.bytes, 2u);  // R_MIPS_32
  const uint32_t rel_sz = 5u * 8u;

  se.phdrs.push_back({kPtSceIopMod, iopmod_off, 0, 0, 26 + sizeof(mname), 0, kPfR, 4});
  se.phdrs.push_back({kPtLoad, load_off, 0, 0, load_sz, load_sz + 0x100, kPfR | kPfW | kPfX, 4});

  se.shdrs.push_back({});  // null
  Elf32Shdr stext;
  stext.sh_name = se.add_shstr(".text");
  stext.sh_type = 1;
  stext.sh_flags = kShfAlloc | kShfExecinstr;
  stext.sh_addr = 0;
  stext.sh_offset = load_off;
  stext.sh_size = load_sz;
  se.shdrs.push_back(stext);

  Elf32Shdr srel;
  srel.sh_name = se.add_shstr(".rel.text");
  srel.sh_type = kShtRel;
  srel.sh_info = 1;
  srel.sh_offset = rel_off;
  srel.sh_size = rel_sz;
  srel.sh_entsize = 8;
  se.shdrs.push_back(srel);

  auto blob = se.finalize(kElfEtSceIopRelExec, 0, 0);
  auto bv = open_bytes_auto(blob, "ELF");
  REQUIRE(bv != nullptr);
  CHECK(bv->GetDefaultPlatform()->GetName() == "ps2-iop");

  // Verify ALL relocations applied in the rebased (0x00010000) view!
  uint8_t wbuf[4];
  REQUIRE(bv->Read(wbuf, 0x00010000, 4) == 4);
  CHECK_MSG((rd_u32_le(wbuf) & 0xFFFFu) == 0x0002u,
            "MHI16 link #1 expected 0x0002, got 0x" << std::hex << (rd_u32_le(wbuf) & 0xFFFFu));
  REQUIRE(bv->Read(wbuf, 0x00010008, 4) == 4);
  CHECK_MSG((rd_u32_le(wbuf) & 0xFFFFu) == 0x0002u,
            "MHI16 link #2 expected 0x0002, got 0x" << std::hex << (rd_u32_le(wbuf) & 0xFFFFu));
  REQUIRE(bv->Read(wbuf, 0x0001000C, 4) == 4);
  CHECK(((rd_u32_le(wbuf) & 0x03FFFFFFu) << 2) == 0x00010018u);
  REQUIRE(bv->Read(wbuf, 0x0001001C, 4) == 4);
  CHECK(rd_u32_le(wbuf) == 0x00010040u);

  // Verify SleepThread import stub resolved & typed, and SDK types imported into the view.
  auto slp = bv->GetSymbolByRawName("SleepThread");
  REQUIRE(slp != nullptr);
  CHECK(slp->GetAddress() == 0x00010034u);
  CHECK_MSG(bv->GetTypeByName(QualifiedName("SifCmdHeader_t")) != nullptr,
            "IOP SDK type SifCmdHeader_t must be imported into view");
}

TEST_CASE("PSP PRX loader: Type A + Type B relocs, stripped p_paddr SceModuleInfo, BSS synthesis, NIDs & noreturn") {
  // Build a stripped relocatable ET_SCE_PRX (0xFFA0) with p_vaddr=0 -> rebased to 0x08804000!
  // 2 PHDRs: PT_LOAD + PT_PSPREL1 (header = 52 + 64 = 116 = 0x74, pad to 0x80)
  // Payload @ 0x80 (rel vaddr 0x00):
  //   +0x00: module_start: lui $a0, 0x0000; addiu $a0, $a0, 0x0040; jal 0x18; nop; jr $ra; nop
  //   +0x18: stub 0 (sceKernelCreateThread): jr $ra; syscall 0x2001
  //   +0x20: stub 1 (sceKernelExitThread):   jr $ra; syscall 0x2002
  //   +0x28: "ThreadManForUser\0" (20 bytes padded)
  //   +0x3C: nidTable [0x446D8DE6, 0xAA73C935] (8 bytes)
  //   +0x44: entTable [0xD632ACDB, 0x00000000] (8 bytes -> module_start @ +0x00)
  //   +0x4C: .lib.ent entry (16 bytes: name=0(syslib), ver=0, attr=0x8000, len=4, vcnt=0, fcnt=1, entryTbl=+0x44)
  //   +0x5C: .lib.stub entry (20 bytes: name=+0x28, ver=0, attr=0, len=5, vcnt=0, fcnt=2, nidTbl=+0x3C, stubTbl=+0x18)
  //   +0x70: SceModuleInfo (52 bytes: attr=0, ver=1.0, name="testmod", gp=+0x8000, ent=+0x4C..0x5C, stub=+0x5C..0x70)
  SynthElf se;
  se.bytes.resize(0x0C, 0);
  const uint32_t load_off = 0x80;

  // +0x00: module_start
  push_u32(se.bytes, (0x0Fu << 26) | (REG_A0 << 16) | 0u);                        // +0x00: lui $a0, 0 (HI16)
  push_u32(se.bytes, (0x09u << 26) | (REG_A0 << 21) | (REG_A0 << 16) | 0x0028u);  // +0x04: addiu $a0, $a0, 0x28 (LO16)
  push_u32(se.bytes, (0x03u << 26) | (0x18u >> 2));                               // +0x08: jal +0x18 (R_MIPS_26)
  push_u32(se.bytes, 0u);                                                         // +0x0C: nop
  push_u32(se.bytes, (REG_RA << 21) | 0x08u);                                     // +0x10: jr $ra
  push_u32(se.bytes, 0u);                                                         // +0x14: nop
  // +0x18: stub 0 (sceKernelCreateThread)
  push_u32(se.bytes, (REG_RA << 21) | 0x08u);
  push_u32(se.bytes, (0x2001u << 6) | 0x0Cu);
  // +0x20: stub 1 (sceKernelExitThread)
  push_u32(se.bytes, (REG_RA << 21) | 0x08u);
  push_u32(se.bytes, (0x2002u << 6) | 0x0Cu);
  // +0x28: "ThreadManForUser\0" (20 bytes)
  const char libname[20] = "ThreadManForUser";
  se.bytes.insert(se.bytes.end(), libname, libname + 20);
  // +0x3C: nidTable (sceKernelCreateThread = 0x446D8DE6, sceKernelExitThread = 0xAA73C935)
  push_u32(se.bytes, 0x446D8DE6u);
  push_u32(se.bytes, 0xAA73C935u);
  // +0x44: entTable (module_start = 0xD632ACDB -> +0x00)
  push_u32(se.bytes, 0xD632ACDBu);
  push_u32(se.bytes, 0x00000000u);
  // +0x4C: .lib.ent (16 bytes)
  push_u32(se.bytes, 0u);  // syslib
  push_u16(se.bytes, 0u);
  push_u16(se.bytes, 0x8000u);
  se.bytes.push_back(4);
  se.bytes.push_back(0);
  push_u16(se.bytes, 1);
  push_u32(se.bytes, 0x44u);  // entryTable
  // +0x5C: .lib.stub (20 bytes)
  push_u32(se.bytes, 0x28u);  // libName -> "ThreadManForUser"
  push_u16(se.bytes, 0u);
  push_u16(se.bytes, 0x4001u);
  se.bytes.push_back(5);
  se.bytes.push_back(0);
  push_u16(se.bytes, 2);
  push_u32(se.bytes, 0x3Cu);  // nidTable
  push_u32(se.bytes, 0x18u);  // stubTable
  // +0x70: SceModuleInfo (52 bytes)
  const uint32_t modinfo_file_off = load_off + 0x70u;
  push_u16(se.bytes, 0u);  // user module
  se.bytes.push_back(1);
  se.bytes.push_back(0);
  const char modn[28] = "testmod";
  se.bytes.insert(se.bytes.end(), modn, modn + 28);
  push_u32(se.bytes, 0x00008000u);  // gp_value
  push_u32(se.bytes, 0x4Cu);        // ent_top
  push_u32(se.bytes, 0x5Cu);        // ent_end
  push_u32(se.bytes, 0x5Cu);        // stub_top
  push_u32(se.bytes, 0x70u);        // stub_end
  const uint32_t load_sz = static_cast<uint32_t>(se.bytes.size() - 0x0C);

  // PT_PSPREL1 Type A relocations: HI16(+0x00), LO16(+0x04), MIPS26(+0x08), MIPS32 on entry/stub ptrs
  const uint32_t rel_off = 0x74 + static_cast<uint32_t>(se.bytes.size());
  auto add_relA = [&](uint32_t off, uint8_t type) {
    push_u32(se.bytes, off);
    push_u32(se.bytes, type);  // ofs_seg=0, addr_seg=0
  };
  add_relA(0x00, 5);  // HI16
  add_relA(0x04, 6);  // LO16
  add_relA(0x08, 4);  // R_MIPS_26
  add_relA(0x48, 2);  // entTable[1] -> module_start
  add_relA(0x58, 2);  // lib.ent.entryTable
  add_relA(0x5C, 2);  // lib.stub.libName
  add_relA(0x68, 2);  // lib.stub.nidTable
  add_relA(0x6C, 2);  // lib.stub.stubTable
  add_relA(0x94, 2);  // modinfo.ent_top
  add_relA(0x98, 2);  // modinfo.ent_end
  add_relA(0x9C, 2);  // modinfo.stub_top
  add_relA(0xA0, 2);  // modinfo.stub_end
  const uint32_t rel_sz = 12u * 8u;

  // Stripped PRX: NO section headers, SceModuleInfo located purely via phdr[0].p_paddr!
  // Also p_memsz = load_sz + 0x200 to test BSS synthesis without .bss shdr!
  se.phdrs.push_back({kPtLoad, load_off, 0, modinfo_file_off, load_sz, load_sz + 0x200, kPfR | kPfW | kPfX, 0x100});
  se.phdrs.push_back({kPtPspRel1, rel_off, 0, 0, rel_sz, 0, kPfR, 4});

  auto blob = se.finalize(kElfEtScePrx, 0, 0x10A23001u);
  auto bv = open_bytes_auto(blob, "ELF");
  REQUIRE(bv != nullptr);
  CHECK(bv->GetDefaultPlatform()->GetName() == "psp-allegrex");

  // Verify Type A relocations on rebased 0x08804000
  uint8_t wb[4];
  REQUIRE(bv->Read(wb, 0x08804000, 4) == 4);
  CHECK((rd_u32_le(wb) & 0xFFFFu) == 0x0880u);
  REQUIRE(bv->Read(wb, 0x08804004, 4) == 4);
  CHECK((rd_u32_le(wb) & 0xFFFFu) == 0x4028u);
  REQUIRE(bv->Read(wb, 0x08804008, 4) == 4);
  CHECK(((rd_u32_le(wb) & 0x03FFFFFFu) << 2) == 0x08804018u);

  // Verify synthesized .bss from p_memsz - p_filesz
  CHECK(bv->GetSectionByName(".bss") != nullptr);
  CHECK(bv->GetSectionByName(".bss")->GetLength() == 0x200u);

  // Verify syslib export & NID imports + noreturn!
  auto ms = bv->GetSymbolByRawName("module_start");
  REQUIRE(ms != nullptr);
  CHECK(ms->GetAddress() == 0x08804000u);

  auto ct = bv->GetSymbolByRawName("sceKernelCreateThread");
  REQUIRE(ct != nullptr);
  CHECK(ct->GetAddress() == 0x08804018u);

  auto et = bv->GetSymbolByRawName("sceKernelExitThread");
  REQUIRE(et != nullptr);
  CHECK(et->GetAddress() == 0x08804020u);
  auto et_fn = bv->GetAnalysisFunction(bv->GetDefaultPlatform(), 0x08804020u);
  REQUIRE(et_fn != nullptr);
  CHECK_MSG(!et_fn->CanReturn().GetValue(), "sceKernelExitThread must be marked noreturn");
  CHECK_MSG(bv->GetTypeByName(QualifiedName("SceInt64")) != nullptr,
            "PSP SDK typedef SceInt64 must be imported into view");
}

TEST_CASE("PSP PRX loader: Type B (0x700000A1) compressed relocation stream (odd-aligned tables + HI16 lo16 reuse)") {
  // 2 PHDRs: PT_LOAD + PT_PSPREL2 (header = 52 + 64 = 116 = 0x74, pad to 0x80)
  // Code @ +0x00 (rebased to 0x08804000):
  //   +0x00: lui  $a0, 0x0000  (Type B R_MIPS_HI16 w/ explicit lo16 = -0x7000 (0x9000) -> 0x08804000 - 0x7000 =
  //   0x087FD000 -> hi = 0x0880!) +0x04: lui  $a1, 0x0000  (Type B R_MIPS_HI16 reusing previous lo16 -> ALSO hi =
  //   0x0880!) +0x08: addiu $a0, $a0, -0x7000 (Type B R_MIPS_LO16 -> 0x4000 + (-0x7000) = 0xD000!) +0x0C: j 0x00000018
  //   (Type B R_MIPS_JAL26 (7) -> converts to jal 0x08804018!) +0x10: nop +0x14: jr $ra +0x18: nop +0x1C: u32 ptr =
  //   0x00000020 (Type B R_MIPS_32 -> 0x08804020!)
  SynthElf se;
  se.bytes.resize(0x0C, 0);
  const uint32_t load_off = 0x80;

  push_u32(se.bytes, (0x0Fu << 26) | (REG_A0 << 16) | 0u);                        // +0x00: lui $a0, 0
  push_u32(se.bytes, (0x0Fu << 26) | (REG_A1 << 16) | 0u);                        // +0x04: lui $a1, 0
  push_u32(se.bytes, (0x09u << 26) | (REG_A0 << 21) | (REG_A0 << 16) | 0x9000u);  // +0x08: addiu $a0, $a0, -0x7000
  push_u32(se.bytes, (0x02u << 26) | (0x18u >> 2));                               // +0x0C: j 0x18 (patched to jal!)
  push_u32(se.bytes, 0u);                                                         // +0x10: nop
  push_u32(se.bytes, (REG_RA << 21) | 0x08u);                                     // +0x14: jr $ra
  push_u32(se.bytes, 0u);                                                         // +0x18: nop
  push_u32(se.bytes, 0x00000020u);                                                // +0x1C: u32 ptr
  const uint32_t load_sz = static_cast<uint32_t>(se.bytes.size() - 0x0C);

  // Build odd-length Type B bytecode stream:
  // Header: [0, 0, flag_bits=3, type_bits=3], seg_bits=1 (rel_seg_idx=1 -> 1 bit; shift_total = 7)
  // flag_table (size=5, ODD -> tests odd-aligned u16 reads!):
  //   [0] = 5 (size)
  //   [1] = 0x00 (base-set inline offset)
  //   [2] = 0x11 (reloc, small delta, explicit lo16: 0x01 | 0x00 | 0x10)
  //   [3] = 0x09 (reloc, small delta, reuse lo16:    0x01 | 0x00 | 0x08)
  //   [4] = 0x01 (reloc, small delta, lo16=0:        0x01 | 0x00 | 0x00)
  // type_table (size=5, ODD -> total header+tables = 4+5+5 = 14, make type_table=6 -> 15 ODD!):
  //   [0] = 6 (size), [1] = 4 (HI16), [2] = 5 (LO16), [3] = 7 (JAL26), [4] = 2 (MIPS32), [5] = 0 (NONE)
  const uint32_t rel2_off = 0x74 + static_cast<uint32_t>(se.bytes.size());
  const size_t rel2_start = se.bytes.size();
  se.bytes.push_back(0);
  se.bytes.push_back(0);
  se.bytes.push_back(3);  // flag_bits
  se.bytes.push_back(3);  // type_bits
  // flag_table (5 bytes)
  se.bytes.push_back(5);
  se.bytes.push_back(0x00);
  se.bytes.push_back(0x11);
  se.bytes.push_back(0x09);
  se.bytes.push_back(0x01);
  // type_table (6 bytes -> header+tables = 15 bytes, ODD offset for every command!)
  se.bytes.push_back(6);
  se.bytes.push_back(4);  // [1] HI16
  se.bytes.push_back(5);  // [2] LO16
  se.bytes.push_back(7);  // [3] JAL26
  se.bytes.push_back(2);  // [4] MIPS32
  se.bytes.push_back(0);  // [5] NONE

  auto emit_base = [&](uint16_t off) {
    // f_idx=1 (flag=0x00), seg=0, offset shifted by (flag_bits+seg_bits = 4)
    push_u16(se.bytes, static_cast<uint16_t>(1u | (off << 4)));
  };
  auto emit_rel = [&](uint16_t f_idx, uint16_t t_idx, int16_t delta) {
    // seg=0, shift_total = 3 + 1 + 3 = 7
    const uint16_t cmd = static_cast<uint16_t>(f_idx | (t_idx << 4) | (static_cast<uint16_t>(delta) << 7));
    push_u16(se.bytes, cmd);
  };

  emit_base(0x00);    // rel_base = 0
  emit_rel(2, 1, 0);  // +0x00: HI16 w/ explicit lo16 = 0x9000 (-0x7000)
  push_u16(se.bytes, 0x9000u);
  emit_rel(3, 1, 4);   // +0x04: HI16 reusing lo16 (-0x7000)!
  emit_rel(4, 2, 4);   // +0x08: LO16
  emit_rel(4, 3, 4);   // +0x0C: JAL26 (rewrites opcode to jal!)
  emit_rel(4, 4, 16);  // +0x1C: MIPS_32 (+16 from 0x0C -> 0x1C)
  const uint32_t rel2_sz = static_cast<uint32_t>(se.bytes.size() - rel2_start);

  se.phdrs.push_back({kPtLoad, load_off, 0, 0, load_sz, load_sz, kPfR | kPfW | kPfX, 0x100});
  se.phdrs.push_back({kPtPspRel2, rel2_off, 0, 0, rel2_sz, 0, kPfR, 4});

  auto blob = se.finalize(kElfEtScePrx, 0, 0x10A23001u);
  auto bv = open_bytes_auto(blob, "ELF");
  REQUIRE(bv != nullptr);

  uint8_t wb[4];
  // 0x08804000 + (-0x7000) = 0x087FD000 -> (0x087FD000 + 0x8000) >> 16 = 0x0880!
  REQUIRE(bv->Read(wb, 0x08804000, 4) == 4);
  CHECK((rd_u32_le(wb) & 0xFFFFu) == 0x0880u);
  // Second HI16 reused lo16 = -0x7000 -> also 0x0880!
  REQUIRE(bv->Read(wb, 0x08804004, 4) == 4);
  CHECK((rd_u32_le(wb) & 0xFFFFu) == 0x0880u);
  // LO16: 0x9000 + 0x4000 = 0xD000
  REQUIRE(bv->Read(wb, 0x08804008, 4) == 4);
  CHECK((rd_u32_le(wb) & 0xFFFFu) == 0xD000u);
  // JAL26: opcode forced to 0x0C000000 (jal) and target relocated to 0x08804018!
  REQUIRE(bv->Read(wb, 0x0880400C, 4) == 4);
  CHECK((rd_u32_le(wb) & 0xFC000000u) == 0x0C000000u);
  CHECK(((rd_u32_le(wb) & 0x03FFFFFFu) << 2) == 0x08804018u);
  // MIPS_32: 0x20 -> 0x08804020
  REQUIRE(bv->Read(wb, 0x0880401C, 4) == 4);
  CHECK(rd_u32_le(wb) == 0x08804020u);
}

TEST_CASE("PS2 VU container loader maps VU1 code + data memory and folds vu_data_base in HLIL") {
  std::vector<uint8_t> blob;
  const char magic[6] = {'P', 'S', '2', 'V', 'U', '\0'};
  blob.insert(blob.end(), magic, magic + 6);
  push_u16(blob, 1);       // version 1
  push_u32(blob, 1);       // unit = VU1
  push_u32(blob, 0);       // flags
  push_u32(blob, 0x0000);  // code_vma
  push_u32(blob, 24);      // code_size (3 packets)
  push_u32(blob, 16);      // data_size (1 quadword)
  push_u32(blob, 0);       // reserved
  // Packet 0: nop | lq.x vf01, 0(vi00) -> loads from vu_data_base + 0 = 0x1100C000!
  push_u32(blob, (0x00u << 25) | (0x8u << 21) | (1u << 16));
  push_u32(blob, 0x000002FFu);
  // Packet 1: [E] nop | nop
  push_u32(blob, 0x8000033Cu);
  push_u32(blob, 0x400002FFu);
  // Packet 2: nop | nop (E delay slot)
  push_u32(blob, 0x8000033Cu);
  push_u32(blob, 0x000002FFu);
  // 16 bytes initial VU1 data
  for (int i = 0; i < 4; ++i) push_u32(blob, 0x3F800000u);

  auto bv = open_bytes_auto(blob, "PS2 VU");
  REQUIRE(bv != nullptr);
  CHECK(bv->GetDefaultPlatform()->GetName() == "ps2-vu1");
  CHECK(bv->IsValidOffset(0x1100C000u));
  auto funcs = bv->GetAnalysisFunctionList();
  REQUIRE(funcs.size() == 1);
  const std::string hlil = ps2psp::test::dump_hlil(funcs[0]);
  CHECK_MSG(hlil.find("1100c000") != std::string::npos,
            "expected folded VU1 data base 0x1100c000 / data_1100c000 in HLIL, got:\n"
                << hlil);

  // Out-of-bounds micro-memory (code_vma + code_size > 4 KiB on VU0) must be rejected cleanly.
  std::vector<uint8_t> oob_vu = blob;
  write_u32_at(oob_vu, 8, 0u);        // unit = VU0 (4 KiB micro-mem)
  write_u32_at(oob_vu, 16, 0x0FF8u);  // code_vma = 0x0FF8 + 24 > 0x1000
  CHECK(open_bytes_auto(oob_vu, "PS2 VU") == nullptr);
}

TEST_CASE("negative loader guards: generic Linux MIPS32 ELF and encrypted ~PSP/~SCE are not hijacked") {
  // Generic Linux MIPS32 LE ELF (e_flags = 0x50001007, no SCE flags/sections)
  SynthElf se;
  push_u32(se.bytes, 0x03E00008u);
  push_u32(se.bytes, 0u);
  se.phdrs.push_back({kPtLoad, 52 + 32, 0x00400000, 0x00400000, 8, 8, kPfR | kPfX, 0x1000});
  auto generic_elf = se.finalize(kElfEtExec, 0x00400000, 0x50001007u);
  Ref<BinaryView> raw_gen = new BinaryData(new FileMetadata(), generic_elf.data(), generic_elf.size());
  for (auto& vt : BinaryViewType::GetViewTypesForData(raw_gen)) {
    CHECK(vt->GetName() != "PS2 VU");
  }
  if (auto gbv = open_bytes_auto(generic_elf, "ELF")) {
    if (auto p = gbv->GetDefaultPlatform()) {
      CHECK(p->GetName() != "ps2-ee");
      CHECK(p->GetName() != "ps2-iop");
      CHECK(p->GetName() != "psp-allegrex");
    }
  }

  // Encrypted ~PSP blob
  std::vector<uint8_t> enc_psp(64, 0);
  std::memcpy(enc_psp.data(), "~PSP", 4);
  Ref<BinaryView> raw_enc = new BinaryData(new FileMetadata(), enc_psp.data(), enc_psp.size());
  for (auto& vt : BinaryViewType::GetViewTypesForData(raw_enc)) {
    CHECK(vt->GetName() != "ELF");
    CHECK(vt->GetName() != "PS2 VU");
  }
}

TEST_CASE("loader edge cases: per-section perms under RWX PT_LOAD, multi-seg PRX/IOP relocs, IOP KSEG1 & non-pure") {
  // 1) Per-section permissions under single RWX PT_LOAD (like commercial PSP BOOT.BIN):
  //    .text (AX) MUST be non-writable + executable; .data (WA) MUST be writable + non-executable!
  SynthElf se;
  se.bytes.resize(0x0C, 0);  // pad 52 + 32 = 84 (0x54) -> 0x60
  const uint32_t load_off = 0x60;
  // .text @ 0x08804000 (0x10 bytes): jr $ra; nop; nop; nop
  push_u32(se.bytes, (REG_RA << 21) | 0x08u);
  push_u32(se.bytes, 0u);
  push_u32(se.bytes, 0u);
  push_u32(se.bytes, 0u);
  // .data @ 0x08804010 (0x10 bytes): ASCII text that must NOT be executable
  const char msg[16] = "hello_data_str!";
  se.bytes.insert(se.bytes.end(), msg, msg + 16);

  se.phdrs.push_back({kPtLoad, load_off, 0x08804000, 0, 0x20, 0x20, kPfR | kPfW | kPfX, 0x10});
  se.shdrs.push_back({});
  auto add_sh = [&](const char* name, uint32_t flags, uint32_t addr, uint32_t off, uint32_t sz) {
    Elf32Shdr s;
    s.sh_name = se.add_shstr(name);
    s.sh_type = 1;
    s.sh_flags = flags;
    s.sh_addr = addr;
    s.sh_offset = off;
    s.sh_size = sz;
    se.shdrs.push_back(s);
  };
  add_sh(".text", kShfAlloc | kShfExecinstr, 0x08804000, load_off, 0x10);
  add_sh(".data", kShfAlloc | kShfWrite, 0x08804010, load_off + 0x10, 0x10);

  auto blob = se.finalize(kElfEtExec, 0x08804000, 0x10A23001u);
  auto bv = open_bytes_auto(blob, "ELF");
  REQUIRE(bv != nullptr);
  CHECK_MSG(!bv->IsOffsetWritable(0x08804000), ".text (AX) must NOT inherit PF_W from RWX PT_LOAD");
  CHECK(bv->IsOffsetExecutable(0x08804000));
  CHECK_MSG(!bv->IsOffsetExecutable(0x08804010), ".data (WA) must NOT inherit PF_X from RWX PT_LOAD");
  CHECK(bv->IsOffsetWritable(0x08804010));
  // Verify PSP DMAC MMIO register (0xBC800000) is mapped & defined!
  auto dmac = bv->GetSymbolByRawName("DMAC_INT_STAT");
  REQUIRE(dmac != nullptr);
  CHECK(dmac->GetAddress() == 0xBC800000u);

  // 2) Multi-segment PRX Type A: seg0 @ orig 0x0, seg1 @ orig 0x100 -> mapped 0x08804000 & 0x08804100;
  //    GPREL16 stays untouched; HI16 pairs across intervening R_MIPS_NONE; target seg1 uses segs[1].mapped_vaddr!
  SynthElf prx;
  // 3 PHDRs: seg0 PT_LOAD, seg1 PT_LOAD, PT_PSPREL1 -> 52 + 96 = 148 (0x94), pad to 0xA0.
  prx.bytes.resize(0x0C, 0);
  const uint32_t s0_off = 0xA0;
  // seg0 (+0x00..+0x17):
  //   +0x00: lui  $a0, 0          (HI16 targeting seg1 -> 0x08804100 + 0x10 = 0x08804110 -> hi=0x0880)
  //   +0x04: lw   $a1, -0x7F00($gp) (R_MIPS_GPREL16 -> MUST remain -0x7F00 = 0x8100!)
  //   +0x08: addiu $a0, $a0, 0x10 (LO16 targeting seg1 -> 0x4110)
  //   +0x0C: jr $ra; nop
  push_u32(prx.bytes, (0x0Fu << 26) | (REG_A0 << 16) | 0u);
  push_u32(prx.bytes, (0x23u << 26) | (REG_GP << 21) | (REG_A1 << 16) | 0x8100u);
  push_u32(prx.bytes, (0x09u << 26) | (REG_A0 << 21) | (REG_A0 << 16) | 0x0010u);
  push_u32(prx.bytes, (REG_RA << 21) | 0x08u);
  push_u32(prx.bytes, 0u);
  const uint32_t s0_sz = 0x14;
  // seg1 (+0x00..+0x1F) @ orig vaddr 0x100 -> mapped 0x08804100:
  const uint32_t s1_off = 0x94 + static_cast<uint32_t>(prx.bytes.size());
  for (int i = 0; i < 8; ++i) push_u32(prx.bytes, 0x11223344u);
  const uint32_t s1_sz = 0x20;
  // Type A relocs: HI16(+0x00, ofs=0, addr=1), GPREL16(+0x04, ofs=0, addr=1), NONE(+0x00), LO16(+0x08, ofs=0, addr=1)
  const uint32_t rel_off = 0x94 + static_cast<uint32_t>(prx.bytes.size());
  auto add_r = [&](uint32_t off, uint8_t ty, uint8_t oseg, uint8_t aseg) {
    push_u32(prx.bytes, off);
    push_u32(prx.bytes,
             static_cast<uint32_t>(ty) | (static_cast<uint32_t>(oseg) << 8) | (static_cast<uint32_t>(aseg) << 16));
  };
  add_r(0x00, 5, 0, 1);  // HI16 -> addr_seg 1!
  add_r(0x04, 7, 0, 1);  // GPREL16 -> MUST be no-op!
  add_r(0x00, 0, 0, 0);  // intervening R_MIPS_NONE
  add_r(0x08, 6, 0, 1);  // LO16 -> addr_seg 1!
  const uint32_t rel_sz = 4u * 8u;

  prx.phdrs.push_back({kPtLoad, s0_off, 0x000, 0, s0_sz, s0_sz, kPfR | kPfX, 0x100});
  prx.phdrs.push_back({kPtLoad, s1_off, 0x100, 0, s1_sz, s1_sz, kPfR | kPfW, 0x100});
  prx.phdrs.push_back({kPtPspRel1, rel_off, 0, 0, rel_sz, 0, kPfR, 4});

  auto prx_blob = prx.finalize(kElfEtScePrx, 0, 0x10A23001u);
  auto pbv = open_bytes_auto(prx_blob, "ELF");
  REQUIRE(pbv != nullptr);
  uint8_t wb[4];
  REQUIRE(pbv->Read(wb, 0x08804000, 4) == 4);
  CHECK((rd_u32_le(wb) & 0xFFFFu) == 0x0880u);
  REQUIRE(pbv->Read(wb, 0x08804004, 4) == 4);
  CHECK_MSG((rd_u32_le(wb) & 0xFFFFu) == 0x8100u, "R_MIPS_GPREL16 must not be modified on relocation");
  REQUIRE(pbv->Read(wb, 0x08804008, 4) == 4);
  CHECK_MSG((rd_u32_le(wb) & 0xFFFFu) == 0x4110u,
            "multi-segment Type A LO16 to seg1 must add segs[1].mapped_vaddr (0x08804100)");

  // 3) PS2 IOP IRX KSEG1 MMIO + non-pure import stub + ELF finalization cleanup (zero ghost functions < 0x10000!)
  SynthElf irx;
  irx.bytes.resize(0x0C, 0);
  const uint32_t irx_off = 0x80;
  push_u32(irx.bytes, (REG_RA << 21) | 0x08u);  // +0x00: _start
  push_u32(irx.bytes, 0u);
  // +0x08: 0x41E00000 import table for "thbase"
  push_u32(irx.bytes, 0x41E00000u);
  push_u32(irx.bytes, 0u);
  push_u32(irx.bytes, 0x00000101u);
  const char thb[8] = {'t', 'h', 'b', 'a', 's', 'e', 0, 0};
  irx.bytes.insert(irx.bytes.end(), thb, thb + 8);
  // +0x1C: ExitThread (ord 8 -> noreturn + non-pure!)
  push_u32(irx.bytes, 0x03E00008u);
  push_u32(irx.bytes, 0x24000008u);
  push_u32(irx.bytes, 0u);
  push_u32(irx.bytes, 0u);
  const uint32_t irx_sz = static_cast<uint32_t>(irx.bytes.size() - 0x0C);

  const uint32_t imod_off = 0x74 + static_cast<uint32_t>(irx.bytes.size());
  push_u32(irx.bytes, 0xFFFFFFFFu);
  push_u32(irx.bytes, 0x0u);
  push_u32(irx.bytes, 0x0u);
  push_u32(irx.bytes, irx_sz);
  push_u32(irx.bytes, 0u);
  push_u32(irx.bytes, 0u);
  push_u16(irx.bytes, 0x0101u);
  const char iname[] = "kseg1_drv";
  irx.bytes.insert(irx.bytes.end(), iname, iname + sizeof(iname));

  irx.phdrs.push_back({kPtSceIopMod, imod_off, 0, 0, 26 + sizeof(iname), 0, kPfR, 4});
  irx.phdrs.push_back({kPtLoad, irx_off, 0, 0, irx_sz, irx_sz, kPfR | kPfW | kPfX, 4});
  auto irx_blob = irx.finalize(kElfEtSceIopRelExec, 0, 0);

  auto ibv = open_bytes_auto(irx_blob, "ELF");
  REQUIRE(ibv != nullptr);
  CHECK(ibv->GetDefaultPlatform()->GetName() == "ps2-iop");
  for (const auto& fn : ibv->GetAnalysisFunctionList()) {
    CHECK_MSG(fn->GetStart() >= 0x00010000u,
              "ELF finalization must wipe ghost pre-rebase function at 0x" << std::hex << fn->GetStart());
  }
  auto istat = ibv->GetSymbolByRawName("IOP_I_STAT");
  REQUIRE(istat != nullptr);
  CHECK(istat->GetAddress() == 0xBF801070u);
  auto iexit = ibv->GetAnalysisFunction(ibv->GetDefaultPlatform(), 0x0001001Cu);
  REQUIRE(iexit != nullptr);
  CHECK(!iexit->CanReturn().GetValue());
  CHECK(!iexit->IsPure().GetValue());

  // 4) Malformed PRX Type A r_off = 0xFFFFFFFC must not wrap/OOB (ASan check) AND small PRX gp >= filesz rebases!
  SynthElf prx2;
  prx2.bytes.resize(0x0C, 0);
  const uint32_t p2_off = 0x80;
  // +0x00: jr $ra; nop
  push_u32(prx2.bytes, (REG_RA << 21) | 0x08u);
  push_u32(prx2.bytes, 0u);
  // +0x08: SceModuleInfo (52 bytes) with gp_value = 0x8000 (past 0x3C filesz, valid via 0x8000-offset convention!)
  const uint32_t mi_off = p2_off + 8u;
  push_u32(prx2.bytes, 0x01010000u);  // attr=0, ver=1.1
  const char mname[28] = "small_prx";
  prx2.bytes.insert(prx2.bytes.end(), mname, mname + 28);
  push_u32(prx2.bytes, 0x8000u);  // gp_value = 0x8000 (un-rebased!)
  push_u32(prx2.bytes, 0u);       // ent_top
  push_u32(prx2.bytes, 0u);       // ent_end
  push_u32(prx2.bytes, 0u);       // stub_top
  push_u32(prx2.bytes, 0u);       // stub_end
  const uint32_t p2_sz = static_cast<uint32_t>(prx2.bytes.size() - 0x0C);
  // Malformed Type A reloc with r_off = 0xFFFFFFFC (would overflow uint32_t off + 4 == 0!)
  const uint32_t bad_rel_off = 0x74 + static_cast<uint32_t>(prx2.bytes.size());
  push_u32(prx2.bytes, 0xFFFFFFFCu);
  push_u32(prx2.bytes, 2u);  // R_MIPS_32, ofs_seg=0, addr_seg=0
  prx2.phdrs.push_back({kPtLoad, p2_off, 0, mi_off, p2_sz, p2_sz, kPfR | kPfX, 0x100});
  prx2.phdrs.push_back({kPtPspRel1, bad_rel_off, 0, 0, 8, 0, kPfR, 4});
  auto prx2_blob = prx2.finalize(kElfEtScePrx, 0, 0x10A23001u);
  auto pbv2 = open_bytes_auto(prx2_blob, "ELF");
  REQUIRE(pbv2 != nullptr);
  auto gp2 = pbv2->QueryMetadata("ps2psp.gp");
  REQUIRE(gp2 && gp2->IsUnsignedInteger());
  CHECK_MSG(
      gp2->GetUnsignedInteger() == 0x0880C000u,
      "small PRX gp_value 0x8000 must still rebase to 0x0880C000, got 0x" << std::hex << gp2->GetUnsignedInteger());

  // 5) Multi-segment IOP IRX: R_MIPS_LO16 following R_MIPSSCE_MHI16 across segments uses the MHI16 high word
  //    rather than assuming seg0 delta.
  SynthElf irx2;
  // 3 PHDRs: PT_SCE_IOPMOD, seg0 PT_LOAD (vaddr 0 -> 0x10000), seg1 PT_LOAD (vaddr 0x100 -> 0x10100).
  // Header = 52 + 96 = 148 (0x94), pad 0x0C to 0xA0.
  irx2.bytes.resize(0x0C, 0);
  const uint32_t i2_s0_off = 0xA0;
  // +0x00: lui $a0, 0 (MHI16, addend = 0x00000110 in seg1 -> mapped 0x00010110 -> hi=1)
  // +0x04: addiu $a0, $a0, 0x0110 (LO16 -> low16(0x00010110) = 0x0110)
  // +0x08: jr $ra; nop
  push_u32(irx2.bytes, (0x0Fu << 26) | (REG_A0 << 16) | 0u);
  push_u32(irx2.bytes, (0x09u << 26) | (REG_A0 << 21) | (REG_A0 << 16) | 0x0110u);
  push_u32(irx2.bytes, (REG_RA << 21) | 0x08u);
  push_u32(irx2.bytes, 0u);
  const uint32_t i2_s0_sz = 0x10;
  const uint32_t i2_s1_off = 0x94 + static_cast<uint32_t>(irx2.bytes.size());
  for (int i = 0; i < 8; ++i) push_u32(irx2.bytes, 0xAABBCCDDu);
  const uint32_t i2_s1_sz = 0x20;
  const uint32_t i2_mod_off = 0x94 + static_cast<uint32_t>(irx2.bytes.size());
  push_u32(irx2.bytes, 0xFFFFFFFFu);
  push_u32(irx2.bytes, 0u);
  push_u32(irx2.bytes, 0u);
  push_u32(irx2.bytes, i2_s0_sz);
  push_u32(irx2.bytes, i2_s1_sz);
  push_u32(irx2.bytes, 0u);
  push_u16(irx2.bytes, 0x0101u);
  const char i2name[] = "mseg_iop";
  irx2.bytes.insert(irx2.bytes.end(), i2name, i2name + sizeof(i2name));
  while ((0x94 + irx2.bytes.size()) & 3u) irx2.bytes.push_back(0);
  const uint32_t i2_rel_off = 0x94 + static_cast<uint32_t>(irx2.bytes.size());
  push_u32(irx2.bytes, 0x00u);
  push_u32(irx2.bytes, 250u);  // R_MIPSSCE_MHI16
  push_u32(irx2.bytes, 0x0110u);
  push_u32(irx2.bytes, 251u);  // R_MIPSSCE_ADDEND -> seg1 (vaddr 0x100 + 0x10)
  push_u32(irx2.bytes, 0x04u);
  push_u32(irx2.bytes, 6u);  // R_MIPS_LO16
  irx2.phdrs.push_back({kPtSceIopMod, i2_mod_off, 0, 0, 26 + sizeof(i2name), 0, kPfR, 4});
  irx2.phdrs.push_back({kPtLoad, i2_s0_off, 0x000, 0, i2_s0_sz, i2_s0_sz, kPfR | kPfX, 4});
  irx2.phdrs.push_back({kPtLoad, i2_s1_off, 0x100, 0, i2_s1_sz, i2_s1_sz, kPfR | kPfW, 4});
  irx2.shdrs.push_back({});
  Elf32Shdr i2_stext;
  i2_stext.sh_name = irx2.add_shstr(".text");
  i2_stext.sh_type = 1;
  i2_stext.sh_flags = kShfAlloc | kShfExecinstr;
  i2_stext.sh_addr = 0;
  i2_stext.sh_offset = i2_s0_off;
  i2_stext.sh_size = i2_s0_sz;
  irx2.shdrs.push_back(i2_stext);
  Elf32Shdr i2_srel;
  i2_srel.sh_name = irx2.add_shstr(".rel.text");
  i2_srel.sh_type = kShtRel;
  i2_srel.sh_info = 1;
  i2_srel.sh_offset = i2_rel_off;
  i2_srel.sh_size = 24;
  i2_srel.sh_entsize = 8;
  irx2.shdrs.push_back(i2_srel);
  auto irx2_blob = irx2.finalize(kElfEtSceIopRelExec, 0, 0);
  auto ibv2 = open_bytes_auto(irx2_blob, "ELF");
  REQUIRE(ibv2 != nullptr);
  uint8_t i2wb[4];
  REQUIRE(ibv2->Read(i2wb, 0x00010000, 4) == 4);
  CHECK((rd_u32_le(i2wb) & 0xFFFFu) == 0x0001u);
  REQUIRE(ibv2->Read(i2wb, 0x00010004, 4) == 4);
  CHECK((rd_u32_le(i2wb) & 0xFFFFu) == 0x0110u);
}
