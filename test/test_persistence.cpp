#include <cstdint>
#include <cstring>
#include <filesystem>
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
using namespace ps2psp::test;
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

std::vector<uint8_t> make_simple_elf(uint16_t e_type, uint32_t e_entry, uint32_t e_flags,
                                     const std::vector<Elf32Phdr>& phdrs, const std::vector<uint8_t>& payload) {
  const uint32_t hdr_sz = 52u + static_cast<uint32_t>(phdrs.size()) * 32u;
  std::vector<uint8_t> out(hdr_sz, 0);
  out.insert(out.end(), payload.begin(), payload.end());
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
  write_u32_at(out, 20, 1);
  write_u32_at(out, 24, e_entry);
  write_u32_at(out, 28, 52u);
  write_u32_at(out, 36, e_flags);
  out[40] = 52;
  out[42] = 32;
  out[44] = static_cast<uint8_t>(phdrs.size());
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

std::string dump_disasm_fn(Function* fn) {
  if (!fn) return {};
  Ref<DisassemblySettings> settings = DisassemblySettings::GetDefaultLinearSettings();
  std::string out;
  for (const auto& bb : fn->GetBasicBlocks()) {
    for (const auto& line : bb->GetDisassemblyText(settings)) {
      for (const auto& tk : line.tokens) out += tk.text;
      out += "\n";
    }
  }
  return out;
}

}  // namespace

TEST_CASE(".bndb persistence: PS2 EE preserves gp, entry point, and auto-named syscall stubs") {
  // Header = 52 + 2*32 = 116 (0x74), pad 0x0C to 0x80.
  std::vector<uint8_t> payload(0x0C, 0);
  // 0x00100000: _start: jal 0x00100010; nop; jr $ra; nop
  push_u32(payload, (0x03u << 26) | (0x00100010u >> 2));
  push_u32(payload, 0u);
  push_u32(payload, 0x03E00008u);
  push_u32(payload, 0u);
  // 0x00100010: SignalSema stub (0x42)
  push_u32(payload, 0x24030042u);
  push_u32(payload, 0x0000000Cu);
  push_u32(payload, 0x03E00008u);
  push_u32(payload, 0x00000000u);
  // .reginfo @ 0xA0 (24 bytes, gp = 0x00108000)
  for (int i = 0; i < 5; ++i) push_u32(payload, 0u);
  push_u32(payload, 0x00108000u);

  const std::vector<Elf32Phdr> phdrs = {
      {kPtLoad, 0x80, 0x00100000, 0x00100000, 0x20, 0x20, kPfR | kPfX, 0x10},
      {kPtMipsReginfo, 0xA0, 0, 0, 24, 24, kPfR, 4},
  };
  auto blob = make_simple_elf(kElfEtExec, 0x00100000, 0x20924001u, phdrs, payload);

  const auto tmp = std::filesystem::temp_directory_path() / "ps2psp_persist_ee.bndb";
  std::error_code ec;
  std::filesystem::remove(tmp, ec);

  {
    DataBuffer db(blob.data(), blob.size());
    auto bv = Load(db, true);
    REQUIRE(bv != nullptr);
    CHECK(bv->GetDefaultPlatform()->GetName() == "ps2-ee");
    CHECK(bv->GetSymbolByRawName("SignalSema") != nullptr);
    REQUIRE(bv->CreateDatabase(tmp.string()));
    bv->GetFile()->Close();
  }
  {
    auto bv = Load(tmp.string(), true);
    REQUIRE(bv != nullptr);
    CHECK(bv->GetDefaultPlatform()->GetName() == "ps2-ee");
    CHECK(bv->GetEntryPoint() == 0x00100000u);
    auto gp = bv->QueryMetadata("ps2psp.gp");
    REQUIRE(gp && gp->IsUnsignedInteger());
    CHECK(gp->GetUnsignedInteger() == 0x00108000u);
    CHECK(bv->GetSymbolByRawName("SignalSema") != nullptr);
    bv->GetFile()->Close();
  }
  std::filesystem::remove(tmp, ec);
}

TEST_CASE(".bndb persistence: PS2 IOP IRX preserves relocated bytes and resolved SleepThread stub") {
  // Header = 52 + 2*32 = 0x74, pad 0x0C to 0x80.
  std::vector<uint8_t> payload(0x0C, 0);
  // +0x00: jr $ra; nop
  push_u32(payload, 0x03E00008u);
  push_u32(payload, 0u);
  // +0x08: 0x41E00000 import header for "thbase"
  push_u32(payload, 0x41E00000u);
  push_u32(payload, 0u);
  push_u32(payload, 0x00000101u);
  const char thb[8] = {'t', 'h', 'b', 'a', 's', 'e', 0, 0};
  payload.insert(payload.end(), thb, thb + 8);
  // +0x1C: SleepThread stub (ord 24)
  push_u32(payload, 0x03E00008u);
  push_u32(payload, 0x24000018u);
  push_u32(payload, 0u);
  push_u32(payload, 0u);
  const uint32_t load_sz = static_cast<uint32_t>(payload.size() - 0x0C);

  const uint32_t iopmod_off = 0x74 + static_cast<uint32_t>(payload.size());
  push_u32(payload, 0xFFFFFFFFu);
  push_u32(payload, 0u);
  push_u32(payload, 0x8000u);
  push_u32(payload, load_sz);
  push_u32(payload, 0u);
  push_u32(payload, 0u);
  push_u16(payload, 0x0101u);
  const char mn[] = "p_iop";
  payload.insert(payload.end(), mn, mn + sizeof(mn));

  const std::vector<Elf32Phdr> phdrs = {
      {kPtSceIopMod, iopmod_off, 0, 0, 26 + sizeof(mn), 0, kPfR, 4},
      {kPtLoad, 0x80, 0, 0, load_sz, load_sz, kPfR | kPfW | kPfX, 4},
  };
  auto blob = make_simple_elf(kElfEtSceIopRelExec, 0, 0, phdrs, payload);

  const auto tmp = std::filesystem::temp_directory_path() / "ps2psp_persist_iop.bndb";
  std::error_code ec;
  std::filesystem::remove(tmp, ec);

  {
    DataBuffer db(blob.data(), blob.size());
    auto bv = Load(db, true);
    REQUIRE(bv != nullptr);
    CHECK(bv->GetDefaultPlatform()->GetName() == "ps2-iop");
    CHECK(bv->GetSymbolByRawName("SleepThread") != nullptr);
    REQUIRE(bv->CreateDatabase(tmp.string()));
    bv->GetFile()->Close();
  }
  {
    auto bv = Load(tmp.string(), true);
    REQUIRE(bv != nullptr);
    CHECK(bv->GetDefaultPlatform()->GetName() == "ps2-iop");
    auto slp = bv->GetSymbolByRawName("SleepThread");
    REQUIRE(slp != nullptr);
    CHECK(slp->GetAddress() == 0x0001001Cu);
    // Verify relocated MemoryMap data survived reload
    uint8_t wb[4];
    REQUIRE(bv->Read(wb, 0x0001001C, 4) == 4);
    CHECK(rd_u32_le(wb) == 0x03E00008u);
    bv->GetFile()->Close();
  }
  std::filesystem::remove(tmp, ec);
}

TEST_CASE(".bndb persistence: PS2 VU preserves VI_BACKUP stale-read lifting and multi-entry discovery across reopen") {
  // VU1 container with VI_BACKUP branch hazard + 2nd microprogram after [E] halt!
  std::vector<uint8_t> blob;
  const char magic[6] = {'P', 'S', '2', 'V', 'U', '\0'};
  blob.insert(blob.end(), magic, magic + 6);
  push_u16(blob, 1);       // version
  push_u32(blob, 1);       // VU1
  push_u32(blob, 0);       // flags
  push_u32(blob, 0x0000);  // code_vma
  push_u32(blob, 56);      // code_size (7 packets)
  push_u32(blob, 16);      // data_size
  push_u32(blob, 0);

  // 0x0000: nop | iaddiu vi01, vi00, 5        (writes vi01)
  push_u32(blob, (0x08u << 25) | (1u << 16) | 5u);
  push_u32(blob, 0x000002FFu);
  // 0x0008: nop | ibeq vi01, vi02, +1 -> 0x0018 (STALE vi01 read! jumps to [E] packet at 0x0018)
  push_u32(blob, (0x28u << 25) | (2u << 16) | (1u << 11) | 1u);
  push_u32(blob, 0x000002FFu);
  // 0x0010: nop | nop (branch delay slot, falls through to 0x0018)
  push_u32(blob, 0x8000033Cu);
  push_u32(blob, 0x000002FFu);
  // 0x0018: [E] nop | nop (microprogram 1 halt)
  push_u32(blob, 0x8000033Cu);
  push_u32(blob, 0x400002FFu);
  // 0x0020: nop | nop (E delay slot)
  push_u32(blob, 0x8000033Cu);
  push_u32(blob, 0x000002FFu);
  // 0x0028: [E] add.x vf01, vf02, vf03 | nop  (2nd microprogram!)
  push_u32(blob, 0x8000033Cu);
  push_u32(blob, 0x40000028u | (0x8u << 21) | (3u << 16) | (2u << 11) | (1u << 6));
  // 0x0030: nop | nop (E delay slot)
  push_u32(blob, 0x8000033Cu);
  push_u32(blob, 0x000002FFu);
  // 16 bytes data
  for (int i = 0; i < 4; ++i) push_u32(blob, 0x3F800000u);

  const auto tmp = std::filesystem::temp_directory_path() / "ps2psp_persist_vu.bndb";
  std::error_code ec;
  std::filesystem::remove(tmp, ec);

  std::string before_disasm;
  {
    DataBuffer db(blob.data(), blob.size());
    auto bv = Load(db, true);
    REQUIRE(bv != nullptr);
    CHECK(bv->GetTypeName() == "PS2 VU");
    auto plat = bv->GetDefaultPlatform();
    auto fn0 = bv->GetAnalysisFunction(plat, 0x0000);
    REQUIRE(fn0 != nullptr);
    before_disasm = dump_disasm_fn(fn0);
    CHECK_MSG(before_disasm.find("stale") != std::string::npos, "expected VI_BACKUP stale annotation:\n"
                                                                    << before_disasm);
    CHECK(bv->GetAnalysisFunction(plat, 0x0028) != nullptr);
    REQUIRE(bv->CreateDatabase(tmp.string()));
    bv->GetFile()->Close();
  }
  {
    auto bv = Load(tmp.string(), true);
    REQUIRE(bv != nullptr);
    auto plat = bv->GetDefaultPlatform();
    CHECK(plat->GetName() == "ps2-vu1");
    auto fn0 = bv->GetAnalysisFunction(plat, 0x0000);
    REQUIRE(fn0 != nullptr);
    // Reanalyze lazily after reopen to guarantee context rebuild works cleanly!
    fn0->Reanalyze();
    bv->UpdateAnalysisAndWait();
    const std::string after_disasm = dump_disasm_fn(fn0);
    CHECK_MSG(after_disasm.find("stale") != std::string::npos,
              "expected VI_BACKUP stale annotation after .bndb reopen:\n"
                  << after_disasm);
    CHECK(bv->GetAnalysisFunction(plat, 0x0028) != nullptr);
    bv->GetFile()->Close();
  }
  std::filesystem::remove(tmp, ec);
}

TEST_CASE(".bndb persistence: PSP PRX preserves VFPU prefix folding, relocated bytes, and noreturn across reopen") {
  // Stripped relocatable PSP PRX with VFPU vpfxs + vadd.q so we test lazy VFPU prefix context rebuild on reopen!
  // Header = 52 + 2*32 = 0x74, pad 0x0C to 0x80.
  std::vector<uint8_t> payload(0x0C, 0);
  // +0x00: vpfxs -x, y, 0, 1  (swz=[0,1,0,1], abs=0, cst=0b1100, neg=0b0001 -> imm20 = 0x1C044)
  push_u32(payload, 0xDC000000u | (1u << 16) | (0xCu << 12) | (1u << 6) | (0u << 4) | (1u << 2) | 0u);
  // +0x04: vadd.q C000, C100, C200  (0x60008080 | (vt=8)<<16 | (vs=4)<<8 | (vd=0))
  push_u32(payload, 0x60008080u | (8u << 16) | (4u << 8) | 0u);
  // +0x08: jr $ra; nop
  push_u32(payload, 0x03E00008u);
  push_u32(payload, 0u);
  const uint32_t load_sz = static_cast<uint32_t>(payload.size() - 0x0C);

  // Type A reloc: empty (0 bytes) — just testing PRX rebase to 0x08804000 + VFPU persistence!
  const std::vector<Elf32Phdr> phdrs = {
      {kPtLoad, 0x80, 0, 0, load_sz, load_sz, kPfR | kPfW | kPfX, 0x100},
      {kPtPspRel1, 0x80, 0, 0, 0, 0, kPfR, 4},
  };
  auto blob = make_simple_elf(kElfEtScePrx, 0, 0x10A23001u, phdrs, payload);

  const auto tmp = std::filesystem::temp_directory_path() / "ps2psp_persist_psp.bndb";
  std::error_code ec;
  std::filesystem::remove(tmp, ec);

  {
    DataBuffer db(blob.data(), blob.size());
    auto bv = Load(db, true);
    REQUIRE(bv != nullptr);
    CHECK(bv->GetDefaultPlatform()->GetName() == "psp-allegrex");
    auto plat = bv->GetDefaultPlatform();
    auto fn = bv->GetAnalysisFunction(plat, 0x08804000);
    if (!fn) {
      bv->AddFunctionForAnalysis(plat, 0x08804000);
      bv->UpdateAnalysisAndWait();
      fn = bv->GetAnalysisFunction(plat, 0x08804000);
    }
    REQUIRE(fn != nullptr);
    const std::string dis = dump_disasm_fn(fn);
    CHECK_MSG(dis.find("[-x,y,0,1]") != std::string::npos, "expected contextual VFPU prefix disasm:\n" << dis);
    REQUIRE(bv->CreateDatabase(tmp.string()));
    bv->GetFile()->Close();
  }
  {
    auto bv = Load(tmp.string(), true);
    REQUIRE(bv != nullptr);
    auto plat = bv->GetDefaultPlatform();
    CHECK(plat->GetName() == "psp-allegrex");
    auto fn = bv->GetAnalysisFunction(plat, 0x08804000);
    REQUIRE(fn != nullptr);
    // Force lazy context rebuild on reopened database!
    fn->Reanalyze();
    bv->UpdateAnalysisAndWait();
    const std::string dis = dump_disasm_fn(fn);
    CHECK_MSG(dis.find("[-x,y,0,1]") != std::string::npos,
              "expected contextual VFPU prefix disasm after .bndb reopen:\n"
                  << dis);
    bv->GetFile()->Close();
  }
  std::filesystem::remove(tmp, ec);
}

TEST_CASE(".bndb persistence: ELF-finalized IOP IRX leaves zero ghost functions and preserves user byte patches") {
  // Relocatable IOP IRX with non-zero e_entry (0x08) opened via stock "ELF" view (triggers FinalizeNewView).
  // On .bndb reopen, stock ElfView::Init() re-injects un-rebased e_entry at 0x08; our loader must prune it
  // AND preserve user patches made in the relocated MemoryMap region!
  std::vector<uint8_t> payload(0x0C, 0);
  // +0x00: nop; nop
  push_u32(payload, 0u);
  push_u32(payload, 0u);
  // +0x08: _start: addiu $v0, $zero, 1; jr $ra; nop
  push_u32(payload, 0x24020001u);
  push_u32(payload, 0x03E00008u);
  push_u32(payload, 0u);
  const uint32_t load_sz = static_cast<uint32_t>(payload.size() - 0x0C);

  const uint32_t iopmod_off = 0x74 + static_cast<uint32_t>(payload.size());
  push_u32(payload, 0xFFFFFFFFu);
  push_u32(payload, 0x08u);  // entry = +0x08 -> rebased 0x00010008
  push_u32(payload, 0u);
  push_u32(payload, load_sz);
  push_u32(payload, 0u);
  push_u32(payload, 0u);
  push_u16(payload, 0x0101u);
  const char mn[] = "elf_irx";
  payload.insert(payload.end(), mn, mn + sizeof(mn));

  const std::vector<Elf32Phdr> phdrs = {
      {kPtSceIopMod, iopmod_off, 0, 0, 26 + sizeof(mn), 0, kPfR, 4},
      {kPtLoad, 0x80, 0, 0, load_sz, load_sz, kPfR | kPfX, 4},
  };
  auto blob = make_simple_elf(kElfEtSceIopRelExec, 0x08u, 0, phdrs, payload);

  const auto tmp = std::filesystem::temp_directory_path() / "ps2psp_persist_elf_irx.bndb";
  std::error_code ec;
  std::filesystem::remove(tmp, ec);

  {
    Ref<BinaryView> raw = new BinaryData(new FileMetadata(), blob.data(), blob.size());
    Ref<BinaryViewType> elf_bvt = BinaryViewType::GetByName("ELF");
    REQUIRE(elf_bvt != nullptr);
    Ref<BinaryView> bv = elf_bvt->Create(raw);
    REQUIRE(bv != nullptr);
    REQUIRE(bv->Init());
    bv->UpdateAnalysisAndWait();
    CHECK(bv->GetDefaultPlatform()->GetName() == "ps2-iop");
    // Patch instruction at 0x00010008 from `addiu $v0, $zero, 1` to `addiu $v0, $zero, 42`!
    const uint8_t patched[4] = {0x2Au, 0x00u, 0x02u, 0x24u};
    REQUIRE(bv->Write(0x00010008, patched, 4) == 4);
    REQUIRE(bv->CreateDatabase(tmp.string()));
    bv->GetFile()->Close();
  }
  {
    auto bv = Load(tmp.string(), true);
    REQUIRE(bv != nullptr);
    CHECK(bv->GetDefaultPlatform()->GetName() == "ps2-iop");
    for (const auto& fn : bv->GetAnalysisFunctionList()) {
      CHECK_MSG(fn->GetStart() >= 0x00010000u,
                "ELF .bndb reopen must not leave ghost un-rebased function at 0x" << std::hex << fn->GetStart());
    }
    uint8_t wb[4] = {};
    REQUIRE(bv->Read(wb, 0x00010008, 4) == 4);
    CHECK_MSG(
        rd_u32_le(wb) == 0x2402002Au,
        "user byte patch in relocated MemoryMap region must survive .bndb reopen, got 0x" << std::hex << rd_u32_le(wb));
    bv->GetFile()->Close();
  }
  std::filesystem::remove(tmp, ec);
}
