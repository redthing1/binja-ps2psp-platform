#include "analysis/vu_analysis.hpp"

#include <cstdint>
#include <cstdio>

#include "loader/elf_common.hpp"
#include "vu/vu_types.hpp"

using namespace BinaryNinja;

namespace ps2psp::analysis {

namespace {

bool is_vu_nop_packet(uint32_t lo, uint32_t hi) {
  if (lo == 0 && hi == 0) return true;
  // Never treat [I] (LOI immediate load) or [E] (microprogram halt) packets as skippable NOP padding!
  if ((hi & 0xC0000000u) != 0) return false;
  const uint32_t hi_no_flags = hi & 0x07FFFFFFu;
  const bool hi_nop = (hi_no_flags == 0x000002FFu);
  const bool lo_nop = (lo == 0x8000033Cu || lo == 0x00000000u);
  return hi_nop && lo_nop;
}

void run_vu_activity(Ref<AnalysisContext> ctx) {
  if (!ctx) return;
  Ref<BinaryView> view = ctx->GetBinaryView();
  run_vu_entry_discovery(view);
}

}  // namespace

void run_vu_entry_discovery(BinaryView* view) {
  if (!view) return;
  Ref<Platform> plat = view->GetDefaultPlatform();
  if (!plat || (plat->GetName() != "ps2-vu0" && plat->GetName() != "ps2-vu1")) return;

  for (const auto& seg : view->GetSegments()) {
    if (!(seg->GetFlags() & SegmentExecutable)) continue;
    const uint64_t seg_start = seg->GetStart();
    const uint64_t seg_len = seg->GetLength();
    if (seg_len < 24 || seg_len > 0x10000) continue;

    DataBuffer buf = view->ReadBuffer(seg_start, static_cast<size_t>(seg_len));
    const auto* p = static_cast<const uint8_t*>(buf.GetData());
    const size_t blen = buf.GetLength();

    for (size_t off = 0; off + 24 <= blen; off += 8) {
      const uint32_t hi = loader::rd_u32_le(p + off + 4);
      // Bit 30 of upper instruction is the [E] microprogram end bit.
      if ((hi & 0x40000000u) == 0) continue;

      // Packet at off is [E], packet at off+8 is its 1-cycle delay slot; next program starts at off+16.
      size_t cand_off = off + 16;
      while (cand_off + 8 <= blen) {
        const uint32_t clo = loader::rd_u32_le(p + cand_off);
        const uint32_t chi = loader::rd_u32_le(p + cand_off + 4);
        if (!is_vu_nop_packet(clo, chi)) break;
        cand_off += 8;
      }
      if (cand_off + 8 > blen) break;

      // Verify candidate decodes cleanly as a VU VLIW packet.
      vu::VuPacket pkt;
      const uint64_t cand_addr = seg_start + cand_off;
      const uint32_t clo = loader::rd_u32_le(p + cand_off);
      const uint32_t chi = loader::rd_u32_le(p + cand_off + 4);
      if (!vu::decode_vu_packet(clo, chi, cand_addr, pkt)) continue;

      if (!view->GetAnalysisFunctionsContainingAddress(cand_addr).empty()) continue;

      char name[48];
      std::snprintf(name, sizeof(name), "vu_entry_%04llx", static_cast<unsigned long long>(cand_addr));
      if (!view->GetSymbolByAddress(cand_addr)) {
        view->DefineAutoSymbol(new Symbol(FunctionSymbol, name, cand_addr));
      }
      view->AddFunctionForAnalysis(plat, cand_addr, false);
    }
  }
}

bool register_vu_activity(Workflow* moduleWorkflow) {
  if (!moduleWorkflow) return false;
  static const char* kConfig = R"({
    "name": "analysis.ps2psp.vuEntries",
    "title": "Discover PS2 VU Microprogram Entries",
    "description": "Discovers additional VU0/VU1 microprogram entry points after [E]-bit halt delay slots.",
    "role": "action",
    "eligibility": {
      "runOnce": true,
      "predicates": [
        {
          "type": "platform",
          "operator": "in",
          "value": ["ps2-vu0", "ps2-vu1"]
        }
      ]
    },
    "dependencies": {
      "downstream": ["core.module.update"]
    }
  })";
  auto act = moduleWorkflow->RegisterActivity(kConfig, run_vu_activity);
  return act && moduleWorkflow->Insert("core.module.finishUpdate", "analysis.ps2psp.vuEntries");
}

}  // namespace ps2psp::analysis
