#include "loader/ps2_vu_view.hpp"

#include <cstring>

#include "loader/elf_common.hpp"

using namespace BinaryNinja;

namespace ps2psp::loader {

namespace {

// 32-byte PS2VU container header:
// [0..5]   "PS2VU\0"
// [6..7]   version (1)
// [8..11]  unit (0 = VU0, 1 = VU1)
// [12..15] flags (reserved)
// [16..19] code_vma (byte address, 8-byte aligned)
// [20..23] code_size (bytes)
// [24..27] data_size (optional initial VU data memory bytes after code)
// [28..31] reserved
struct Ps2VuHeader {
  uint16_t version = 0;
  uint32_t unit = 1;
  uint32_t flags = 0;
  uint32_t code_vma = 0;
  uint32_t code_size = 0;
  uint32_t data_size = 0;
};

bool parse_ps2_vu_header(BinaryView* raw, Ps2VuHeader& out) {
  if (!raw || raw->GetLength() < 32) return false;
  uint8_t h[32];
  if (raw->Read(h, 0, 32) < 32) return false;
  if (std::memcmp(h, "PS2VU\0", 6) != 0) return false;
  out.version = rd_u16_le(h + 6);
  out.unit = rd_u32_le(h + 8);
  out.flags = rd_u32_le(h + 12);
  out.code_vma = rd_u32_le(h + 16);
  out.code_size = rd_u32_le(h + 20);
  out.data_size = rd_u32_le(h + 24);
  if (out.version != 1 || (out.unit != 0 && out.unit != 1)) return false;
  if (out.code_size == 0 || (out.code_size & 7u) != 0 || (out.code_vma & 7u) != 0) return false;
  const uint64_t need = 32ull + out.code_size + out.data_size;
  return need <= raw->GetLength();
}

class Ps2VuBinaryView final : public BinaryView {
  uint64_t m_entry = 0;

 public:
  explicit Ps2VuBinaryView(BinaryView* data) : BinaryView("PS2 VU", data->GetFile(), data) {}

  bool Init() override {
    if (GetFile() && GetFile()->IsBackedByDatabase()) {
      if (auto md = QueryMetadata("ps2psp.entry"); md && md->IsUnsignedInteger()) {
        m_entry = md->GetUnsignedInteger();
      }
      return true;
    }

    Ref<BinaryView> raw = GetParentView();
    Ps2VuHeader hdr;
    if (!parse_ps2_vu_header(raw, hdr)) return false;

    Ref<Architecture> arch = Architecture::GetByName("ps2-vu");
    Ref<Platform> plat = Platform::GetByName(hdr.unit == 0 ? "ps2-vu0" : "ps2-vu1");
    if (!arch || !plat) return false;

    SetDefaultArchitecture(arch);
    SetDefaultPlatform(plat);

    const uint64_t data_base = (hdr.unit == 0) ? 0x11004000ull : 0x1100C000ull;
    const uint64_t data_max = (hdr.unit == 0) ? 0x1000ull : 0x4000ull;
    StoreMetadata("ps2psp.vu_unit", new Metadata(static_cast<uint64_t>(hdr.unit)));
    StoreMetadata("ps2psp.vu_data_base", new Metadata(data_base));

    // Map VU microcode segment
    AddAutoSegment(hdr.code_vma, hdr.code_size, 32, hdr.code_size,
                   SegmentReadable | SegmentExecutable | SegmentContainsCode);
    AddAutoSection(hdr.unit == 0 ? ".vu0text" : ".vu1text", hdr.code_vma, hdr.code_size, ReadOnlyCodeSectionSemantics);

    // Map VU data memory (backed by initial data if present, zero-filled remainder up to unit mem size)
    const uint64_t backed_data = std::min<uint64_t>(hdr.data_size, data_max);
    AddAutoSegment(data_base, data_max, backed_data ? (32ull + hdr.code_size) : 0, backed_data,
                   SegmentReadable | SegmentWritable | SegmentContainsData);
    AddAutoSection(hdr.unit == 0 ? ".vu0data" : ".vu1data", data_base, data_max, ReadWriteDataSectionSemantics);

    m_entry = hdr.code_vma;
    StoreMetadata("ps2psp.entry", new Metadata(m_entry));
    DefineAutoSymbol(new Symbol(FunctionSymbol, "vu_main", hdr.code_vma));
    AddEntryPointForAnalysis(plat, hdr.code_vma);
    return true;
  }

  bool PerformIsExecutable() const override { return true; }
  uint64_t PerformGetEntryPoint() const override { return m_entry; }
  BNEndianness PerformGetDefaultEndianness() const override { return LittleEndian; }
  size_t PerformGetAddressSize() const override { return 4; }
};

class Ps2VuBinaryViewType final : public BinaryViewType {
 public:
  Ps2VuBinaryViewType() : BinaryViewType("PS2 VU", "PS2 VU") {}

  Ref<BinaryView> Create(BinaryView* data) override { return new Ps2VuBinaryView(data); }
  Ref<BinaryView> Parse(BinaryView* data) override { return new Ps2VuBinaryView(data); }

  bool IsTypeValidForData(BinaryView* data) override {
    Ps2VuHeader hdr;
    return parse_ps2_vu_header(data, hdr);
  }
};

}  // namespace

void register_ps2_vu_view() { BinaryViewType::Register(new Ps2VuBinaryViewType()); }

}  // namespace ps2psp::loader
