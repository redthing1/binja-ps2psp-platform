#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "binaryninjaapi.h"
#include "highlevelilinstruction.h"
#include "lowlevelilinstruction.h"
#include "mediumlevelilinstruction.h"

namespace ps2psp::test {

inline std::vector<uint8_t> pack_words(const std::vector<uint32_t>& words) {
  std::vector<uint8_t> out(words.size() * 4);
  for (size_t i = 0; i < words.size(); ++i) {
    out[i * 4 + 0] = static_cast<uint8_t>(words[i] & 0xFFu);
    out[i * 4 + 1] = static_cast<uint8_t>((words[i] >> 8) & 0xFFu);
    out[i * 4 + 2] = static_cast<uint8_t>((words[i] >> 16) & 0xFFu);
    out[i * 4 + 3] = static_cast<uint8_t>((words[i] >> 24) & 0xFFu);
  }
  return out;
}

class SimpleTestPlatform : public BinaryNinja::Platform {
 public:
  SimpleTestPlatform(BinaryNinja::Architecture* arch, const std::string& name) : Platform(arch, name) {}
};

class SimpleTestView : public BinaryNinja::BinaryView {
  BinaryNinja::Ref<BinaryNinja::Platform> m_plat;
  uint64_t m_code_base;
  size_t m_code_size;
  uint64_t m_ro_base;
  size_t m_ro_size;

 public:
  SimpleTestView(BinaryNinja::BinaryView* parent, BinaryNinja::Ref<BinaryNinja::Platform> plat, uint64_t code_base,
                 size_t code_size, uint64_t ro_base, size_t ro_size)
      : BinaryView("Ps2PspTestView", parent->GetFile(), parent),
        m_plat(std::move(plat)),
        m_code_base(code_base),
        m_code_size(code_size),
        m_ro_base(ro_base),
        m_ro_size(ro_size) {}

  bool Init() override {
    SetDefaultArchitecture(m_plat->GetArchitecture());
    SetDefaultPlatform(m_plat);
    AddAutoSegment(m_code_base, m_code_size, 0, m_code_size, SegmentReadable | SegmentExecutable);
    AddAutoSection(".text", m_code_base, m_code_size, ReadOnlyCodeSectionSemantics);
    if (m_ro_size > 0) {
      AddAutoSegment(m_ro_base, m_ro_size, m_code_size, m_ro_size, SegmentReadable);
      AddAutoSection(".rodata", m_ro_base, m_ro_size, ReadOnlyDataSectionSemantics);
    }
    m_plat->BinaryViewInit(this);
    return true;
  }
};

inline BinaryNinja::Ref<BinaryNinja::BinaryView> make_code_view(BinaryNinja::Ref<BinaryNinja::Platform> plat,
                                                                uint64_t base, const std::vector<uint32_t>& words,
                                                                const std::vector<uint8_t>& rodata = {},
                                                                uint64_t ro_base = 0x200000) {
  auto code = pack_words(words);
  std::vector<uint8_t> backing = code;
  backing.insert(backing.end(), rodata.begin(), rodata.end());

  auto raw = new BinaryNinja::BinaryData(new BinaryNinja::FileMetadata(), backing.data(), backing.size());
  BinaryNinja::Ref<BinaryNinja::BinaryView> bv =
      new SimpleTestView(raw, plat, base, code.size(), ro_base, rodata.size());
  bv->Init();
  BinaryNinja::Settings::Instance()->Set("analysis.linearSweep.autorun", false, bv);
  BinaryNinja::Settings::Instance()->Set("analysis.pointerSweep.autorun", false, bv);
  bv->AddFunctionForAnalysis(plat, base);
  bv->UpdateAnalysisAndWait();
  return bv;
}

inline BinaryNinja::Ref<BinaryNinja::BinaryView> make_arch_code_view(BinaryNinja::Architecture* arch, uint64_t base,
                                                                     const std::vector<uint32_t>& words,
                                                                     const std::vector<uint8_t>& rodata = {},
                                                                     uint64_t ro_base = 0x200000) {
  BinaryNinja::Ref<BinaryNinja::Platform> plat = new SimpleTestPlatform(arch, arch->GetName() + "-test");
  return make_code_view(plat, base, words, rodata, ro_base);
}

inline std::string dump_hlil(BinaryNinja::Ref<BinaryNinja::Function> fn) {
  if (!fn || !fn->GetHighLevelIL()) return {};
  std::string out;
  auto lines = fn->GetHighLevelIL()->GetExprText(fn->GetHighLevelIL()->GetRootExpr());
  for (const auto& l : lines) {
    for (const auto& t : l.tokens) out += t.text;
    out += "\n";
  }
  return out;
}

}  // namespace ps2psp::test
