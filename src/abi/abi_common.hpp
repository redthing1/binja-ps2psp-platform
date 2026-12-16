#pragma once

#include <array>
#include <cstdint>
#include <set>
#include <string>

#include "binaryninjaapi.h"
#include "mips/mips_types.hpp"

namespace ps2psp::abi {

inline constexpr std::array<uint32_t, 8> kMips8IntArgs = {
    mips::REG_A0, mips::REG_A1, mips::REG_A2, mips::REG_A3, mips::REG_T0, mips::REG_T1, mips::REG_T2, mips::REG_T3,
};

inline constexpr std::array<uint32_t, 8> kMips8FloatArgs = {
    mips::REG_F0 + 12, mips::REG_F0 + 13, mips::REG_F0 + 14, mips::REG_F0 + 15,
    mips::REG_F0 + 16, mips::REG_F0 + 17, mips::REG_F0 + 18, mips::REG_F0 + 19,
};

inline BinaryNinja::Ref<BinaryNinja::Type> resolve_named(BinaryNinja::BinaryView* view,
                                                         BinaryNinja::Ref<BinaryNinja::Type> t) {
  std::set<std::string> seen;
  while (t && t->GetClass() == NamedTypeReferenceClass && view) {
    auto ntr = t->GetNamedTypeReference();
    if (!ntr) break;
    const std::string key = ntr->GetTypeId().empty() ? ntr->GetName().GetString() : ntr->GetTypeId();
    if (!seen.insert(key).second) break;
    auto d = t->DerefNamedTypeReference(view);
    if (!d) break;
    t = d;
  }
  return t;
}

inline bool is_f32_scalar(BinaryNinja::BinaryView* view, BinaryNinja::Ref<BinaryNinja::Type> t) {
  t = resolve_named(view, std::move(t));
  return t && t->IsFloat() && t->GetWidth() == 4;
}

inline int64_t align_up(int64_t v, int64_t a) {
  if (a <= 1) return v;
  const int64_t r = v % a;
  return r ? (v + (a - r)) : v;
}

inline BinaryNinja::RegisterValue query_gp_metadata(BinaryNinja::Function* func) {
  BinaryNinja::RegisterValue rv;
  if (!func) return rv;
  BinaryNinja::Ref<BinaryNinja::BinaryView> bv = func->GetView();
  if (!bv) return rv;
  BinaryNinja::Ref<BinaryNinja::Metadata> md = bv->QueryMetadata("ps2psp.gp");
  if (md && md->IsUnsignedInteger()) {
    rv.state = ConstantPointerValue;
    rv.value = static_cast<int64_t>(md->GetUnsignedInteger());
  }
  return rv;
}

}  // namespace ps2psp::abi
