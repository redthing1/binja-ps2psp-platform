#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace ps2psp::data {

struct Ps2IopOrdinalEntry {
  const char* lib;       // Up to 8-byte IOP library name (null-terminated)
  uint16_t ordinal;
  const char* name;
  const char* prototype; // Empty string if only symbol name is known
  bool noreturn;
};

const Ps2IopOrdinalEntry* lookup_ps2_iop_ordinal(std::string_view lib, uint16_t ordinal);
const Ps2IopOrdinalEntry* ps2_iop_ordinals_begin();
const Ps2IopOrdinalEntry* ps2_iop_ordinals_end();
size_t ps2_iop_ordinals_count();

}  // namespace ps2psp::data
