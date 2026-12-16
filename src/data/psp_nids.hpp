#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace ps2psp::data {

struct PspProtoEntry {
  const char* name;
  const char* prototype;
  bool noreturn;
};

// Look up a PSP function/variable name by (library_name, nid). Returns empty string_view if unknown.
// Thread-safe: lazily inflates the zlib-compressed NID table once on first use.
std::string_view lookup_psp_nid(std::string_view library, uint32_t nid);

// Fallback lookup across all libraries when library name is unknown or stripped.
std::string_view lookup_psp_nid_any_lib(uint32_t nid);

const PspProtoEntry* lookup_psp_proto(std::string_view func_name);
const PspProtoEntry* psp_protos_begin();
const PspProtoEntry* psp_protos_end();
size_t psp_protos_count();
size_t psp_nid_total_count();

}  // namespace ps2psp::data
