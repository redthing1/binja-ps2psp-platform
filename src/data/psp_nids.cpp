#include "data/psp_nids.hpp"

#include <zlib.h>

#include <algorithm>
#include <cstring>
#include <iterator>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace ps2psp::data {

namespace {

#include "data/psp_nids_data.inc"

struct NidTable {
  // Backing inflated bytes stay alive for the process lifetime so string_view returns remain valid.
  std::vector<uint8_t> storage;
  std::unordered_map<std::string_view, std::vector<std::pair<uint32_t, std::string_view>>> by_lib;
  std::unordered_map<uint32_t, std::string_view> by_nid_any;
  size_t total = 0;
};

uint16_t rd_u16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t rd_u32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

const NidTable& get_nid_table() {
  static NidTable tbl;
  static std::once_flag once;
  std::call_once(once, []() {
    tbl.storage.resize(kPspNidBlobUncompressedSize);
    uLongf dest_len = kPspNidBlobUncompressedSize;
    if (uncompress(tbl.storage.data(), &dest_len, kPspNidBlobCompressed, sizeof(kPspNidBlobCompressed)) != Z_OK) {
      tbl.storage.clear();
      return;
    }
    const uint8_t* p = tbl.storage.data();
    const uint8_t* end = p + dest_len;
    if (p + 4 > end) return;
    const uint32_t num_libs = rd_u32(p);
    p += 4;
    tbl.by_lib.reserve(num_libs);
    tbl.by_nid_any.reserve(26000);
    for (uint32_t li = 0; li < num_libs; ++li) {
      if (p + 3 > end) break;
      const uint8_t lib_len = p[0];
      const uint16_t num_entries = rd_u16(p + 1);
      p += 3;
      if (p + lib_len > end) break;
      std::string_view lib_name(reinterpret_cast<const char*>(p), lib_len);
      p += lib_len;

      auto& vec = tbl.by_lib[lib_name];
      vec.reserve(num_entries);
      for (uint16_t ei = 0; ei < num_entries; ++ei) {
        if (p + 5 > end) break;
        const uint32_t nid = rd_u32(p);
        const uint8_t name_len = p[4];
        p += 5;
        if (p + name_len > end) break;
        std::string_view fn_name(reinterpret_cast<const char*>(p), name_len);
        p += name_len;
        vec.emplace_back(nid, fn_name);
        tbl.by_nid_any.emplace(nid, fn_name);
        ++tbl.total;
      }
    }
  });
  return tbl;
}

}  // namespace

std::string_view lookup_psp_nid(std::string_view library, uint32_t nid) {
  const auto& tbl = get_nid_table();
  auto it = tbl.by_lib.find(library);
  if (it != tbl.by_lib.end()) {
    const auto& vec = it->second;
    auto vit = std::lower_bound(vec.begin(), vec.end(), nid,
                                [](const std::pair<uint32_t, std::string_view>& e, uint32_t v) { return e.first < v; });
    if (vit != vec.end() && vit->first == nid) return vit->second;
  }
  return {};
}

std::string_view lookup_psp_nid_any_lib(uint32_t nid) {
  const auto& tbl = get_nid_table();
  auto it = tbl.by_nid_any.find(nid);
  return (it != tbl.by_nid_any.end()) ? it->second : std::string_view{};
}

const PspProtoEntry* lookup_psp_proto(std::string_view func_name) {
  const auto* first = std::begin(kPspProtos);
  const auto* last = std::end(kPspProtos);
  const auto* it = std::lower_bound(first, last, func_name,
                                    [](const PspProtoEntry& e, std::string_view k) { return std::string_view(e.name) < k; });
  if (it != last && std::string_view(it->name) == func_name) return it;
  return nullptr;
}

const PspProtoEntry* psp_protos_begin() { return std::begin(kPspProtos); }
const PspProtoEntry* psp_protos_end() { return std::end(kPspProtos); }
size_t psp_protos_count() { return std::size(kPspProtos); }
size_t psp_nid_total_count() { return get_nid_table().total; }

}  // namespace ps2psp::data
