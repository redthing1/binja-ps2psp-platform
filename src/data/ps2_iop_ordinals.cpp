#include "data/ps2_iop_ordinals.hpp"

#include <algorithm>
#include <cstring>
#include <iterator>

namespace ps2psp::data {

namespace {
#include "data/ps2_iop_ordinals_data.inc"
}  // namespace

const Ps2IopOrdinalEntry* lookup_ps2_iop_ordinal(std::string_view lib, uint16_t ordinal) {
  // Trim trailing NULs and cap to 8 chars (IOP IRX library names are 8-byte fixed fields).
  while (!lib.empty() && lib.back() == '\0') lib.remove_suffix(1);
  if (lib.size() > 8) lib = lib.substr(0, 8);

  const auto* first = std::begin(kPs2IopOrdinals);
  const auto* last = std::end(kPs2IopOrdinals);
  const auto* it = std::lower_bound(first, last, std::pair{lib, ordinal},
                                    [](const Ps2IopOrdinalEntry& e, const std::pair<std::string_view, uint16_t>& k) {
                                      const std::string_view el(e.lib);
                                      if (el != k.first) return el < k.first;
                                      return e.ordinal < k.second;
                                    });
  if (it != last && std::string_view(it->lib) == lib && it->ordinal == ordinal) return it;
  return nullptr;
}

const Ps2IopOrdinalEntry* ps2_iop_ordinals_begin() { return std::begin(kPs2IopOrdinals); }
const Ps2IopOrdinalEntry* ps2_iop_ordinals_end() { return std::end(kPs2IopOrdinals); }
size_t ps2_iop_ordinals_count() { return std::size(kPs2IopOrdinals); }

}  // namespace ps2psp::data
