#include "data/ps2_ee_syscalls.hpp"

#include <algorithm>
#include <iterator>

namespace ps2psp::data {

namespace {
#include "data/ps2_ee_syscalls_data.inc"
}  // namespace

const Ps2EeSyscallEntry* lookup_ps2_ee_syscall(int32_t num) {
  const auto* first = std::begin(kPs2EeSyscalls);
  const auto* last = std::end(kPs2EeSyscalls);
  const auto* it = std::lower_bound(first, last, num,
                                    [](const Ps2EeSyscallEntry& e, int32_t v) { return e.num < v; });
  if (it != last && it->num == num) return it;
  return nullptr;
}

const Ps2EeSyscallEntry* ps2_ee_syscalls_begin() { return std::begin(kPs2EeSyscalls); }
const Ps2EeSyscallEntry* ps2_ee_syscalls_end() { return std::end(kPs2EeSyscalls); }
size_t ps2_ee_syscalls_count() { return std::size(kPs2EeSyscalls); }

}  // namespace ps2psp::data
