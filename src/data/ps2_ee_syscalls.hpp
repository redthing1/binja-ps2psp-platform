#pragma once

#include <cstddef>
#include <cstdint>

namespace ps2psp::data {

struct Ps2EeSyscallEntry {
  int32_t num;
  const char* name;
  const char* prototype;
  bool noreturn;
};

const Ps2EeSyscallEntry* lookup_ps2_ee_syscall(int32_t num);
const Ps2EeSyscallEntry* ps2_ee_syscalls_begin();
const Ps2EeSyscallEntry* ps2_ee_syscalls_end();
size_t ps2_ee_syscalls_count();

}  // namespace ps2psp::data
