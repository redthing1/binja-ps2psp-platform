#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

#include "binaryninjaapi.h"

namespace ps2psp {

inline uint16_t rd_u16_le(const uint8_t* p) { return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8); }

inline uint32_t rd_u32_le(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

inline void wr_u32_le(uint8_t* p, uint32_t v) {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

constexpr int32_t sext5(uint32_t v) {
  const uint32_t m = v & 0x1Fu;
  return (m & 0x10u) ? static_cast<int32_t>(m | ~0x1Fu) : static_cast<int32_t>(m);
}

constexpr int32_t sext16(uint32_t v) { return static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFFu)); }

constexpr uint64_t sext64(int32_t v) { return static_cast<uint64_t>(static_cast<int64_t>(v)); }

inline std::string hex_s32(int32_t v) {
  char buf[32];
  if (v < 0) {
    std::snprintf(buf, sizeof(buf), "-0x%x", static_cast<uint32_t>(-static_cast<int64_t>(v)));
  } else {
    std::snprintf(buf, sizeof(buf), "0x%x", static_cast<uint32_t>(v));
  }
  return buf;
}

inline std::string hex_u32(uint32_t v) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "0x%x", v);
  return buf;
}

inline std::string hex_addr(uint64_t v) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "0x%llx", static_cast<unsigned long long>(v));
  return buf;
}

inline BNLowLevelILLabel* safe_label_for_addr(BinaryNinja::LowLevelILFunction& il, uint64_t target) {
  BinaryNinja::Ref<BinaryNinja::Architecture> arch = il.GetArchitecture();
  return arch ? il.GetLabelForAddress(arch, target) : nullptr;
}

inline void safe_set_cur_addr(BinaryNinja::LowLevelILFunction& il, uint64_t addr) {
  if (BinaryNinja::Ref<BinaryNinja::Architecture> arch = il.GetArchitecture()) {
    il.SetCurrentAddress(arch, addr);
  }
}

inline void emit_jump_to_target(BinaryNinja::LowLevelILFunction& il, uint64_t target) {
  if (BNLowLevelILLabel* existing = safe_label_for_addr(il, target)) {
    il.AddInstruction(il.Goto(*existing));
  } else {
    il.AddInstruction(il.Jump(il.ConstPointer(4, target)));
  }
}

}  // namespace ps2psp
