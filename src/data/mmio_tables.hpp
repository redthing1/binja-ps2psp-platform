#pragma once

#include <cstddef>
#include <cstdint>

#include "binaryninjaapi.h"

namespace ps2psp::data {

struct MmioRegEntry {
  uint64_t addr;
  const char* name;
  uint8_t width;  // 2, 4, 8, or 16 bytes
};

const MmioRegEntry* ps2_ee_mmio_begin();
const MmioRegEntry* ps2_ee_mmio_end();

const MmioRegEntry* ps2_iop_mmio_begin();
const MmioRegEntry* ps2_iop_mmio_end();

const MmioRegEntry* psp_mmio_begin();
const MmioRegEntry* psp_mmio_end();

// Define DataSymbols + typed DataVariables for all entries inside valid segments of `view`.
void apply_mmio_table(BinaryNinja::BinaryView* view, const MmioRegEntry* begin, const MmioRegEntry* end);

}  // namespace ps2psp::data
