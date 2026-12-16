#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "mips/mips_context.hpp"
#include "mips/mips_types.hpp"

namespace ps2psp::mips {

enum class VfpuSize : uint8_t {
  S = 1,  // .s (scalar / 1x1)
  P = 2,  // .p (pair / 2x2)
  T = 3,  // .t (triple / 3x3)
  Q = 4,  // .q (quad / 4x4)
};

enum class VfpuOp : uint16_t {
  Invalid = 0,

  // COP2 scalar transfers & branches (preserve prefixes unless mtv/mtvc writes ctrl 0..2)
  Mfv,
  Mtv,
  Mfvc,
  Mtvc,
  Bvf,
  Bvt,
  Bvfl,
  Bvtl,

  // Loads & stores (preserve prefixes; loads ignore DPFX!)
  LvS,
  SvS,
  LvQ,
  SvQ,
  LvlQ,
  LvrQ,
  SvlQ,
  SvrQ,

  // Prefix setters & immediate loads
  Vpfxs,
  Vpfxt,
  Vpfxd,
  Viim,
  Vfim,

  // Control moves & sync (preserve prefixes unless vmtvc writes ctrl 0..2)
  Vmfvc,
  Vmtvc,
  Vnop,
  Vsync,
  Vflush,

  // VFPU0 (op=24)
  Vadd,
  Vsub,
  Vsbn,
  Vdiv,

  // VFPU1 (op=25)
  Vmul,
  Vdot,
  Vscl,
  Vhdp,
  Vcrs,
  Vdet,

  // VFPU3 (op=27)
  Vcmp,
  Vmin,
  Vmax,
  Vscmp,
  Vsge,
  Vslt,

  // VFPU4 (op=52, sub=0)
  Vmov,
  Vabs,
  Vneg,
  Vidt,
  Vsat0,
  Vsat1,
  Vzero,
  Vone,
  Vrcp,
  Vrsq,
  Vsin,
  Vcos,
  Vexp2,
  Vlog2,
  Vsqrt,
  Vasin,
  Vnrcp,
  Vnsin,
  Vrexp2,

  // VFPU7 (op=52, sub=1)
  Vrnds,
  VrndI,
  VrndF1,
  VrndF2,
  Vf2h,
  Vh2f,
  Vsbz,
  Vlgb,
  Vuc2i,
  Vc2i,
  Vus2i,
  Vs2i,
  Vi2uc,
  Vi2c,
  Vi2us,
  Vi2s,

  // VFPU9 (op=52, sub=2)
  Vsrt1,
  Vsrt2,
  Vbfy1,
  Vbfy2,
  Vocp,
  Vsocp,
  Vfad,
  Vavg,
  Vsrt3,
  Vsrt4,
  Vsgn,
  Vt4444,
  Vt5551,
  Vt5650,

  // VFPU4Jump direct (op=52, sub=3, 16..21, 24..31)
  Vcst,
  Vf2in,
  Vf2iz,
  Vf2iu,
  Vf2id,
  Vi2f,
  Vcmovt,
  Vcmovf,
  Vwbn,

  // VFPU6 (op=60)
  Vmmul,
  Vtfm,
  Vhtfm,
  Vmscl,
  Vcrsp,
  Vqmul,
  Vmmov,
  Vmidt,
  Vmzero,
  Vmone,
  Vrot,
};

enum class VfpuPrefixBehavior : uint8_t {
  Preserves = 0,  // Does NOT consume or modify SPFX/TPFX/DPFX
  SetsSpfx,       // vpfxs
  SetsTpfx,       // vpfxt
  SetsDpfx,       // vpfxd
  WritesCtrlReg,  // mtvc / vmtvc (if ctrl 0/1/2 -> Unknown, else Preserves)
  Consumes,       // Consumes & resets SPFX/TPFX/DPFX to default
};

struct VfpuDecoded {
  VfpuOp op = VfpuOp::Invalid;
  VfpuSize size = VfpuSize::S;
  VfpuPrefixBehavior prefix_behavior = VfpuPrefixBehavior::Preserves;
  uint8_t vd = 0;    // 7-bit VFPU reg/matrix (or ctrl reg)
  uint8_t vs = 0;    // 7-bit VFPU reg/matrix (or GPR rs)
  uint8_t vt = 0;    // 7-bit VFPU reg/matrix (or GPR rt)
  uint8_t gpr = 0;   // MIPS GPR (rt for mfv/mtv, rs for lv/sv)
  uint8_t ctrl = 0;  // VFPU control reg 0..15 (for mfvc/mtvc/vmfvc/vmtvc)
  uint8_t imm8 = 0;  // scale / cond / cc / vrot imm5 / vcst const / vwbn exp
  bool wb = false;   // sv.q , wb
  bool branch_likely = false;
  int32_t simm = 0;     // memory offset / viim imm16
  uint32_t uimm = 0;    // 20-bit prefix data / vfim bits
  uint64_t target = 0;  // bvf/bvt target
};

bool decode_vfpu_detailed(uint32_t word, uint64_t addr, VfpuDecoded& out);

// Exact 7-bit Allegrex VFPU register/matrix element resolution (mod-4 wrap-around).
// Returns physical BN register IDs (REG_VFPU_BASE + mtx*16 + col*4 + row).
std::array<uint32_t, 4> vfpu_vec_regs(uint8_t reg7, VfpuSize sz);

// Matrix layout: out[j*4 + i] = element (j-th vector, i-th lane), matching PPSSPP ReadMatrix!
// For M (t=0): out[j*4 + i] = phys(mtx, (col+j)&3, (row+i)&3)  [col j, row i]
// For E (t=1): out[j*4 + i] = phys(mtx, (row+i)&3, (col+j)&3)  [row j, col i]
std::array<uint32_t, 16> vfpu_mtx_regs(uint8_t reg7, VfpuSize sz);

std::string vfpu_vec_name(uint8_t reg7, VfpuSize sz);
std::string vfpu_mtx_name(uint8_t reg7, VfpuSize sz);
std::string vfpu_ctrl_name(uint8_t ctrl);
const char* vfpu_size_suffix(VfpuSize sz);

// Half-precision (IEEE 754 binary16) to float32 conversion for vfim.s.
float vfpu_half_to_float(uint16_t h);

// Prefix formatting helpers (used by both vpfxs/t/d and contextual annotation).
std::string format_vfpu_st_prefix(uint32_t pfx, uint8_t lanes = 4);
std::string format_vfpu_d_prefix(uint32_t pfx, uint8_t lanes = 4);

}  // namespace ps2psp::mips
