#pragma once

#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "binaryninjaapi.h"

namespace ps2psp::vu {

// ---------------------------------------------------------------------------
// PS2 VU0/VU1 register IDs (lane-split 32-bit VF/ACC + 16-bit VI + ctrl)
// ---------------------------------------------------------------------------
enum VuReg : uint32_t {
  // vf00.x..vf31.w: 128 scalar 4-byte float registers.
  // reg = VU_REG_VF_BASE + vf * 4 + lane (0=x, 1=y, 2=z, 3=w).
  // vf00 is hardwired (0.0, 0.0, 0.0, 1.0) on reads; writes drop reg update but STILL update MAC/Status!
  VU_REG_VF_BASE = 0,
  VU_REG_VF_LAST = 127,

  // ACC.x..ACC.w (4-byte float)
  VU_REG_ACC_BASE = 128,
  VU_REG_ACC_LAST = 131,

  // vi00..vi15 (2-byte integer; vi00 hardwired 0; vi15 conventional link reg)
  VU_REG_VI_BASE = 132,
  VU_REG_VI_LAST = 147,

  // Special / control registers
  VU_REG_I = 148,          // 4-byte float immediate register (LOI)
  VU_REG_Q = 149,          // 4-byte float FDIV/FSQRT/FRSQRT result
  VU_REG_P = 150,          // 4-byte float EFU result (VU1)
  VU_REG_R = 151,          // 4-byte float PRNG register (1.0 .. 1.9999999)
  VU_REG_STATUS = 152,     // 2-byte status flags: [11:6]=sticky, [5:0]=live
  VU_REG_MAC = 153,        // 2-byte MAC flags: [15:12]=O, [11:8]=U, [7:4]=S, [3:0]=Z
  VU_REG_CLIP = 154,       // 4-byte CLIP 24-bit shift register (4 x 6-bit)
  VU_REG_TOP = 155,        // 2-byte VIF double-buffer base (VU1 XTOP)
  VU_REG_ITOP = 156,       // 2-byte VIF ITOP register (XITOP)
  VU_REG_DATA_BASE = 157,  // 4-byte Harvard VU data memory base (0x11004000 VU0 / 0x1100C000 VU1)
  VU_REG_SP = 158,         // 4-byte synthetic stack pointer (VU has no hardware stack)
};

constexpr uint32_t vf_reg(uint8_t vf, uint8_t lane) {
  return VU_REG_VF_BASE + static_cast<uint32_t>(vf & 31u) * 4u + (lane & 3u);
}
constexpr uint32_t acc_reg(uint8_t lane) { return VU_REG_ACC_BASE + (lane & 3u); }
constexpr uint32_t vi_reg(uint8_t vi) { return VU_REG_VI_BASE + static_cast<uint32_t>(vi & 15u); }

// ---------------------------------------------------------------------------
// VU Intrinsics
// ---------------------------------------------------------------------------
enum VuIntrinsic : uint32_t {
  VU_INTRIN_MIN = 1,
  VU_INTRIN_MAX,
  VU_INTRIN_CLIPW,
  VU_INTRIN_UPDATE_MAC,
  VU_INTRIN_UPDATE_STATUS,
  VU_INTRIN_UPDATE_DIV_STATUS,
  VU_INTRIN_RNEXT,
  VU_INTRIN_RINIT,
  VU_INTRIN_RXOR,
  VU_INTRIN_XGKICK,
  VU_INTRIN_WAITQ,
  VU_INTRIN_WAITP,
  VU_INTRIN_ESIN,
  VU_INTRIN_EATAN,
  VU_INTRIN_EEXP,
  VU_INTRIN_HALT_VF1,
  VU_INTRIN_HALT_VF2,
  VU_INTRIN_HALT_VF3,
  VU_INTRIN_HALT_VF4,
  VU_INTRIN_HALT_VI,
};

constexpr uint64_t vu_mem_mask(uint64_t addr) {
  // VU0 micro/data memory (0x11000000..0x11007FFF) is 4 KiB (0x0FFF); VU1 / overlays are 16 KiB (0x3FFF).
  return (addr >= 0x11000000ull && addr < 0x11008000ull) ? 0x0FFFull : 0x3FFFull;
}

// ---------------------------------------------------------------------------
// Upper (FMAC) opcodes
// ---------------------------------------------------------------------------
enum class VuUpperOp : uint8_t {
  Invalid = 0,
  Nop,
  Add,
  AddBc,
  AddI,
  AddQ,
  Sub,
  SubBc,
  SubI,
  SubQ,
  Mul,
  MulBc,
  MulI,
  MulQ,
  Madd,
  MaddBc,
  MaddI,
  MaddQ,
  Msub,
  MsubBc,
  MsubI,
  MsubQ,
  Max,
  MaxBc,
  MaxI,
  Mini,
  MiniBc,
  MiniI,
  Opmsub,
  Adda,
  AddaBc,
  AddaI,
  AddaQ,
  Suba,
  SubaBc,
  SubaI,
  SubaQ,
  Mula,
  MulaBc,
  MulaI,
  MulaQ,
  Madda,
  MaddaBc,
  MaddaI,
  MaddaQ,
  Msuba,
  MsubaBc,
  MsubaI,
  MsubaQ,
  Opmula,
  Abs,
  Clipw,
  Itof0,
  Itof4,
  Itof12,
  Itof15,
  Ftoi0,
  Ftoi4,
  Ftoi12,
  Ftoi15,
};

// ---------------------------------------------------------------------------
// Lower (ALU / Load-Store / Branch / FDIV / EFU / Flags / LOI) opcodes
// ---------------------------------------------------------------------------
enum class VuLowerOp : uint8_t {
  Invalid = 0,
  Nop,
  Loi,  // Upper I-bit set: lower word is raw 32-bit float immediate for I register
  // Vector move/rotate/transfer
  Move,
  Mr32,
  Mfir,
  Mtir,
  // Memory loads / stores (VU data memory, 16-byte quadword addressed)
  Lq,
  Lqi,
  Lqd,
  Sq,
  Sqi,
  Sqd,
  Ilw,
  Ilwr,
  Isw,
  Iswr,
  // Integer ALU
  Iadd,
  Isub,
  Iaddi,
  Iaddiu,
  Isubiu,
  Iand,
  Ior,
  // FDIV / Q register
  Div,
  Sqrt,
  Rsqrt,
  Waitq,
  // PRNG / R register
  Rnext,
  Rget,
  Rinit,
  Rxor,
  // Flag tests / sets
  Fceq,
  Fcset,
  Fcand,
  Fcor,
  Fcget,
  Fseq,
  Fsset,
  Fsand,
  Fsor,
  Fmeq,
  Fmand,
  Fmor,
  // Branches (1-packet delay slot)
  B,
  Bal,
  Jr,
  Jalr,
  Ibeq,
  Ibne,
  Ibltz,
  Ibgtz,
  Iblez,
  Ibgez,
  // VU1 / VIF / GIF / EFU
  Mfp,
  Xtop,
  Xitop,
  Xgkick,
  Waitp,
  Esadd,
  Ersadd,
  Eleng,
  Erleng,
  Eatanxy,
  Eatanxz,
  Esum,
  Esqrt,
  Ersqrt,
  Ercpr,
  Esin,
  Eatan,
  Eexp,
};

enum class VuBranchKind : uint8_t {
  None = 0,
  Unconditional,  // b, bal vi00
  Call,           // bal viN (N != 0)
  Return,         // jr vi15, or E-bit halt
  IndirectJump,   // jr viN (N != 15)
  IndirectCall,   // jalr
  Conditional,    // ibeq..ibgez
};

struct VuUpperInsn {
  VuUpperOp op = VuUpperOp::Invalid;
  uint8_t dest = 0;  // 4-bit xyzw mask (bit 3=x, 2=y, 1=z, 0=w)
  uint8_t fd = 0;
  uint8_t fs = 0;
  uint8_t ft = 0;
  uint8_t bc = 0;  // broadcast lane 0..3
  bool i_bit = false;
  bool e_bit = false;
  bool m_bit = false;
  bool d_bit = false;
  bool t_bit = false;
};

struct VuLowerInsn {
  VuLowerOp op = VuLowerOp::Invalid;
  uint8_t dest = 0;   // 4-bit xyzw mask
  uint8_t id = 0;     // integer rd
  uint8_t is = 0;     // integer/vector rs
  uint8_t it = 0;     // integer/vector rt
  uint8_t fsf = 0;    // source field 0..3 (bits 22:21)
  uint8_t ftf = 0;    // target field 0..3 (bits 24:23)
  int32_t simm = 0;   // signed 5-bit (iaddi) or 11-bit (lq/sq/ilw/isw/branch)
  uint32_t uimm = 0;  // unsigned 12-bit (fs*), 15-bit (iaddiu/isubiu), 24-bit (fc*)
  uint64_t target = 0;
  VuBranchKind branch_kind = VuBranchKind::None;
};

struct VuPacket {
  VuUpperInsn upper;
  VuLowerInsn lower;
  uint64_t addr = 0;
  bool has_delay_slot = false;
  VuBranchKind effective_branch = VuBranchKind::None;
  uint64_t effective_target = 0;
};

// Per-function contextual analysis state for VU0/VU1 (VI_BACKUP hazard + flag liveness + unit mask).
struct VuFnCtx {
  // Packet addr that writes viK via a VI_BACKUP-eligible op right before a branch at addr+8 testing viK.
  std::unordered_map<uint64_t, uint8_t> vi_backup_save;
  // Branch packet addr whose condition reads the stale (pre-cycle-T-1) value of viK.
  std::unordered_map<uint64_t, uint8_t> vi_backup_use;
  // Effective micro/data address wrap mask: 0x0FFF for VU0 (4 KiB), 0x3FFF for VU1 (16 KiB).
  uint32_t mem_mask = 0x3FFFu;
  // Whether any packet in this function reads/writes MAC or Status flags.
  bool uses_mac_flags = false;
  bool uses_status_flags = false;
  // Register-output kernel tracking: when a function halts via [E] with no memory store/XGKICK/call sink,
  // record terminal unconsumed VF lanes and VI registers so HLIL preserves the computed register outputs.
  bool has_sink = false;
  std::array<uint8_t, 32> halt_out_vf = {};
  uint16_t halt_out_vi = 0;
};

inline uint64_t vu_effective_mem_mask(uint64_t addr, const VuFnCtx* fn_ctx) {
  return fn_ctx ? static_cast<uint64_t>(fn_ctx->mem_mask) : vu_mem_mask(addr);
}

// Helpers shared across decode / disasm / lift / arch.
bool decode_vu_packet(uint32_t lower_word, uint32_t upper_word, uint64_t addr, VuPacket& out, uint64_t mem_mask = 0);

// Returns non-zero vi register index (1..15) if this lower op writes viK and triggers VI_BACKUP; 0 otherwise.
uint8_t vu_lower_vi_backup_reg(const VuLowerInsn& lower);

// Returns true if this lower op is an integer conditional branch testing viK.
bool vu_lower_branch_reads_vi(const VuLowerInsn& lower, uint8_t vi_reg_idx);

// Returns true if this upper op writes a VF register (and sets out_vf to 0..31).
bool vu_upper_writes_vf(const VuUpperInsn& upper, uint8_t& out_vf);

// Returns true if this lower op writes a VF register (and sets out_vf to 0..31).
bool vu_lower_writes_vf(const VuLowerInsn& lower, uint8_t& out_vf);

inline bool vu_lower_reads_mac(VuLowerOp op) {
  return op == VuLowerOp::Fmand || op == VuLowerOp::Fmor || op == VuLowerOp::Fmeq;
}

inline bool vu_lower_reads_status(VuLowerOp op) {
  return op == VuLowerOp::Fsand || op == VuLowerOp::Fsor || op == VuLowerOp::Fseq || op == VuLowerOp::Fsset;
}

// Compute 4-bit xyzw lane mask of `vf` read by an upper or lower instruction.
uint8_t vu_upper_read_vf_mask(const VuUpperInsn& upper, uint8_t vf);
uint8_t vu_lower_read_vf_mask(const VuLowerInsn& lower, uint8_t vf);
uint16_t vu_lower_read_vi_mask(const VuLowerInsn& lower);

void format_vu_packet(const VuPacket& pkt, const VuFnCtx* fn_ctx,
                      std::vector<BinaryNinja::InstructionTextToken>& tokens);

bool lift_vu_packet(const VuPacket& pkt, const VuFnCtx* fn_ctx, BinaryNinja::LowLevelILFunction& il);

bool lift_vu_packet_with_delay(const VuPacket& pkt, const VuPacket* delay_pkt, const VuFnCtx* fn_ctx,
                               BinaryNinja::LowLevelILFunction& il);

}  // namespace ps2psp::vu
