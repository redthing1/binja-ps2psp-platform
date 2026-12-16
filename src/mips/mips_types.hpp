#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "binaryninjaapi.h"

namespace ps2psp::mips {

enum class MipsProfile : uint8_t {
  R3000A,    // PS2 IOP: strict MIPS I LE, 32-bit, no FPU
  R5900,     // PS2 EE: 64-bit MIPS III subset + 128-bit MMI + single COP1 (facc) + VU0 COP2 macro
  Allegrex,  // PSP: MIPS32r2 subset + Allegrex scalar + single COP1 + 128-reg VFPU
};

constexpr size_t gpr_width(MipsProfile p) { return p == MipsProfile::R5900 ? 8 : 4; }
constexpr bool has_fpu(MipsProfile p) { return p != MipsProfile::R3000A; }
constexpr bool has_branch_likely(MipsProfile p) { return p != MipsProfile::R3000A; }
constexpr const char* arch_name_for_profile(MipsProfile p) {
  switch (p) {
    case MipsProfile::R3000A: return "ps2-iop";
    case MipsProfile::R5900: return "ps2-r5900";
    case MipsProfile::Allegrex: return "psp-allegrex";
  }
  return "";
}

enum Reg : uint32_t {
  REG_ZERO = 0,
  REG_AT = 1,
  REG_V0 = 2,
  REG_V1 = 3,
  REG_A0 = 4,
  REG_A1 = 5,
  REG_A2 = 6,
  REG_A3 = 7,
  REG_T0 = 8,
  REG_T1 = 9,
  REG_T2 = 10,
  REG_T3 = 11,
  REG_T4 = 12,
  REG_T5 = 13,
  REG_T6 = 14,
  REG_T7 = 15,
  REG_S0 = 16,
  REG_S1 = 17,
  REG_S2 = 18,
  REG_S3 = 19,
  REG_S4 = 20,
  REG_S5 = 21,
  REG_S6 = 22,
  REG_S7 = 23,
  REG_T8 = 24,
  REG_T9 = 25,
  REG_K0 = 26,
  REG_K1 = 27,
  REG_GP = 28,
  REG_SP = 29,
  REG_FP = 30,
  REG_RA = 31,

  REG_LO = 32,
  REG_HI = 33,
  REG_LO1 = 34,
  REG_HI1 = 35,
  REG_SA = 36,
  REG_SYSCALL_NUM = 37,
  REG_FACC = 38,

  REG_F0 = 40,
  REG_F31 = 71,
  REG_FCR0 = 72,
  REG_FCR31 = 73,

  // R5900 upper 64-bit halves for GPRs 1..31 (separate 8-byte full-width regs)
  REG_GPR_HI_BASE = 80,  // 80..110 => $at_hi..$ra_hi
  REG_GPR_HI_LAST = 110,

  // R5900 VU0 COP2 lane-split 4-byte full-width float regs: vf0.x..vf31.w
  REG_VF_BASE = 128,
  REG_VF_LAST = 255,
  REG_VACC_BASE = 256,  // vacc.x..vacc.w
  REG_VACC_LAST = 259,
  REG_VI_BASE = 260,  // vi0..vi15
  REG_VI_LAST = 275,
  REG_VSTATUS = 276,
  REG_VMAC = 277,
  REG_VCLIP = 278,
  REG_VR = 279,
  REG_V_I = 280,
  REG_VQ = 281,
  REG_VTPC = 282,
  REG_VCMSAR0 = 283,
  REG_VFBRST = 284,
  REG_VVPU_STAT = 285,
  REG_VCMSAR1 = 286,

  // PSP Allegrex VFPU: 128 physical 4-byte scalar float regs s000..s733
  REG_VFPU_BASE = 300,
  REG_VFPU_LAST = 427,
  // 16 VFPU control regs: spfx, tpfx, dpfx, cc, inf4, rsv5, rsv6, rev, rcx0..7
  REG_VFPU_CTRL_BASE = 428,
  REG_VFPU_CTRL_LAST = 443,
};

constexpr uint32_t gpr_hi(uint32_t gpr) { return REG_GPR_HI_BASE + (gpr - 1); }
constexpr uint32_t fpr_reg(uint32_t f) { return REG_F0 + f; }
constexpr uint32_t vf_lane(uint32_t vf, uint32_t lane) { return REG_VF_BASE + vf * 4 + lane; }
constexpr uint32_t vacc_lane(uint32_t lane) { return REG_VACC_BASE + lane; }
constexpr uint32_t vi_reg(uint32_t vi) { return REG_VI_BASE + vi; }
constexpr uint32_t vfpu_scalar(uint32_t mtx, uint32_t col, uint32_t row) {
  return REG_VFPU_BASE + (mtx & 7) * 16 + (col & 3) * 4 + (row & 3);
}
constexpr uint32_t vfpu_ctrl(uint32_t idx) { return REG_VFPU_CTRL_BASE + (idx & 15); }

enum Flag : uint32_t {
  FLAG_FCC0 = 0,
  FLAG_CP0_COND = 1,
  FLAG_CP2_COND = 2,
  FLAG_VFPU_CC0 = 3,
  FLAG_VFPU_CC1 = 4,
  FLAG_VFPU_CC2 = 5,
  FLAG_VFPU_CC3 = 6,
  FLAG_VFPU_CC4 = 7,
  FLAG_VFPU_CC5 = 8,
};

enum MipsIntrinsic : uint32_t {
  // General (pure, side-effect-free) intrinsics
  INTRIN_CLZ = 0,
  INTRIN_CLO,
  INTRIN_WSBH,
  INTRIN_WSBW,
  INTRIN_BITREV,
  INTRIN_FPU_ROUND_W_S,
  INTRIN_FPU_CEIL_W_S,
  INTRIN_FPU_FLOOR_W_S,
  INTRIN_FPU_MAX_S,
  INTRIN_FPU_MIN_S,

  // R5900 MMI pure SIMD intrinsics
  INTRIN_MMI_PLZCW,
  INTRIN_MMI_PADDB,
  INTRIN_MMI_PADDH,
  INTRIN_MMI_PADDW,
  INTRIN_MMI_PADDSB,
  INTRIN_MMI_PADDSH,
  INTRIN_MMI_PADDSW,
  INTRIN_MMI_PADDUB,
  INTRIN_MMI_PADDUH,
  INTRIN_MMI_PADDUW,
  INTRIN_MMI_PSUBB,
  INTRIN_MMI_PSUBH,
  INTRIN_MMI_PSUBW,
  INTRIN_MMI_PSUBSB,
  INTRIN_MMI_PSUBSH,
  INTRIN_MMI_PSUBSW,
  INTRIN_MMI_PSUBUB,
  INTRIN_MMI_PSUBUH,
  INTRIN_MMI_PSUBUW,
  INTRIN_MMI_PCGTB,
  INTRIN_MMI_PCGTH,
  INTRIN_MMI_PCGTW,
  INTRIN_MMI_PCEQB,
  INTRIN_MMI_PCEQH,
  INTRIN_MMI_PCEQW,
  INTRIN_MMI_PMAXH,
  INTRIN_MMI_PMAXW,
  INTRIN_MMI_PMINH,
  INTRIN_MMI_PMINW,
  INTRIN_MMI_PABSH,
  INTRIN_MMI_PABSW,
  INTRIN_MMI_PADSBH,
  INTRIN_MMI_PEXTLB,
  INTRIN_MMI_PEXTLH,
  INTRIN_MMI_PEXTLW,
  INTRIN_MMI_PEXTUB,
  INTRIN_MMI_PEXTUH,
  INTRIN_MMI_PEXTUW,
  INTRIN_MMI_PPACB,
  INTRIN_MMI_PPACH,
  INTRIN_MMI_PPACW,
  INTRIN_MMI_PEXT5,
  INTRIN_MMI_PPAC5,
  INTRIN_MMI_PINTH,
  INTRIN_MMI_PINTEH,
  INTRIN_MMI_PEXEH,
  INTRIN_MMI_PEXEW,
  INTRIN_MMI_PEXCH,
  INTRIN_MMI_PEXCW,
  INTRIN_MMI_PREVH,
  INTRIN_MMI_PROT3W,
  INTRIN_MMI_PCPYH,
  INTRIN_MMI_PSLLH,
  INTRIN_MMI_PSRLH,
  INTRIN_MMI_PSRAH,
  INTRIN_MMI_PSLLW,
  INTRIN_MMI_PSRLW,
  INTRIN_MMI_PSRAW,
  INTRIN_MMI_PSLLVW,
  INTRIN_MMI_PSRLVW,
  INTRIN_MMI_PSRAVW,
  INTRIN_MMI_QFSRV,
  INTRIN_MMI_PMULTW,
  INTRIN_MMI_PMULTUW,
  INTRIN_MMI_PMULTH,
  INTRIN_MMI_PMADDW,
  INTRIN_MMI_PMADDUW,
  INTRIN_MMI_PMADDH,
  INTRIN_MMI_PMSUBW,
  INTRIN_MMI_PMSUBH,
  INTRIN_MMI_PHMADH,
  INTRIN_MMI_PHMSBH,
  INTRIN_MMI_PDIVW,
  INTRIN_MMI_PDIVUW,
  INTRIN_MMI_PDIVBW,
  INTRIN_MMI_PMFHL,
  INTRIN_MMI_PMTHL,

  // R5900 VU0 COP2 pure intrinsics
  INTRIN_VU0_CLIPW,
  INTRIN_VU0_ITOF,
  INTRIN_VU0_FTOI,

  // PSP VFPU pure intrinsics
  INTRIN_VFPU_RCP,
  INTRIN_VFPU_RSQ,
  INTRIN_VFPU_SIN,
  INTRIN_VFPU_COS,
  INTRIN_VFPU_ASIN,
  INTRIN_VFPU_EXP2,
  INTRIN_VFPU_LOG2,
  INTRIN_VFPU_F2IN,
  INTRIN_VFPU_F2IZ,
  INTRIN_VFPU_F2IU,
  INTRIN_VFPU_F2ID,
  INTRIN_VFPU_I2F,
  INTRIN_VFPU_F2H,
  INTRIN_VFPU_H2F,
  INTRIN_VFPU_UC2I,
  INTRIN_VFPU_C2I,
  INTRIN_VFPU_US2I,
  INTRIN_VFPU_S2I,
  INTRIN_VFPU_I2UC,
  INTRIN_VFPU_I2C,
  INTRIN_VFPU_I2US,
  INTRIN_VFPU_I2S,
  INTRIN_VFPU_T4444,
  INTRIN_VFPU_T5551,
  INTRIN_VFPU_T5650,
  INTRIN_VFPU_SBN,
  INTRIN_VFPU_WBN,
  INTRIN_VFPU_SBZ,
  INTRIN_VFPU_LGB,
  INTRIN_VFPU_SGN,
  INTRIN_VFPU_SAT0,
  INTRIN_VFPU_SAT1,
  INTRIN_VFPU_APPLY_ST_PFX,
  INTRIN_VFPU_APPLY_D_PFX,

  // Memory / side-effecting (MemoryIntrinsicClass) intrinsics start here
  INTRIN_MEMORY_FIRST,
  INTRIN_MFC0 = INTRIN_MEMORY_FIRST,
  INTRIN_MTC0,
  INTRIN_CFC0,
  INTRIN_CTC0,
  INTRIN_MFDR,  // R5900 COP0 Debug/Perf read
  INTRIN_MTDR,  // R5900 COP0 Debug/Perf write
  INTRIN_EI,
  INTRIN_DI,
  INTRIN_MFIC,
  INTRIN_MTIC,
  INTRIN_HALT,
  INTRIN_WAIT,
  INTRIN_ERET,
  INTRIN_DERET,
  INTRIN_RFE,
  INTRIN_IACK,
  INTRIN_TLBR,
  INTRIN_TLBWI,
  INTRIN_TLBWR,
  INTRIN_TLBP,
  INTRIN_SYNC,
  INTRIN_SYNCI,
  INTRIN_CACHE,
  INTRIN_PREF,
  INTRIN_LL,
  INTRIN_SC,
  INTRIN_RDHWR,
  INTRIN_RDPGPR,
  INTRIN_WRPGPR,
  INTRIN_DIS_INT,
  INTRIN_ME2C,
  INTRIN_VU0_VCALLMS,
  INTRIN_VU0_VCALLMSR,
  INTRIN_VU0_VWAITQ,
  INTRIN_VU0_RNEXT,
  INTRIN_VU0_RGET,
  INTRIN_VU0_RINIT,
  INTRIN_VU0_RXOR,
  INTRIN_VFPU_RNDS,
  INTRIN_VFPU_RNDI,
  INTRIN_VFPU_RNDF1,
  INTRIN_VFPU_RNDF2,
  INTRIN_VFPU_FLUSH,
  INTRIN_VFPU_SYNC,
  INTRIN_VFPU_MFVC,
  INTRIN_VFPU_MTVC,
  INTRIN_COUNT,
};

enum class MipsOp : uint16_t {
  Invalid = 0,

  // Base MIPS I scalar ALU & shifts
  Nop,
  Sll, Srl, Sra, Sllv, Srlv, Srav,
  Rotr, Rotrv,
  Jr, Jalr,
  Movz, Movn,
  Syscall, Break,
  Sync, Synci,
  Mfhi, Mthi, Mflo, Mtlo,
  Mfsa, Mtsa, Mtsab, Mtsah,
  Mult, Multu, Div, Divu,
  Add, Addu, Sub, Subu,
  And, Or, Xor, Nor,
  Slt, Sltu,
  Addi, Addiu, Slti, Sltiu,
  Andi, Ori, Xori, Lui,

  // MIPS III 64-bit scalar (R5900)
  Dadd, Daddu, Daddi, Daddiu, Dsub, Dsubu,
  Dsll, Dsrl, Dsra, Dsll32, Dsrl32, Dsra32,
  Dsllv, Dsrlv, Dsrav,

  // Allegrex scalar extensions
  Clz, Clo,
  Madd, Maddu, Msub, Msubu,
  Max, Min,
  Halt, Mfic, Mtic,
  Ext, Ins,
  Wsbh, Wsbw, Seb, Seh, Bitrev,
  Rdhwr,

  // Branches & jumps
  J, Jal,
  Beq, Bne, Blez, Bgtz,
  Bltz, Bgez, Bltzal, Bgezal,
  Beql, Bnel, Blezl, Bgtzl,
  Bltzl, Bgezl, Bltzall, Bgezall,

  // Traps (MIPS II/III/32, not R3000A)
  Tge, Tgeu, Tlt, Tltu, Teq, Tne,
  Tgei, Tgeiu, Tlti, Tltiu, Teqi, Tnei,

  // Loads & stores
  Lb, Lbu, Lh, Lhu, Lw, Lwu, Lwl, Lwr,
  Ld, Ldl, Ldr,
  Lq, Sq,
  Sb, Sh, Sw, Swl, Swr,
  Sd, Sdl, Sdr,
  Ll, Sc,
  Cache, Pref,

  // COP0
  Mfc0, Mtc0, Cfc0, Ctc0,
  Mfdr, Mtdr,  // R5900 debug/perf regs (rd=24,25)
  Bc0f, Bc0t, Bc0fl, Bc0tl,
  Tlbr, Tlbwi, Tlbwr, Tlbp,
  Eret, Deret, Rfe, Wait, Ei, Di, Iack,
  Rdpgpr, Wrpgpr, Me2c,

  // COP1 (single-precision FPU)
  Lwc1, Swc1,
  Mfc1, Mtc1, Cfc1, Ctc1,
  Bc1f, Bc1t, Bc1fl, Bc1tl,
  AddS, SubS, MulS, DivS, SqrtS, AbsS, MovS, NegS,
  RsqrtS, AddaS, SubaS, MulaS, MaddS, MsubS, MaddaS, MsubaS, MaxS, MinS,
  RoundWS, TruncWS, CeilWS, FloorWS, CvtWS, CvtSW,
  CmpS,  // C.<cond>.S (cond stored in insn.cond)
  DisInt,

  // R5900 MMI (Phase 2)
  MmiMadd, MmiMaddu, MmiMadd1, MmiMaddu1,
  MmiMult1, MmiMultu1, MmiDiv1, MmiDivu1,
  MmiMfhi1, MmiMthi1, MmiMflo1, MmiMtlo1,
  Plzcw, Pmfhl, Pmthl,
  Psllh, Psrlh, Psrah, Psllw, Psrlw, Psraw,
  Paddw, Psubw, Pcgtw, Pmaxw, Paddh, Psubh, Pcgth, Pmaxh, Paddb, Psubb, Pcgtb,
  Paddsw, Psubsw, Pextlw, Ppacw, Paddsh, Psubsh, Pextlh, Ppach, Paddsb, Psubsb, Pextlb, Ppacb,
  Pext5, Ppac5,
  Pabsw, Pceqw, Pminw, Padsbh, Pabsh, Pceqh, Pminh, Pceqb,
  Padduw, Psubuw, Pextuw, Padduh, Psubuh, Pextuh, Paddub, Psubub, Pextub, Qfsrv,
  Pmaddw, Psllvw, Psrlvw, Pmsubw, Pmfhi, Pmflo, Pinth, Pmultw, Pdivw, Pcpyld,
  Pmaddh, Phmadh, Pand, Pxor, Pmsubh, Phmsbh, Pexeh, Prevh, Pmulth, Pdivbw, Pexew, Prot3w,
  Pmadduw, Psravw, Pmthi, Pmtlo, Pinteh, Pmultuw, Pdivuw, Pcpyud, Por, Pnor, Pexch, Pcpyh, Pexcw,

  // R5900 VU0 COP2 Macro (Phase 2)
  Lqc2, Sqc2,
  Qmfc2, Qmtc2, Cfc2, Ctc2,
  Bc2f, Bc2t, Bc2fl, Bc2tl,
  Vcallms, Vcallmsr,
  Vadd, VaddBc, Vaddq, Vaddi,
  Vsub, VsubBc, Vsubq, Vsubi,
  Vmul, VmulBc, Vmulq, Vmuli,
  Vmadd, VmaddBc, Vmaddq, Vmaddi,
  Vmsub, VmsubBc, Vmsubq, Vmsubi,
  Vmax, VmaxBc, Vmaxi,
  Vmini, VminiBc, Vminii,
  Vopmsub, Vopmula,
  Vadda, VaddaBc, Vaddaq, Vaddai,
  Vsuba, VsubaBc, Vsubaq, Vsubai,
  Vmula, VmulaBc, Vmulaq, Vmulai,
  Vmadda, VmaddaBc, Vmaddaq, Vmaddai,
  Vmsuba, VmsubaBc, Vmsubaq, Vmsubai,
  Vitof0, Vitof4, Vitof12, Vitof15,
  Vftoi0, Vftoi4, Vftoi12, Vftoi15,
  Vabs, Vclipw, Vnop,
  Vmove, Vmr32, Vlqi, Vsqi, Vlqd, Vsqd,
  Vdiv, Vsqrt, Vrsqrt, Vwaitq,
  Vmtir, Vmfir, Vilwr, Viswr,
  Viadd, Visub, Viaddi, Viand, Vior,
  Vrnext, Vrget, Vrinit, Vrxor,

  // PSP Allegrex VFPU (Phase 3)
  VfpuOp,  // Detailed VFPU sub-opcode decoded in vfpu_decode.cpp
};

enum class BranchKind : uint8_t {
  None = 0,
  Unconditional,
  Conditional,
  Call,
  ConditionalCall,
  IndirectJump,
  IndirectCall,
  Return,
  Syscall,
  Trap,
};

struct MipsInsn {
  MipsOp op = MipsOp::Invalid;
  uint32_t word = 0;
  uint8_t rs = 0;
  uint8_t rt = 0;
  uint8_t rd = 0;
  uint8_t sa = 0;
  uint8_t sel = 0;       // COP0 sel / pmfhl fmt / broadcast lane (0=x,1=y,2=z,3=w)
  uint8_t dest_mask = 0; // VU0 COP2 x=8,y=4,z=2,w=1
  uint8_t fsf = 0;       // VU0 field selector 0..3
  uint8_t ftf = 0;
  uint8_t cond = 0;      // COP1 compare cond / VFPU cc
  bool interlock = false;
  bool branch_likely = false;
  bool has_delay_slot = false;
  BranchKind branch_kind = BranchKind::None;
  int32_t simm = 0;
  uint32_t uimm = 0;
  uint64_t target = 0;
};

bool decode_mips(MipsProfile profile, uint32_t word, uint64_t addr, MipsInsn& out);

// Phase 2/3 extension hooks (implemented in mips_r5900_cop.cpp and vfpu_decode.cpp)
bool decode_r5900_mmi(uint32_t word, uint64_t addr, MipsInsn& out);
bool decode_r5900_cop2(uint32_t word, uint64_t addr, MipsInsn& out);
bool decode_allegrex_vfpu(uint32_t word, uint64_t addr, MipsInsn& out);

const char* gpr_name(uint32_t reg);
const char* cop0_reg_name(MipsProfile profile, uint32_t reg);

}  // namespace ps2psp::mips
