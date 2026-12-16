#include "mips/mips_types.hpp"
#include "mips/vfpu_types.hpp"
#include "util.hpp"

namespace ps2psp::mips {

namespace {

constexpr uint64_t branch_target(uint64_t addr, int32_t simm) {
  return static_cast<uint64_t>(static_cast<int64_t>(addr) + 4 + (static_cast<int64_t>(simm) << 2));
}

constexpr uint64_t jump_target(uint64_t addr, uint32_t word) {
  return ((addr + 4) & 0xF0000000ULL) | (static_cast<uint64_t>(word & 0x03FFFFFFu) << 2);
}

bool decode_special(MipsProfile profile, uint32_t word, MipsInsn& out) {
  const uint8_t rs = out.rs;
  const uint8_t rd = out.rd;
  const uint8_t sa = out.sa;
  const uint8_t fn = word & 0x3Fu;

  switch (fn) {
    case 0x00:
      out.op = (word == 0) ? MipsOp::Nop : MipsOp::Sll;
      return true;
    case 0x02:
      if (profile == MipsProfile::Allegrex && (rs & 1u)) {
        out.op = MipsOp::Rotr;
      } else {
        out.op = MipsOp::Srl;
      }
      return true;
    case 0x03:
      out.op = MipsOp::Sra;
      return true;
    case 0x04:
      out.op = MipsOp::Sllv;
      return true;
    case 0x06:
      if (profile == MipsProfile::Allegrex && (sa & 1u)) {
        out.op = MipsOp::Rotrv;
      } else {
        out.op = MipsOp::Srlv;
      }
      return true;
    case 0x07:
      out.op = MipsOp::Srav;
      return true;
    case 0x08:
      out.op = MipsOp::Jr;
      out.has_delay_slot = true;
      out.branch_kind = (rs == REG_RA) ? BranchKind::Return : BranchKind::IndirectJump;
      return true;
    case 0x09:
      out.op = MipsOp::Jalr;
      out.has_delay_slot = true;
      if (rd == REG_ZERO) {
        out.branch_kind = (rs == REG_RA) ? BranchKind::Return : BranchKind::IndirectJump;
      } else {
        out.branch_kind = BranchKind::IndirectCall;
      }
      return true;
    case 0x0A:
      if (profile == MipsProfile::R3000A) return false;
      out.op = MipsOp::Movz;
      return true;
    case 0x0B:
      if (profile == MipsProfile::R3000A) return false;
      out.op = MipsOp::Movn;
      return true;
    case 0x0C:
      out.op = MipsOp::Syscall;
      out.uimm = (word >> 6) & 0xFFFFFu;
      out.branch_kind = BranchKind::Syscall;
      return true;
    case 0x0D:
      out.op = MipsOp::Break;
      out.uimm = (word >> 6) & 0xFFFFFu;
      out.branch_kind = BranchKind::Trap;
      return true;
    case 0x0F:
      if (profile == MipsProfile::R3000A) return false;
      out.op = MipsOp::Sync;
      return true;
    case 0x10:
      out.op = MipsOp::Mfhi;
      return true;
    case 0x11:
      out.op = MipsOp::Mthi;
      return true;
    case 0x12:
      out.op = MipsOp::Mflo;
      return true;
    case 0x13:
      out.op = MipsOp::Mtlo;
      return true;
    case 0x14:
      if (profile != MipsProfile::R5900) return false;
      out.op = MipsOp::Dsllv;
      return true;
    case 0x16:
      if (profile == MipsProfile::R5900) {
        out.op = MipsOp::Dsrlv;
        return true;
      }
      if (profile == MipsProfile::Allegrex) {
        out.op = MipsOp::Clz;
        return true;
      }
      return false;
    case 0x17:
      if (profile == MipsProfile::R5900) {
        out.op = MipsOp::Dsrav;
        return true;
      }
      if (profile == MipsProfile::Allegrex) {
        out.op = MipsOp::Clo;
        return true;
      }
      return false;
    case 0x18:
      if (profile != MipsProfile::R5900 && rd != 0) return false;
      out.op = MipsOp::Mult;
      return true;
    case 0x19:
      if (profile != MipsProfile::R5900 && rd != 0) return false;
      out.op = MipsOp::Multu;
      return true;
    case 0x1A:
      out.op = MipsOp::Div;
      return true;
    case 0x1B:
      out.op = MipsOp::Divu;
      return true;
    case 0x1C:
      if (profile != MipsProfile::Allegrex) return false;
      out.op = MipsOp::Madd;
      return true;
    case 0x1D:
      if (profile != MipsProfile::Allegrex) return false;
      out.op = MipsOp::Maddu;
      return true;
    case 0x20:
      out.op = MipsOp::Add;
      return true;
    case 0x21:
      out.op = MipsOp::Addu;
      return true;
    case 0x22:
      out.op = MipsOp::Sub;
      return true;
    case 0x23:
      out.op = MipsOp::Subu;
      return true;
    case 0x24:
      out.op = MipsOp::And;
      return true;
    case 0x25:
      out.op = MipsOp::Or;
      return true;
    case 0x26:
      out.op = MipsOp::Xor;
      return true;
    case 0x27:
      out.op = MipsOp::Nor;
      return true;
    case 0x28:
      if (profile != MipsProfile::R5900) return false;
      out.op = MipsOp::Mfsa;
      return true;
    case 0x29:
      if (profile != MipsProfile::R5900) return false;
      out.op = MipsOp::Mtsa;
      return true;
    case 0x2A:
      out.op = MipsOp::Slt;
      return true;
    case 0x2B:
      out.op = MipsOp::Sltu;
      return true;
    case 0x2C:
      if (profile == MipsProfile::R5900) {
        out.op = MipsOp::Dadd;
        return true;
      }
      if (profile == MipsProfile::Allegrex) {
        out.op = MipsOp::Max;
        return true;
      }
      return false;
    case 0x2D:
      if (profile == MipsProfile::R5900) {
        out.op = MipsOp::Daddu;
        return true;
      }
      if (profile == MipsProfile::Allegrex) {
        out.op = MipsOp::Min;
        return true;
      }
      return false;
    case 0x2E:
      if (profile == MipsProfile::R5900) {
        out.op = MipsOp::Dsub;
        return true;
      }
      if (profile == MipsProfile::Allegrex) {
        out.op = MipsOp::Msub;
        return true;
      }
      return false;
    case 0x2F:
      if (profile == MipsProfile::R5900) {
        out.op = MipsOp::Dsubu;
        return true;
      }
      if (profile == MipsProfile::Allegrex) {
        out.op = MipsOp::Msubu;
        return true;
      }
      return false;
    case 0x30:
      if (profile == MipsProfile::R3000A) return false;
      out.op = MipsOp::Tge;
      out.uimm = (word >> 6) & 0x3FFu;
      return true;
    case 0x31:
      if (profile == MipsProfile::R3000A) return false;
      out.op = MipsOp::Tgeu;
      out.uimm = (word >> 6) & 0x3FFu;
      return true;
    case 0x32:
      if (profile == MipsProfile::R3000A) return false;
      out.op = MipsOp::Tlt;
      out.uimm = (word >> 6) & 0x3FFu;
      return true;
    case 0x33:
      if (profile == MipsProfile::R3000A) return false;
      out.op = MipsOp::Tltu;
      out.uimm = (word >> 6) & 0x3FFu;
      return true;
    case 0x34:
      if (profile == MipsProfile::R3000A) return false;
      out.op = MipsOp::Teq;
      out.uimm = (word >> 6) & 0x3FFu;
      return true;
    case 0x36:
      if (profile == MipsProfile::R3000A) return false;
      out.op = MipsOp::Tne;
      out.uimm = (word >> 6) & 0x3FFu;
      return true;
    case 0x38:
      if (profile != MipsProfile::R5900) return false;
      out.op = MipsOp::Dsll;
      return true;
    case 0x3A:
      if (profile != MipsProfile::R5900) return false;
      out.op = MipsOp::Dsrl;
      return true;
    case 0x3B:
      if (profile != MipsProfile::R5900) return false;
      out.op = MipsOp::Dsra;
      return true;
    case 0x3C:
      if (profile != MipsProfile::R5900) return false;
      out.op = MipsOp::Dsll32;
      return true;
    case 0x3E:
      if (profile != MipsProfile::R5900) return false;
      out.op = MipsOp::Dsrl32;
      return true;
    case 0x3F:
      if (profile != MipsProfile::R5900) return false;
      out.op = MipsOp::Dsra32;
      return true;
    default:
      return false;
  }
}

bool decode_regimm(MipsProfile profile, uint64_t addr, MipsInsn& out) {
  const uint8_t rt = out.rt;
  switch (rt) {
    case 0x00:
      out.op = MipsOp::Bltz;
      out.has_delay_slot = true;
      out.branch_kind = BranchKind::Conditional;
      out.target = branch_target(addr, out.simm);
      return true;
    case 0x01:
      out.op = MipsOp::Bgez;
      out.has_delay_slot = true;
      out.branch_kind = (out.rs == REG_ZERO) ? BranchKind::Unconditional : BranchKind::Conditional;
      out.target = branch_target(addr, out.simm);
      return true;
    case 0x02:
      if (!has_branch_likely(profile)) return false;
      out.op = MipsOp::Bltzl;
      out.has_delay_slot = true;
      out.branch_likely = true;
      out.branch_kind = BranchKind::Conditional;
      out.target = branch_target(addr, out.simm);
      return true;
    case 0x03:
      if (!has_branch_likely(profile)) return false;
      out.op = MipsOp::Bgezl;
      out.has_delay_slot = true;
      out.branch_likely = true;
      out.branch_kind = (out.rs == REG_ZERO) ? BranchKind::Unconditional : BranchKind::Conditional;
      out.target = branch_target(addr, out.simm);
      return true;
    case 0x08:
      if (profile == MipsProfile::R3000A) return false;
      out.op = MipsOp::Tgei;
      return true;
    case 0x09:
      if (profile == MipsProfile::R3000A) return false;
      out.op = MipsOp::Tgeiu;
      return true;
    case 0x0A:
      if (profile == MipsProfile::R3000A) return false;
      out.op = MipsOp::Tlti;
      return true;
    case 0x0B:
      if (profile == MipsProfile::R3000A) return false;
      out.op = MipsOp::Tltiu;
      return true;
    case 0x0C:
      if (profile == MipsProfile::R3000A) return false;
      out.op = MipsOp::Teqi;
      return true;
    case 0x0E:
      if (profile == MipsProfile::R3000A) return false;
      out.op = MipsOp::Tnei;
      return true;
    case 0x10:
      out.op = MipsOp::Bltzal;
      out.has_delay_slot = true;
      out.branch_kind = BranchKind::ConditionalCall;
      out.target = branch_target(addr, out.simm);
      return true;
    case 0x11:
      out.op = MipsOp::Bgezal;
      out.has_delay_slot = true;
      out.branch_kind = (out.rs == REG_ZERO) ? BranchKind::Call : BranchKind::ConditionalCall;
      out.target = branch_target(addr, out.simm);
      return true;
    case 0x12:
      if (!has_branch_likely(profile)) return false;
      out.op = MipsOp::Bltzall;
      out.has_delay_slot = true;
      out.branch_likely = true;
      out.branch_kind = BranchKind::ConditionalCall;
      out.target = branch_target(addr, out.simm);
      return true;
    case 0x13:
      if (!has_branch_likely(profile)) return false;
      out.op = MipsOp::Bgezall;
      out.has_delay_slot = true;
      out.branch_likely = true;
      out.branch_kind = (out.rs == REG_ZERO) ? BranchKind::Call : BranchKind::ConditionalCall;
      out.target = branch_target(addr, out.simm);
      return true;
    case 0x18:
      if (profile != MipsProfile::R5900) return false;
      out.op = MipsOp::Mtsab;
      return true;
    case 0x19:
      if (profile != MipsProfile::R5900) return false;
      out.op = MipsOp::Mtsah;
      return true;
    case 0x1F:
      if (profile != MipsProfile::Allegrex) return false;
      out.op = MipsOp::Synci;
      return true;
    default:
      return false;
  }
}

bool decode_cop0(MipsProfile profile, uint32_t word, uint64_t addr, MipsInsn& out) {
  const uint8_t rs = out.rs;
  const uint8_t rt = out.rt;
  const uint8_t rd = out.rd;
  const uint8_t fn = word & 0x3Fu;
  out.sel = word & 0x7u;

  if (rs & 0x10u) {
    // CO=1 COP0 functions
    switch (fn) {
      case 0x01:
        out.op = MipsOp::Tlbr;
        return true;
      case 0x02:
        out.op = MipsOp::Tlbwi;
        return true;
      case 0x06:
        out.op = MipsOp::Tlbwr;
        return true;
      case 0x08:
        out.op = MipsOp::Tlbp;
        return true;
      case 0x10:
        out.op = MipsOp::Rfe;
        return profile == MipsProfile::R3000A;
      case 0x18:
        out.op = MipsOp::Eret;
        return profile != MipsProfile::R3000A;
      case 0x19:
        out.op = MipsOp::Iack;
        return profile == MipsProfile::Allegrex;
      case 0x1F:
        out.op = MipsOp::Deret;
        return profile == MipsProfile::Allegrex;
      case 0x20:
        out.op = MipsOp::Wait;
        return profile == MipsProfile::Allegrex;
      case 0x38:
        out.op = MipsOp::Ei;
        return profile == MipsProfile::R5900;
      case 0x39:
        out.op = MipsOp::Di;
        return profile == MipsProfile::R5900;
      default:
        return false;
    }
  }

  switch (rs) {
    case 0x00:
      if (profile == MipsProfile::R5900 && (rd == 24 || rd == 25)) {
        if ((word & 0x7F8u) != 0) return false;
        const uint8_t s = static_cast<uint8_t>(word & 0x7u);
        if (rd == 24 && s == 1) return false;
        if (rd == 25 && s != 0 && s != 1 && s != 3) return false;
        out.op = MipsOp::Mfdr;
        out.sel = s;
        return true;
      }
      out.op = MipsOp::Mfc0;
      return true;
    case 0x02:
      if (profile != MipsProfile::Allegrex) return false;
      out.op = MipsOp::Cfc0;
      return true;
    case 0x04:
      if (profile == MipsProfile::R5900 && (rd == 24 || rd == 25)) {
        if ((word & 0x7F8u) != 0) return false;
        const uint8_t s = static_cast<uint8_t>(word & 0x7u);
        if (rd == 24 && s == 1) return false;
        if (rd == 25 && s != 0 && s != 1 && s != 3) return false;
        out.op = MipsOp::Mtdr;
        out.sel = s;
        return true;
      }
      out.op = MipsOp::Mtc0;
      return true;
    case 0x06:
      if (profile != MipsProfile::Allegrex) return false;
      out.op = MipsOp::Ctc0;
      return true;
    case 0x08:
      if (profile == MipsProfile::Allegrex) return false;
      out.has_delay_slot = true;
      out.branch_kind = BranchKind::Conditional;
      out.target = branch_target(addr, out.simm);
      switch (rt) {
        case 0:
          out.op = MipsOp::Bc0f;
          return true;
        case 1:
          out.op = MipsOp::Bc0t;
          return true;
        case 2:
          if (!has_branch_likely(profile)) return false;
          out.op = MipsOp::Bc0fl;
          out.branch_likely = true;
          return true;
        case 3:
          if (!has_branch_likely(profile)) return false;
          out.op = MipsOp::Bc0tl;
          out.branch_likely = true;
          return true;
        default:
          return false;
      }
    case 0x0A:
      if (profile != MipsProfile::Allegrex) return false;
      out.op = MipsOp::Rdpgpr;
      return true;
    case 0x0B:
      if (profile != MipsProfile::Allegrex) return false;
      if (rd != 12 || (word & 0x1Fu) != 0) return false;
      out.op = (word & 0x20u) ? MipsOp::Ei : MipsOp::Di;
      return true;
    case 0x0E:
      if (profile != MipsProfile::Allegrex) return false;
      out.op = MipsOp::Wrpgpr;
      return true;
    default:
      return false;
  }
}

bool decode_cop1(MipsProfile profile, uint32_t word, uint64_t addr, MipsInsn& out) {
  if (!has_fpu(profile)) return false;
  const uint8_t fmt = out.rs;
  const uint8_t rt = out.rt;
  const uint8_t fn = word & 0x3Fu;

  switch (fmt) {
    case 0x00:
      out.op = MipsOp::Mfc1;
      return true;
    case 0x02:
      out.op = MipsOp::Cfc1;
      return true;
    case 0x04:
      out.op = MipsOp::Mtc1;
      return true;
    case 0x06:
      out.op = MipsOp::Ctc1;
      return true;
    case 0x08: {
      // Single condition bit cc=0 on both R5900 and Allegrex.
      if ((rt >> 2) != 0) return false;
      out.has_delay_slot = true;
      out.branch_kind = BranchKind::Conditional;
      out.target = branch_target(addr, out.simm);
      switch (rt & 3u) {
        case 0:
          out.op = MipsOp::Bc1f;
          return true;
        case 1:
          out.op = MipsOp::Bc1t;
          return true;
        case 2:
          out.op = MipsOp::Bc1fl;
          out.branch_likely = true;
          return true;
        case 3:
          out.op = MipsOp::Bc1tl;
          out.branch_likely = true;
          return true;
      }
      return false;
    }
    case 0x10:  // Single-precision (.S)
      switch (fn) {
        case 0x00:
          out.op = MipsOp::AddS;
          return true;
        case 0x01:
          out.op = MipsOp::SubS;
          return true;
        case 0x02:
          out.op = MipsOp::MulS;
          return true;
        case 0x03:
          out.op = MipsOp::DivS;
          return true;
        case 0x04:
          out.op = MipsOp::SqrtS;
          return true;
        case 0x05:
          out.op = MipsOp::AbsS;
          return true;
        case 0x06:
          out.op = MipsOp::MovS;
          return true;
        case 0x07:
          out.op = MipsOp::NegS;
          return true;
        case 0x0C:
          out.op = MipsOp::RoundWS;
          return profile == MipsProfile::Allegrex;
        case 0x0D:
          out.op = MipsOp::TruncWS;
          return profile == MipsProfile::Allegrex;
        case 0x0E:
          out.op = MipsOp::CeilWS;
          return profile == MipsProfile::Allegrex;
        case 0x0F:
          out.op = MipsOp::FloorWS;
          return profile == MipsProfile::Allegrex;
        case 0x16:
          out.op = MipsOp::RsqrtS;
          return profile == MipsProfile::R5900;
        case 0x18:
          out.op = MipsOp::AddaS;
          return profile == MipsProfile::R5900;
        case 0x19:
          out.op = MipsOp::SubaS;
          return profile == MipsProfile::R5900;
        case 0x1A:
          out.op = MipsOp::MulaS;
          return profile == MipsProfile::R5900;
        case 0x1C:
          out.op = MipsOp::MaddS;
          return profile == MipsProfile::R5900;
        case 0x1D:
          out.op = MipsOp::MsubS;
          return profile == MipsProfile::R5900;
        case 0x1E:
          out.op = MipsOp::MaddaS;
          return profile == MipsProfile::R5900;
        case 0x1F:
          out.op = MipsOp::MsubaS;
          return profile == MipsProfile::R5900;
        case 0x24:
          out.op = MipsOp::CvtWS;
          return true;
        case 0x26:
          out.op = MipsOp::DisInt;
          return profile == MipsProfile::Allegrex;
        case 0x28:
          out.op = MipsOp::MaxS;
          return profile == MipsProfile::R5900;
        case 0x29:
          out.op = MipsOp::MinS;
          return profile == MipsProfile::R5900;
        default:
          if (fn >= 0x30 && fn <= 0x3F) {
            if (profile == MipsProfile::R5900) {
              if (fn != 0x30 && fn != 0x32 && fn != 0x34 && fn != 0x36) return false;
            }
            out.op = MipsOp::CmpS;
            out.cond = fn & 0xFu;
            return true;
          }
          return false;
      }
    case 0x14:  // Word (.W)
      if (fn == 0x20) {
        out.op = MipsOp::CvtSW;
        return true;
      }
      return false;
    default:
      return false;
  }
}

bool decode_allegrex_special2(uint32_t word, MipsInsn& out) {
  const uint8_t fn = word & 0x3Fu;
  switch (fn) {
    case 0x00:
      if (word != 0x70000000u) return false;
      out.op = MipsOp::Halt;
      return true;
    case 0x24:
      out.op = MipsOp::Mfic;
      return true;
    case 0x26:
      out.op = MipsOp::Mtic;
      return true;
    case 0x3F:
      out.op = MipsOp::Break;
      out.uimm = (word >> 6) & 0xFFFFFu;
      out.branch_kind = BranchKind::Trap;
      return true;
    default:
      return false;
  }
}

bool decode_allegrex_special3(uint32_t word, MipsInsn& out) {
  const uint8_t fn = word & 0x3Fu;
  switch (fn) {
    case 0x00:
      // ext rt, rs, pos(sa), size(rd+1)
      out.op = MipsOp::Ext;
      return true;
    case 0x04:
      // ins rt, rs, pos(sa), size(rd-sa+1)
      if (out.rd < out.sa) return false;
      out.op = MipsOp::Ins;
      return true;
    case 0x18:
      // Hardware NOP on Allegrex (verified in PPSSPP cpu/cpu_alu/allegrex_encodings)
      out.op = MipsOp::Nop;
      return true;
    case 0x20: {
      // ALLEGREX0: hardware inspects bits [10:6] = sa
      const uint8_t sa = out.sa;
      if ((sa & 0x10u) == 0) {
        out.op = (sa & 1u) ? MipsOp::Wsbw : MipsOp::Wsbh;
      } else if (sa & 0x04u) {
        out.op = MipsOp::Bitrev;
      } else if (sa & 0x08u) {
        out.op = MipsOp::Seh;
      } else {
        out.op = MipsOp::Seb;
      }
      return true;
    }
    case 0x3B:
      out.op = MipsOp::Rdhwr;
      return true;
    default:
      return false;
  }
}

}  // namespace

bool decode_mips(MipsProfile profile, uint32_t word, uint64_t addr, MipsInsn& out) {
  out = MipsInsn{};
  out.word = word;
  const uint8_t op = static_cast<uint8_t>(word >> 26);
  out.rs = static_cast<uint8_t>((word >> 21) & 0x1Fu);
  out.rt = static_cast<uint8_t>((word >> 16) & 0x1Fu);
  out.rd = static_cast<uint8_t>((word >> 11) & 0x1Fu);
  out.sa = static_cast<uint8_t>((word >> 6) & 0x1Fu);
  out.simm = sext16(word);
  out.uimm = word & 0xFFFFu;

  switch (op) {
    case 0x00:
      return decode_special(profile, word, out);
    case 0x01:
      return decode_regimm(profile, addr, out);
    case 0x02:
      out.op = MipsOp::J;
      out.has_delay_slot = true;
      out.branch_kind = BranchKind::Unconditional;
      out.target = jump_target(addr, word);
      return true;
    case 0x03:
      out.op = MipsOp::Jal;
      out.has_delay_slot = true;
      out.branch_kind = BranchKind::Call;
      out.target = jump_target(addr, word);
      return true;
    case 0x04:
      out.op = MipsOp::Beq;
      out.has_delay_slot = true;
      out.branch_kind = (out.rs == out.rt) ? BranchKind::Unconditional : BranchKind::Conditional;
      out.target = branch_target(addr, out.simm);
      return true;
    case 0x05:
      out.op = MipsOp::Bne;
      out.has_delay_slot = true;
      out.branch_kind = BranchKind::Conditional;
      out.target = branch_target(addr, out.simm);
      return true;
    case 0x06:
      out.op = MipsOp::Blez;
      out.has_delay_slot = true;
      out.branch_kind = (out.rs == REG_ZERO) ? BranchKind::Unconditional : BranchKind::Conditional;
      out.target = branch_target(addr, out.simm);
      return true;
    case 0x07:
      out.op = MipsOp::Bgtz;
      out.has_delay_slot = true;
      out.branch_kind = BranchKind::Conditional;
      out.target = branch_target(addr, out.simm);
      return true;
    case 0x08:
      out.op = MipsOp::Addi;
      return true;
    case 0x09:
      out.op = MipsOp::Addiu;
      return true;
    case 0x0A:
      out.op = MipsOp::Slti;
      return true;
    case 0x0B:
      out.op = MipsOp::Sltiu;
      return true;
    case 0x0C:
      out.op = MipsOp::Andi;
      return true;
    case 0x0D:
      out.op = MipsOp::Ori;
      return true;
    case 0x0E:
      out.op = MipsOp::Xori;
      return true;
    case 0x0F:
      out.op = MipsOp::Lui;
      return true;
    case 0x10:
      return decode_cop0(profile, word, addr, out);
    case 0x11:
      return decode_cop1(profile, word, addr, out);
    case 0x12:
      if (profile == MipsProfile::R5900) return decode_r5900_cop2(word, addr, out);
      if (profile == MipsProfile::Allegrex) return decode_allegrex_vfpu(word, addr, out);
      return false;
    case 0x14:
      if (!has_branch_likely(profile)) return false;
      out.op = MipsOp::Beql;
      out.has_delay_slot = true;
      out.branch_likely = true;
      out.branch_kind = (out.rs == out.rt) ? BranchKind::Unconditional : BranchKind::Conditional;
      out.target = branch_target(addr, out.simm);
      return true;
    case 0x15:
      if (!has_branch_likely(profile)) return false;
      out.op = MipsOp::Bnel;
      out.has_delay_slot = true;
      out.branch_likely = true;
      out.branch_kind = BranchKind::Conditional;
      out.target = branch_target(addr, out.simm);
      return true;
    case 0x16:
      if (!has_branch_likely(profile)) return false;
      out.op = MipsOp::Blezl;
      out.has_delay_slot = true;
      out.branch_likely = true;
      out.branch_kind = (out.rs == REG_ZERO) ? BranchKind::Unconditional : BranchKind::Conditional;
      out.target = branch_target(addr, out.simm);
      return true;
    case 0x17:
      if (!has_branch_likely(profile)) return false;
      out.op = MipsOp::Bgtzl;
      out.has_delay_slot = true;
      out.branch_likely = true;
      out.branch_kind = BranchKind::Conditional;
      out.target = branch_target(addr, out.simm);
      return true;
    case 0x18:
      if (profile == MipsProfile::R5900) {
        out.op = MipsOp::Daddi;
        return true;
      }
      if (profile == MipsProfile::Allegrex) return decode_allegrex_vfpu(word, addr, out);
      return false;
    case 0x19:
      if (profile == MipsProfile::R5900) {
        out.op = MipsOp::Daddiu;
        return true;
      }
      if (profile == MipsProfile::Allegrex) return decode_allegrex_vfpu(word, addr, out);
      return false;
    case 0x1A:
      if (profile == MipsProfile::R5900) {
        out.op = MipsOp::Ldl;
        return true;
      }
      return false;
    case 0x1B:
      if (profile == MipsProfile::R5900) {
        out.op = MipsOp::Ldr;
        return true;
      }
      if (profile == MipsProfile::Allegrex) return decode_allegrex_vfpu(word, addr, out);
      return false;
    case 0x1C:
      if (profile == MipsProfile::R5900) return decode_r5900_mmi(word, addr, out);
      if (profile == MipsProfile::Allegrex) return decode_allegrex_special2(word, out);
      return false;
    case 0x1E:
      if (profile == MipsProfile::R5900) {
        out.op = MipsOp::Lq;
        return true;
      }
      return false;
    case 0x1F:
      if (profile == MipsProfile::R5900) {
        out.op = MipsOp::Sq;
        return true;
      }
      if (profile == MipsProfile::Allegrex) return decode_allegrex_special3(word, out);
      return false;
    case 0x20:
      out.op = MipsOp::Lb;
      return true;
    case 0x21:
      out.op = MipsOp::Lh;
      return true;
    case 0x22:
      out.op = MipsOp::Lwl;
      return true;
    case 0x23:
      out.op = MipsOp::Lw;
      return true;
    case 0x24:
      out.op = MipsOp::Lbu;
      return true;
    case 0x25:
      out.op = MipsOp::Lhu;
      return true;
    case 0x26:
      out.op = MipsOp::Lwr;
      return true;
    case 0x27:
      if (profile != MipsProfile::R5900) return false;
      out.op = MipsOp::Lwu;
      return true;
    case 0x28:
      out.op = MipsOp::Sb;
      return true;
    case 0x29:
      out.op = MipsOp::Sh;
      return true;
    case 0x2A:
      out.op = MipsOp::Swl;
      return true;
    case 0x2B:
      out.op = MipsOp::Sw;
      return true;
    case 0x2C:
      if (profile == MipsProfile::R5900) {
        out.op = MipsOp::Sdl;
        return true;
      }
      if (profile == MipsProfile::Allegrex) {
        out.op = MipsOp::Me2c;
        return true;
      }
      return false;
    case 0x2D:
      if (profile != MipsProfile::R5900) return false;
      out.op = MipsOp::Sdr;
      return true;
    case 0x2E:
      out.op = MipsOp::Swr;
      return true;
    case 0x2F:
      if (profile == MipsProfile::R3000A) return false;
      out.op = MipsOp::Cache;
      return true;
    case 0x30:
      if (profile != MipsProfile::Allegrex) return false;
      out.op = MipsOp::Ll;
      return true;
    case 0x31:
      if (!has_fpu(profile)) return false;
      out.op = MipsOp::Lwc1;
      return true;
    case 0x32:
      if (profile == MipsProfile::Allegrex) return decode_allegrex_vfpu(word, addr, out);
      return false;
    case 0x33:
      if (profile != MipsProfile::R5900) return false;
      out.op = MipsOp::Pref;
      return true;
    case 0x34:
    case 0x35:
      if (profile == MipsProfile::Allegrex) return decode_allegrex_vfpu(word, addr, out);
      return false;
    case 0x36:
      if (profile == MipsProfile::R5900) return decode_r5900_cop2(word, addr, out);
      if (profile == MipsProfile::Allegrex) return decode_allegrex_vfpu(word, addr, out);
      return false;
    case 0x37:
      if (profile == MipsProfile::R5900) {
        out.op = MipsOp::Ld;
        return true;
      }
      if (profile == MipsProfile::Allegrex) return decode_allegrex_vfpu(word, addr, out);
      return false;
    case 0x38:
      if (profile != MipsProfile::Allegrex) return false;
      out.op = MipsOp::Sc;
      return true;
    case 0x39:
      if (!has_fpu(profile)) return false;
      out.op = MipsOp::Swc1;
      return true;
    case 0x3A:
    case 0x3C:
    case 0x3D:
      if (profile == MipsProfile::Allegrex) return decode_allegrex_vfpu(word, addr, out);
      return false;
    case 0x3E:
      if (profile == MipsProfile::R5900) return decode_r5900_cop2(word, addr, out);
      if (profile == MipsProfile::Allegrex) return decode_allegrex_vfpu(word, addr, out);
      return false;
    case 0x3F:
      if (profile == MipsProfile::R5900) {
        out.op = MipsOp::Sd;
        return true;
      }
      if (profile == MipsProfile::Allegrex) return decode_allegrex_vfpu(word, addr, out);
      return false;
    default:
      return false;
  }
}

bool mips_writes_gpr(const MipsInsn& insn, uint32_t reg) {
  if (reg == REG_ZERO || insn.op == MipsOp::Nop) return false;
  if (insn.op == MipsOp::VfpuOp) {
    VfpuDecoded v;
    if (decode_vfpu_detailed(insn.word, 0, v)) {
      return (v.op == VfpuOp::Mfv || v.op == VfpuOp::Mfvc) && v.gpr == reg;
    }
    return false;
  }
  switch (insn.op) {
    case MipsOp::Jal:
    case MipsOp::Bltzal:
    case MipsOp::Bgezal:
    case MipsOp::Bltzall:
    case MipsOp::Bgezall:
      return reg == REG_RA;
    case MipsOp::Sll:
    case MipsOp::Srl:
    case MipsOp::Sra:
    case MipsOp::Rotr:
    case MipsOp::Sllv:
    case MipsOp::Srlv:
    case MipsOp::Srav:
    case MipsOp::Rotrv:
    case MipsOp::Dsll:
    case MipsOp::Dsrl:
    case MipsOp::Dsra:
    case MipsOp::Dsll32:
    case MipsOp::Dsrl32:
    case MipsOp::Dsra32:
    case MipsOp::Dsllv:
    case MipsOp::Dsrlv:
    case MipsOp::Dsrav:
    case MipsOp::Jalr:
    case MipsOp::Movz:
    case MipsOp::Movn:
    case MipsOp::Mfhi:
    case MipsOp::Mflo:
    case MipsOp::Mfsa:
    case MipsOp::Add:
    case MipsOp::Addu:
    case MipsOp::Sub:
    case MipsOp::Subu:
    case MipsOp::Dadd:
    case MipsOp::Daddu:
    case MipsOp::Dsub:
    case MipsOp::Dsubu:
    case MipsOp::And:
    case MipsOp::Or:
    case MipsOp::Xor:
    case MipsOp::Nor:
    case MipsOp::Slt:
    case MipsOp::Sltu:
    case MipsOp::Clz:
    case MipsOp::Clo:
    case MipsOp::Max:
    case MipsOp::Min:
    case MipsOp::Wsbh:
    case MipsOp::Wsbw:
    case MipsOp::Seb:
    case MipsOp::Seh:
    case MipsOp::Bitrev:
    case MipsOp::Rdpgpr:
      return insn.rd == reg;
    case MipsOp::Mult:
    case MipsOp::Multu:
      return insn.rd != REG_ZERO && insn.rd == reg;
    case MipsOp::Addi:
    case MipsOp::Addiu:
    case MipsOp::Daddi:
    case MipsOp::Daddiu:
    case MipsOp::Slti:
    case MipsOp::Sltiu:
    case MipsOp::Andi:
    case MipsOp::Ori:
    case MipsOp::Xori:
    case MipsOp::Lui:
    case MipsOp::Lb:
    case MipsOp::Lbu:
    case MipsOp::Lh:
    case MipsOp::Lhu:
    case MipsOp::Lw:
    case MipsOp::Lwu:
    case MipsOp::Ld:
    case MipsOp::Lq:
    case MipsOp::Lwl:
    case MipsOp::Lwr:
    case MipsOp::Ldl:
    case MipsOp::Ldr:
    case MipsOp::Ll:
    case MipsOp::Sc:
    case MipsOp::Mfc0:
    case MipsOp::Cfc0:
    case MipsOp::Mfdr:
    case MipsOp::Mfc1:
    case MipsOp::Cfc1:
    case MipsOp::Mfic:
    case MipsOp::Ext:
    case MipsOp::Ins:
    case MipsOp::Rdhwr:
    case MipsOp::Ei:
    case MipsOp::Di:
    case MipsOp::Qmfc2:
    case MipsOp::Cfc2:
      return insn.rt == reg;
    default:
      if (insn.op >= MipsOp::MmiMadd && insn.op <= MipsOp::Pexcw) {
        if (insn.op == MipsOp::MmiDiv1 || insn.op == MipsOp::MmiDivu1 || insn.op == MipsOp::MmiMthi1 ||
            insn.op == MipsOp::MmiMtlo1 || insn.op == MipsOp::Pmthl || insn.op == MipsOp::Pmthi ||
            insn.op == MipsOp::Pmtlo) {
          return false;
        }
        return insn.rd == reg;
      }
      return false;
  }
}

bool mips_is_store(const MipsInsn& insn) {
  if (insn.op == MipsOp::VfpuOp) {
    VfpuDecoded v;
    if (decode_vfpu_detailed(insn.word, 0, v)) {
      return v.op == VfpuOp::SvS || v.op == VfpuOp::SvQ || v.op == VfpuOp::SvlQ || v.op == VfpuOp::SvrQ;
    }
    return false;
  }
  switch (insn.op) {
    case MipsOp::Sb:
    case MipsOp::Sh:
    case MipsOp::Sw:
    case MipsOp::Sd:
    case MipsOp::Sq:
    case MipsOp::Swl:
    case MipsOp::Swr:
    case MipsOp::Sdl:
    case MipsOp::Sdr:
    case MipsOp::Sc:
    case MipsOp::Swc1:
    case MipsOp::Sqc2:
    case MipsOp::Cache:
    case MipsOp::Sync:
    case MipsOp::Synci:
      return true;
    default:
      return false;
  }
}

bool mips_is_load(const MipsInsn& insn) {
  if (insn.op == MipsOp::VfpuOp) {
    VfpuDecoded v;
    if (decode_vfpu_detailed(insn.word, 0, v)) {
      return v.op == VfpuOp::LvS || v.op == VfpuOp::LvQ || v.op == VfpuOp::LvlQ || v.op == VfpuOp::LvrQ;
    }
    return false;
  }
  switch (insn.op) {
    case MipsOp::Lb:
    case MipsOp::Lbu:
    case MipsOp::Lh:
    case MipsOp::Lhu:
    case MipsOp::Lw:
    case MipsOp::Lwu:
    case MipsOp::Ld:
    case MipsOp::Lq:
    case MipsOp::Lwl:
    case MipsOp::Lwr:
    case MipsOp::Ldl:
    case MipsOp::Ldr:
    case MipsOp::Ll:
    case MipsOp::Lwc1:
    case MipsOp::Lqc2:
    case MipsOp::Sync:
    case MipsOp::Synci:
      return true;
    default:
      return false;
  }
}

const char* gpr_name(uint32_t reg) {
  static constexpr const char* kNames[32] = {
      "$zero", "$at", "$v0", "$v1", "$a0", "$a1", "$a2", "$a3", "$t0", "$t1", "$t2", "$t3", "$t4", "$t5", "$t6", "$t7",
      "$s0",   "$s1", "$s2", "$s3", "$s4", "$s5", "$s6", "$s7", "$t8", "$t9", "$k0", "$k1", "$gp", "$sp", "$fp", "$ra",
  };
  return (reg < 32) ? kNames[reg] : "$?";
}

const char* cop0_reg_name(MipsProfile profile, uint32_t reg) {
  if (profile == MipsProfile::Allegrex) {
    static constexpr const char* kAllegrexCop0[32] = {
        "$0",      "$1",     "$2",    "$3",    "$4",   "$5",     "$6",    "$7",    "BadVAddr", "Count", "$10",
        "Compare", "Status", "Cause", "EPC",   "PRId", "Config", "$17",   "$18",   "$19",      "$20",   "SyscallCode",
        "CpuId",   "$23",    "Debug", "EBase", "$26",  "$27",    "TagLo", "TagHi", "ErrorEPC", "$31",
    };
    return (reg < 32) ? kAllegrexCop0[reg] : "$?";
  }
  static constexpr const char* kStdCop0[32] = {
      "Index",    "Random", "EntryLo0", "EntryLo1", "Context", "PageMask", "Wired",    "$7",
      "BadVAddr", "Count",  "EntryHi",  "Compare",  "Status",  "Cause",    "EPC",      "PRId",
      "Config",   "$17",    "$18",      "$19",      "$20",     "$21",      "$22",      "BadPAddr",
      "Debug",    "Perf",   "$26",      "$27",      "TagLo",   "TagHi",    "ErrorEPC", "$31",
  };
  return (reg < 32) ? kStdCop0[reg] : "$?";
}

}  // namespace ps2psp::mips
