#include "util.hpp"
#include "vu/vu_types.hpp"

namespace ps2psp::vu {

namespace {

constexpr int32_t sext11(uint32_t v) {
  v &= 0x7FFu;
  return (v & 0x400u) ? static_cast<int32_t>(v | 0xFFFFF800u) : static_cast<int32_t>(v);
}

constexpr uint64_t vu_branch_target(uint64_t addr, int32_t simm11, uint64_t mem_mask) {
  const uint64_t mask = mem_mask ? mem_mask : vu_mem_mask(addr);
  const uint64_t base = addr & ~mask;
  const int64_t off = static_cast<int64_t>(addr & mask) + 8 + static_cast<int64_t>(simm11) * 8;
  return base | (static_cast<uint64_t>(off) & mask);
}

bool decode_upper(uint32_t w, VuUpperInsn& out) {
  out = VuUpperInsn{};
  out.i_bit = (w >> 31) & 1u;
  out.e_bit = (w >> 30) & 1u;
  out.m_bit = (w >> 29) & 1u;
  out.d_bit = (w >> 28) & 1u;
  out.t_bit = (w >> 27) & 1u;
  out.dest = static_cast<uint8_t>((w >> 21) & 0xFu);
  out.ft = static_cast<uint8_t>((w >> 16) & 0x1Fu);
  out.fs = static_cast<uint8_t>((w >> 11) & 0x1Fu);
  out.fd = static_cast<uint8_t>((w >> 6) & 0x1Fu);
  const uint8_t fn = static_cast<uint8_t>(w & 0x3Fu);

  if (fn >= 0x3Cu) {
    const uint8_t code = static_cast<uint8_t>((out.fd << 2) | (fn & 3u));
    out.bc = code & 3u;
    switch (code) {
      case 0x00:
      case 0x01:
      case 0x02:
      case 0x03:
        out.op = VuUpperOp::AddaBc;
        return true;
      case 0x04:
      case 0x05:
      case 0x06:
      case 0x07:
        out.op = VuUpperOp::SubaBc;
        return true;
      case 0x08:
      case 0x09:
      case 0x0A:
      case 0x0B:
        out.op = VuUpperOp::MaddaBc;
        return true;
      case 0x0C:
      case 0x0D:
      case 0x0E:
      case 0x0F:
        out.op = VuUpperOp::MsubaBc;
        return true;
      case 0x10:
        out.op = VuUpperOp::Itof0;
        return true;
      case 0x11:
        out.op = VuUpperOp::Itof4;
        return true;
      case 0x12:
        out.op = VuUpperOp::Itof12;
        return true;
      case 0x13:
        out.op = VuUpperOp::Itof15;
        return true;
      case 0x14:
        out.op = VuUpperOp::Ftoi0;
        return true;
      case 0x15:
        out.op = VuUpperOp::Ftoi4;
        return true;
      case 0x16:
        out.op = VuUpperOp::Ftoi12;
        return true;
      case 0x17:
        out.op = VuUpperOp::Ftoi15;
        return true;
      case 0x18:
      case 0x19:
      case 0x1A:
      case 0x1B:
        out.op = VuUpperOp::MulaBc;
        return true;
      case 0x1C:
        out.op = VuUpperOp::MulaQ;
        return true;
      case 0x1D:
        out.op = VuUpperOp::Abs;
        return true;
      case 0x1E:
        out.op = VuUpperOp::MulaI;
        return true;
      case 0x1F:
        out.op = VuUpperOp::Clipw;
        return true;
      case 0x20:
        out.op = VuUpperOp::AddaQ;
        return true;
      case 0x21:
        out.op = VuUpperOp::MaddaQ;
        return true;
      case 0x22:
        out.op = VuUpperOp::AddaI;
        return true;
      case 0x23:
        out.op = VuUpperOp::MaddaI;
        return true;
      case 0x24:
        out.op = VuUpperOp::SubaQ;
        return true;
      case 0x25:
        out.op = VuUpperOp::MsubaQ;
        return true;
      case 0x26:
        out.op = VuUpperOp::SubaI;
        return true;
      case 0x27:
        out.op = VuUpperOp::MsubaI;
        return true;
      case 0x28:
        out.op = VuUpperOp::Adda;
        return true;
      case 0x29:
        out.op = VuUpperOp::Madda;
        return true;
      case 0x2A:
        out.op = VuUpperOp::Mula;
        return true;
      case 0x2C:
        out.op = VuUpperOp::Suba;
        return true;
      case 0x2D:
        out.op = VuUpperOp::Msuba;
        return true;
      case 0x2E:
        out.op = VuUpperOp::Opmula;
        return true;
      case 0x2F:
        out.op = VuUpperOp::Nop;
        return true;
      default:
        return false;
    }
  }

  out.bc = fn & 3u;
  switch (fn) {
    case 0x00:
    case 0x01:
    case 0x02:
    case 0x03:
      out.op = VuUpperOp::AddBc;
      return true;
    case 0x04:
    case 0x05:
    case 0x06:
    case 0x07:
      out.op = VuUpperOp::SubBc;
      return true;
    case 0x08:
    case 0x09:
    case 0x0A:
    case 0x0B:
      out.op = VuUpperOp::MaddBc;
      return true;
    case 0x0C:
    case 0x0D:
    case 0x0E:
    case 0x0F:
      out.op = VuUpperOp::MsubBc;
      return true;
    case 0x10:
    case 0x11:
    case 0x12:
    case 0x13:
      out.op = VuUpperOp::MaxBc;
      return true;
    case 0x14:
    case 0x15:
    case 0x16:
    case 0x17:
      out.op = VuUpperOp::MiniBc;
      return true;
    case 0x18:
    case 0x19:
    case 0x1A:
    case 0x1B:
      out.op = VuUpperOp::MulBc;
      return true;
    case 0x1C:
      out.op = VuUpperOp::MulQ;
      return true;
    case 0x1D:
      out.op = VuUpperOp::MaxI;
      return true;
    case 0x1E:
      out.op = VuUpperOp::MulI;
      return true;
    case 0x1F:
      out.op = VuUpperOp::MiniI;
      return true;
    case 0x20:
      out.op = VuUpperOp::AddQ;
      return true;
    case 0x21:
      out.op = VuUpperOp::MaddQ;
      return true;
    case 0x22:
      out.op = VuUpperOp::AddI;
      return true;
    case 0x23:
      out.op = VuUpperOp::MaddI;
      return true;
    case 0x24:
      out.op = VuUpperOp::SubQ;
      return true;
    case 0x25:
      out.op = VuUpperOp::MsubQ;
      return true;
    case 0x26:
      out.op = VuUpperOp::SubI;
      return true;
    case 0x27:
      out.op = VuUpperOp::MsubI;
      return true;
    case 0x28:
      out.op = VuUpperOp::Add;
      return true;
    case 0x29:
      out.op = VuUpperOp::Madd;
      return true;
    case 0x2A:
      out.op = VuUpperOp::Mul;
      return true;
    case 0x2B:
      out.op = VuUpperOp::Max;
      return true;
    case 0x2C:
      out.op = VuUpperOp::Sub;
      return true;
    case 0x2D:
      out.op = VuUpperOp::Msub;
      return true;
    case 0x2E:
      out.op = VuUpperOp::Opmsub;
      return true;
    case 0x2F:
      out.op = VuUpperOp::Mini;
      return true;
    default:
      return false;
  }
}

bool decode_lower(uint32_t w, uint64_t addr, bool i_bit, uint64_t mem_mask, VuLowerInsn& out) {
  out = VuLowerInsn{};
  if (i_bit) {
    out.op = VuLowerOp::Loi;
    out.uimm = w;
    return true;
  }

  const uint8_t op = static_cast<uint8_t>((w >> 25) & 0x7Fu);
  out.dest = static_cast<uint8_t>((w >> 21) & 0xFu);
  out.it = static_cast<uint8_t>((w >> 16) & 0x1Fu);
  out.is = static_cast<uint8_t>((w >> 11) & 0x1Fu);
  out.id = static_cast<uint8_t>((w >> 6) & 0x1Fu);
  out.fsf = static_cast<uint8_t>((w >> 21) & 3u);
  out.ftf = static_cast<uint8_t>((w >> 23) & 3u);

  if (op == 0x40u) {
    const uint8_t sub = static_cast<uint8_t>(w & 0x3Fu);
    if (sub < 0x3Cu) {
      switch (sub) {
        case 0x30:
          out.op = VuLowerOp::Iadd;
          return true;
        case 0x31:
          out.op = VuLowerOp::Isub;
          return true;
        case 0x32:
          out.op = VuLowerOp::Iaddi;
          out.simm = sext5(out.id);
          return true;
        case 0x34:
          out.op = VuLowerOp::Iand;
          return true;
        case 0x35:
          out.op = VuLowerOp::Ior;
          return true;
        default:
          return false;
      }
    }
    const uint8_t code = static_cast<uint8_t>((out.id << 2) | (sub & 3u));
    switch (code) {
      case 0x30:
        out.op = (out.dest == 0) ? VuLowerOp::Nop : VuLowerOp::Move;
        return true;
      case 0x31:
        out.op = VuLowerOp::Mr32;
        return true;
      case 0x34:
        out.op = VuLowerOp::Lqi;
        return true;
      case 0x35:
        out.op = VuLowerOp::Sqi;
        return true;
      case 0x36:
        out.op = VuLowerOp::Lqd;
        return true;
      case 0x37:
        out.op = VuLowerOp::Sqd;
        return true;
      case 0x38:
        out.op = VuLowerOp::Div;
        return true;
      case 0x39:
        out.op = VuLowerOp::Sqrt;
        return true;
      case 0x3A:
        out.op = VuLowerOp::Rsqrt;
        return true;
      case 0x3B:
        out.op = VuLowerOp::Waitq;
        return true;
      case 0x3C:
        out.op = VuLowerOp::Mtir;
        return true;
      case 0x3D:
        out.op = VuLowerOp::Mfir;
        return true;
      case 0x3E:
        out.op = VuLowerOp::Ilwr;
        return true;
      case 0x3F:
        out.op = VuLowerOp::Iswr;
        return true;
      case 0x40:
        out.op = VuLowerOp::Rnext;
        return true;
      case 0x41:
        out.op = VuLowerOp::Rget;
        return true;
      case 0x42:
        out.op = VuLowerOp::Rinit;
        return true;
      case 0x43:
        out.op = VuLowerOp::Rxor;
        return true;
      case 0x64:
        out.op = VuLowerOp::Mfp;
        return true;
      case 0x68:
        out.op = VuLowerOp::Xtop;
        return true;
      case 0x69:
        out.op = VuLowerOp::Xitop;
        return true;
      case 0x6C:
        out.op = VuLowerOp::Xgkick;
        return true;
      case 0x70:
        out.op = VuLowerOp::Esadd;
        return true;
      case 0x71:
        out.op = VuLowerOp::Ersadd;
        return true;
      case 0x72:
        out.op = VuLowerOp::Eleng;
        return true;
      case 0x73:
        out.op = VuLowerOp::Erleng;
        return true;
      case 0x74:
        out.op = VuLowerOp::Eatanxy;
        return true;
      case 0x75:
        out.op = VuLowerOp::Eatanxz;
        return true;
      case 0x76:
        out.op = VuLowerOp::Esum;
        return true;
      case 0x78:
        out.op = VuLowerOp::Esqrt;
        return true;
      case 0x79:
        out.op = VuLowerOp::Ersqrt;
        return true;
      case 0x7A:
        out.op = VuLowerOp::Ercpr;
        return true;
      case 0x7B:
        out.op = VuLowerOp::Waitp;
        return true;
      case 0x7C:
        out.op = VuLowerOp::Esin;
        return true;
      case 0x7D:
        out.op = VuLowerOp::Eatan;
        return true;
      case 0x7E:
        out.op = VuLowerOp::Eexp;
        return true;
      default:
        return false;
    }
  }

  switch (op) {
    case 0x00:
      out.op = VuLowerOp::Lq;
      out.simm = sext11(w);
      return true;
    case 0x01:
      out.op = VuLowerOp::Sq;
      out.simm = sext11(w);
      return true;
    case 0x04:
      out.op = VuLowerOp::Ilw;
      out.simm = sext11(w);
      return true;
    case 0x05:
      out.op = VuLowerOp::Isw;
      out.simm = sext11(w);
      return true;
    case 0x08:
      out.op = VuLowerOp::Iaddiu;
      out.uimm = (static_cast<uint32_t>(out.dest) << 11) | (w & 0x7FFu);
      return true;
    case 0x09:
      out.op = VuLowerOp::Isubiu;
      out.uimm = (static_cast<uint32_t>(out.dest) << 11) | (w & 0x7FFu);
      return true;
    case 0x10:
      out.op = VuLowerOp::Fceq;
      out.uimm = w & 0xFFFFFFu;
      return true;
    case 0x11:
      out.op = VuLowerOp::Fcset;
      out.uimm = w & 0xFFFFFFu;
      return true;
    case 0x12:
      out.op = VuLowerOp::Fcand;
      out.uimm = w & 0xFFFFFFu;
      return true;
    case 0x13:
      out.op = VuLowerOp::Fcor;
      out.uimm = w & 0xFFFFFFu;
      return true;
    case 0x14:
      out.op = VuLowerOp::Fseq;
      out.uimm = (((w >> 21) & 1u) << 11) | (w & 0x7FFu);
      return true;
    case 0x15:
      out.op = VuLowerOp::Fsset;
      out.uimm = (((w >> 21) & 1u) << 11) | (w & 0x7FFu);
      return true;
    case 0x16:
      out.op = VuLowerOp::Fsand;
      out.uimm = (((w >> 21) & 1u) << 11) | (w & 0x7FFu);
      return true;
    case 0x17:
      out.op = VuLowerOp::Fsor;
      out.uimm = (((w >> 21) & 1u) << 11) | (w & 0x7FFu);
      return true;
    case 0x18:
      out.op = VuLowerOp::Fmeq;
      return true;
    case 0x1A:
      out.op = VuLowerOp::Fmand;
      return true;
    case 0x1B:
      out.op = VuLowerOp::Fmor;
      return true;
    case 0x1C:
      out.op = VuLowerOp::Fcget;
      return true;
    case 0x20:
      out.op = VuLowerOp::B;
      out.simm = sext11(w);
      out.target = vu_branch_target(addr, out.simm, mem_mask);
      out.branch_kind = VuBranchKind::Unconditional;
      return true;
    case 0x21:
      out.op = VuLowerOp::Bal;
      out.simm = sext11(w);
      out.target = vu_branch_target(addr, out.simm, mem_mask);
      out.branch_kind = ((out.it & 15u) == 0) ? VuBranchKind::Unconditional : VuBranchKind::Call;
      return true;
    case 0x24:
      out.op = VuLowerOp::Jr;
      out.branch_kind = ((out.is & 15u) == 15u) ? VuBranchKind::Return : VuBranchKind::IndirectJump;
      return true;
    case 0x25:
      out.op = VuLowerOp::Jalr;
      if ((out.it & 15u) == 0) {
        out.branch_kind = ((out.is & 15u) == 15u) ? VuBranchKind::Return : VuBranchKind::IndirectJump;
      } else {
        out.branch_kind = VuBranchKind::IndirectCall;
      }
      return true;
    case 0x28:
      out.op = VuLowerOp::Ibeq;
      out.simm = sext11(w);
      out.target = vu_branch_target(addr, out.simm, mem_mask);
      out.branch_kind = VuBranchKind::Conditional;
      return true;
    case 0x29:
      out.op = VuLowerOp::Ibne;
      out.simm = sext11(w);
      out.target = vu_branch_target(addr, out.simm, mem_mask);
      out.branch_kind = VuBranchKind::Conditional;
      return true;
    case 0x2C:
      out.op = VuLowerOp::Ibltz;
      out.simm = sext11(w);
      out.target = vu_branch_target(addr, out.simm, mem_mask);
      out.branch_kind = VuBranchKind::Conditional;
      return true;
    case 0x2D:
      out.op = VuLowerOp::Ibgtz;
      out.simm = sext11(w);
      out.target = vu_branch_target(addr, out.simm, mem_mask);
      out.branch_kind = VuBranchKind::Conditional;
      return true;
    case 0x2E:
      out.op = VuLowerOp::Iblez;
      out.simm = sext11(w);
      out.target = vu_branch_target(addr, out.simm, mem_mask);
      out.branch_kind = VuBranchKind::Conditional;
      return true;
    case 0x2F:
      out.op = VuLowerOp::Ibgez;
      out.simm = sext11(w);
      out.target = vu_branch_target(addr, out.simm, mem_mask);
      out.branch_kind = VuBranchKind::Conditional;
      return true;
    default:
      return false;
  }
}

}  // namespace

bool decode_vu_packet(uint32_t lower_word, uint32_t upper_word, uint64_t addr, VuPacket& out, uint64_t mem_mask) {
  out = VuPacket{};
  out.addr = addr;
  if (!decode_upper(upper_word, out.upper)) return false;
  if (!decode_lower(lower_word, addr, out.upper.i_bit, mem_mask, out.lower)) return false;

  if (out.upper.e_bit) {
    // E-bit: executes 1 delay-slot packet (addr + 8), then halts the microprogram.
    out.has_delay_slot = true;
    out.effective_branch = VuBranchKind::Return;
    out.effective_target = 0;
  } else if (out.lower.branch_kind != VuBranchKind::None) {
    out.has_delay_slot = true;
    out.effective_branch = out.lower.branch_kind;
    out.effective_target = out.lower.target;
  }
  return true;
}

uint8_t vu_lower_vi_backup_reg(const VuLowerInsn& lower) {
  switch (lower.op) {
    case VuLowerOp::Iadd:
    case VuLowerOp::Isub:
    case VuLowerOp::Iand:
    case VuLowerOp::Ior:
      return static_cast<uint8_t>(lower.id & 15u);
    case VuLowerOp::Iaddi:
    case VuLowerOp::Iaddiu:
    case VuLowerOp::Isubiu:
    case VuLowerOp::Mtir:
    case VuLowerOp::Ilw:
    case VuLowerOp::Ilwr:
    case VuLowerOp::Sqi:
    case VuLowerOp::Sqd:
    case VuLowerOp::Fcget:
    case VuLowerOp::Fsand:
    case VuLowerOp::Fsor:
    case VuLowerOp::Fseq:
    case VuLowerOp::Fmand:
    case VuLowerOp::Fmor:
    case VuLowerOp::Fmeq:
    case VuLowerOp::Xtop:
    case VuLowerOp::Xitop:
      return static_cast<uint8_t>(lower.it & 15u);
    case VuLowerOp::Lqi:
    case VuLowerOp::Lqd:
      return static_cast<uint8_t>(lower.is & 15u);
    case VuLowerOp::Fcand:
    case VuLowerOp::Fceq:
    case VuLowerOp::Fcor:
      return 1u;
    default:
      return 0;
  }
}

bool vu_lower_branch_reads_vi(const VuLowerInsn& lower, uint8_t vi_idx) {
  if (vi_idx == 0) return false;
  switch (lower.op) {
    case VuLowerOp::Ibeq:
    case VuLowerOp::Ibne:
      return ((lower.it & 15u) == vi_idx) || ((lower.is & 15u) == vi_idx);
    case VuLowerOp::Ibltz:
    case VuLowerOp::Ibgtz:
    case VuLowerOp::Iblez:
    case VuLowerOp::Ibgez:
      return (lower.is & 15u) == vi_idx;
    default:
      return false;
  }
}

bool vu_upper_writes_vf(const VuUpperInsn& upper, uint8_t& out_vf) {
  switch (upper.op) {
    case VuUpperOp::Add:
    case VuUpperOp::AddBc:
    case VuUpperOp::AddI:
    case VuUpperOp::AddQ:
    case VuUpperOp::Sub:
    case VuUpperOp::SubBc:
    case VuUpperOp::SubI:
    case VuUpperOp::SubQ:
    case VuUpperOp::Mul:
    case VuUpperOp::MulBc:
    case VuUpperOp::MulI:
    case VuUpperOp::MulQ:
    case VuUpperOp::Madd:
    case VuUpperOp::MaddBc:
    case VuUpperOp::MaddI:
    case VuUpperOp::MaddQ:
    case VuUpperOp::Msub:
    case VuUpperOp::MsubBc:
    case VuUpperOp::MsubI:
    case VuUpperOp::MsubQ:
    case VuUpperOp::Max:
    case VuUpperOp::MaxBc:
    case VuUpperOp::MaxI:
    case VuUpperOp::Mini:
    case VuUpperOp::MiniBc:
    case VuUpperOp::MiniI:
      out_vf = upper.fd;
      return out_vf != 0 && upper.dest != 0;
    case VuUpperOp::Opmsub:
      out_vf = upper.fd;
      return out_vf != 0;
    case VuUpperOp::Abs:
    case VuUpperOp::Itof0:
    case VuUpperOp::Itof4:
    case VuUpperOp::Itof12:
    case VuUpperOp::Itof15:
    case VuUpperOp::Ftoi0:
    case VuUpperOp::Ftoi4:
    case VuUpperOp::Ftoi12:
    case VuUpperOp::Ftoi15:
      out_vf = upper.ft;
      return out_vf != 0 && upper.dest != 0;
    default:
      return false;
  }
}

bool vu_lower_writes_vf(const VuLowerInsn& lower, uint8_t& out_vf) {
  switch (lower.op) {
    case VuLowerOp::Move:
    case VuLowerOp::Mr32:
    case VuLowerOp::Mfir:
    case VuLowerOp::Lq:
    case VuLowerOp::Lqi:
    case VuLowerOp::Lqd:
    case VuLowerOp::Rnext:
    case VuLowerOp::Rget:
    case VuLowerOp::Mfp:
      out_vf = lower.it;
      return out_vf != 0 && lower.dest != 0;
    default:
      return false;
  }
}

uint8_t vu_upper_read_vf_mask(const VuUpperInsn& u, uint8_t vf) {
  if (vf == 0 || u.op == VuUpperOp::Nop || u.op == VuUpperOp::Invalid) return 0;
  uint8_t m = 0;
  switch (u.op) {
    case VuUpperOp::Opmsub:
    case VuUpperOp::Opmula:
      if (u.fs == vf || u.ft == vf) m = 0xEu;
      return m;
    case VuUpperOp::Clipw:
      if (u.fs == vf) m |= 0xEu;
      if (u.ft == vf) m |= 0x1u;
      return m;
    case VuUpperOp::AddBc:
    case VuUpperOp::SubBc:
    case VuUpperOp::MulBc:
    case VuUpperOp::MaddBc:
    case VuUpperOp::MsubBc:
    case VuUpperOp::MaxBc:
    case VuUpperOp::MiniBc:
    case VuUpperOp::AddaBc:
    case VuUpperOp::SubaBc:
    case VuUpperOp::MulaBc:
    case VuUpperOp::MaddaBc:
    case VuUpperOp::MsubaBc:
      if (u.fs == vf) m |= u.dest;
      if (u.ft == vf) m |= static_cast<uint8_t>(8u >> (u.bc & 3u));
      return m;
    case VuUpperOp::Add:
    case VuUpperOp::Sub:
    case VuUpperOp::Mul:
    case VuUpperOp::Madd:
    case VuUpperOp::Msub:
    case VuUpperOp::Max:
    case VuUpperOp::Mini:
    case VuUpperOp::Adda:
    case VuUpperOp::Suba:
    case VuUpperOp::Mula:
    case VuUpperOp::Madda:
    case VuUpperOp::Msuba:
      if (u.fs == vf || u.ft == vf) m |= u.dest;
      return m;
    default:
      if (u.fs == vf) m |= u.dest;
      return m;
  }
}

uint8_t vu_lower_read_vf_mask(const VuLowerInsn& l, uint8_t vf) {
  if (vf == 0) return 0;
  uint8_t m = 0;
  switch (l.op) {
    case VuLowerOp::Move:
    case VuLowerOp::Sq:
    case VuLowerOp::Sqi:
    case VuLowerOp::Sqd:
      if (l.is == vf) m |= l.dest;
      return m;
    case VuLowerOp::Mr32:
      if (l.is == vf) {
        if (l.dest & 8u) m |= 4u;
        if (l.dest & 4u) m |= 2u;
        if (l.dest & 2u) m |= 1u;
        if (l.dest & 1u) m |= 8u;
      }
      return m;
    case VuLowerOp::Mtir:
    case VuLowerOp::Rinit:
    case VuLowerOp::Rxor:
      if (l.is == vf) m |= static_cast<uint8_t>(8u >> (l.fsf & 3u));
      return m;
    case VuLowerOp::Div:
    case VuLowerOp::Rsqrt:
      if (l.is == vf) m |= static_cast<uint8_t>(8u >> (l.fsf & 3u));
      if (l.it == vf) m |= static_cast<uint8_t>(8u >> (l.ftf & 3u));
      return m;
    case VuLowerOp::Sqrt:
      if (l.it == vf) m |= static_cast<uint8_t>(8u >> (l.ftf & 3u));
      return m;
    case VuLowerOp::Esadd:
    case VuLowerOp::Ersadd:
    case VuLowerOp::Eleng:
    case VuLowerOp::Erleng:
      if (l.is == vf) m |= 0xEu;
      return m;
    case VuLowerOp::Eatanxy:
      if (l.is == vf) m |= 0xCu;
      return m;
    case VuLowerOp::Eatanxz:
      if (l.is == vf) m |= 0xAu;
      return m;
    case VuLowerOp::Esum:
      if (l.is == vf) m |= 0xFu;
      return m;
    case VuLowerOp::Esqrt:
    case VuLowerOp::Ersqrt:
    case VuLowerOp::Ercpr:
    case VuLowerOp::Esin:
    case VuLowerOp::Eatan:
    case VuLowerOp::Eexp:
      if (l.is == vf) m |= 0x8u;
      return m;
    default:
      return 0;
  }
}

uint16_t vu_lower_read_vi_mask(const VuLowerInsn& l) {
  auto bit = [](uint8_t r) -> uint16_t { return (r & 15u) ? static_cast<uint16_t>(1u << (r & 15u)) : 0u; };
  switch (l.op) {
    case VuLowerOp::Iadd:
    case VuLowerOp::Isub:
    case VuLowerOp::Iand:
    case VuLowerOp::Ior:
    case VuLowerOp::Isw:
    case VuLowerOp::Iswr:
    case VuLowerOp::Ibeq:
    case VuLowerOp::Ibne:
      return bit(l.is) | bit(l.it);
    case VuLowerOp::Iaddi:
    case VuLowerOp::Iaddiu:
    case VuLowerOp::Isubiu:
    case VuLowerOp::Mfir:
    case VuLowerOp::Lq:
    case VuLowerOp::Lqi:
    case VuLowerOp::Lqd:
    case VuLowerOp::Ilw:
    case VuLowerOp::Ilwr:
    case VuLowerOp::Jr:
    case VuLowerOp::Jalr:
    case VuLowerOp::Ibltz:
    case VuLowerOp::Ibgtz:
    case VuLowerOp::Iblez:
    case VuLowerOp::Ibgez:
    case VuLowerOp::Xgkick:
      return bit(l.is);
    case VuLowerOp::Sq:
    case VuLowerOp::Sqi:
    case VuLowerOp::Sqd:
      return bit(l.it);
    default:
      return 0;
  }
}

}  // namespace ps2psp::vu
