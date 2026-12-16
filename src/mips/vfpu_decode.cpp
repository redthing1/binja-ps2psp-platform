#include <cstdio>
#include <cstring>
#include <string>

#include "mips/vfpu_types.hpp"
#include "util.hpp"

using namespace BinaryNinja;

namespace ps2psp::mips {

namespace {

constexpr uint64_t branch_target(uint64_t addr, int32_t simm) {
  return static_cast<uint64_t>(static_cast<int64_t>(addr) + 4 + (static_cast<int64_t>(simm) << 2));
}

VfpuSize decode_vec_size(uint32_t w) {
  const uint32_t bits = (((w >> 15) & 1u) << 1) | ((w >> 7) & 1u);
  switch (bits) {
    case 0:
      return VfpuSize::S;
    case 1:
      return VfpuSize::P;
    case 2:
      return VfpuSize::T;
    default:
      return VfpuSize::Q;
  }
}

VfpuSize double_size(VfpuSize sz) {
  if (sz == VfpuSize::S) return VfpuSize::P;
  return VfpuSize::Q;
}

VfpuSize half_size(VfpuSize sz) {
  if (sz == VfpuSize::Q) return VfpuSize::P;
  return VfpuSize::S;
}

void emit_mnem(std::vector<InstructionTextToken>& t, const std::string& m) {
  t.emplace_back(InstructionToken, m);
  const size_t pad = (m.size() < 10) ? (10 - m.size()) : 1;
  t.emplace_back(TextToken, std::string(pad, ' '));
}

void emit_sep(std::vector<InstructionTextToken>& t) { t.emplace_back(OperandSeparatorToken, ", "); }

const char* vcst_name(uint8_t id) {
  static constexpr const char* kNames[20] = {
      "0", "MaxFloat", "Sqrt(2)",  "Sqrt(1/2)", "2/Sqrt(PI)", "2/PI", "1/PI", "PI/4",     "PI/2",     "PI",
      "e", "Log2(e)",  "Log10(e)", "ln(2)",     "ln(10)",     "2*PI", "PI/6", "Log10(2)", "Log2(10)", "Sqrt(3)/2",
  };
  return (id < 20) ? kNames[id] : "?";
}

const char* vcmp_cond_name(uint8_t c) {
  static constexpr const char* kNames[16] = {
      "FL", "EQ", "LT", "LE", "TR", "NE", "GE", "GT", "EZ", "EN", "EI", "ES", "NZ", "NN", "NI", "NS",
  };
  return kNames[c & 15u];
}

}  // namespace

std::array<uint32_t, 4> vfpu_vec_regs(uint8_t reg7, VfpuSize sz) {
  std::array<uint32_t, 4> out = {REG_VFPU_BASE, REG_VFPU_BASE, REG_VFPU_BASE, REG_VFPU_BASE};
  const uint32_t mtx = (reg7 >> 2) & 7u;
  const uint32_t col = reg7 & 3u;
  uint32_t transpose = (reg7 >> 5) & 1u;
  uint32_t row = 0;
  const uint32_t n = static_cast<uint32_t>(sz);

  switch (sz) {
    case VfpuSize::S:
      transpose = 0;
      row = (reg7 >> 5) & 3u;
      break;
    case VfpuSize::P:
      row = (reg7 >> 5) & 2u;
      break;
    case VfpuSize::T:
      row = (reg7 >> 6) & 1u;
      break;
    case VfpuSize::Q:
      row = (reg7 >> 5) & 2u;
      break;
  }

  for (uint32_t i = 0; i < n; ++i) {
    if (transpose) {
      out[i] = vfpu_scalar(mtx, (row + i) & 3u, col);
    } else {
      out[i] = vfpu_scalar(mtx, col, (row + i) & 3u);
    }
  }
  return out;
}

std::array<uint32_t, 16> vfpu_mtx_regs(uint8_t reg7, VfpuSize sz) {
  std::array<uint32_t, 16> out{};
  out.fill(REG_VFPU_BASE);
  const uint32_t mtx = (reg7 >> 2) & 7u;
  const uint32_t col = reg7 & 3u;
  uint32_t transpose = (reg7 >> 5) & 1u;
  uint32_t row = 0;
  const uint32_t side = static_cast<uint32_t>(sz);

  switch (sz) {
    case VfpuSize::S:
      transpose = 0;
      row = (reg7 >> 5) & 3u;
      break;
    case VfpuSize::P:
      row = (reg7 >> 5) & 2u;
      break;
    case VfpuSize::T:
      row = (reg7 >> 6) & 1u;
      break;
    case VfpuSize::Q:
      row = (reg7 >> 5) & 2u;
      break;
  }

  for (uint32_t j = 0; j < side; ++j) {
    for (uint32_t i = 0; i < side; ++i) {
      if (transpose) {
        out[j * 4 + i] = vfpu_scalar(mtx, (row + i) & 3u, (col + j) & 3u);
      } else {
        out[j * 4 + i] = vfpu_scalar(mtx, (col + j) & 3u, (row + i) & 3u);
      }
    }
  }
  return out;
}

std::string vfpu_vec_name(uint8_t reg7, VfpuSize sz) {
  const uint32_t mtx = (reg7 >> 2) & 7u;
  const uint32_t col = reg7 & 3u;
  const uint32_t transpose = (reg7 >> 5) & 1u;
  char buf[16];
  if (sz == VfpuSize::S) {
    const uint32_t row = (reg7 >> 5) & 3u;
    std::snprintf(buf, sizeof(buf), "S%u%u%u", mtx, col, row);
    return buf;
  }
  uint32_t row = (sz == VfpuSize::T) ? ((reg7 >> 6) & 1u) : ((reg7 >> 5) & 2u);
  if (transpose) {
    // R<mtx><start_col><fixed_row>
    std::snprintf(buf, sizeof(buf), "R%u%u%u", mtx, row, col);
  } else {
    // C<mtx><fixed_col><start_row>
    std::snprintf(buf, sizeof(buf), "C%u%u%u", mtx, col, row);
  }
  return buf;
}

std::string vfpu_mtx_name(uint8_t reg7, VfpuSize sz) {
  const uint32_t mtx = (reg7 >> 2) & 7u;
  const uint32_t col = reg7 & 3u;
  const uint32_t transpose = (reg7 >> 5) & 1u;
  uint32_t row = (sz == VfpuSize::T) ? ((reg7 >> 6) & 1u) : ((reg7 >> 5) & 2u);
  if (sz == VfpuSize::S) {
    return vfpu_vec_name(reg7, sz);
  }
  char buf[16];
  if (transpose) {
    std::snprintf(buf, sizeof(buf), "E%u%u%u", mtx, row, col);
  } else {
    std::snprintf(buf, sizeof(buf), "M%u%u%u", mtx, col, row);
  }
  return buf;
}

std::string vfpu_ctrl_name(uint8_t ctrl) {
  static constexpr const char* kCtrl[16] = {
      "SPFX", "TPFX", "DPFX", "CC",   "INF4", "RSV5", "RSV6", "REV",
      "RCX0", "RCX1", "RCX2", "RCX3", "RCX4", "RCX5", "RCX6", "RCX7",
  };
  if (ctrl < 16) return kCtrl[ctrl];
  return "CTRL" + std::to_string(ctrl);
}

const char* vfpu_size_suffix(VfpuSize sz) {
  switch (sz) {
    case VfpuSize::S:
      return ".s";
    case VfpuSize::P:
      return ".p";
    case VfpuSize::T:
      return ".t";
    case VfpuSize::Q:
      return ".q";
  }
  return ".s";
}

float vfpu_half_to_float(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x3FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      // Subnormal half-float
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x3FFu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

std::string format_vfpu_st_prefix(uint32_t pfx, uint8_t lanes) {
  static constexpr const char* kSwz[4] = {"x", "y", "z", "w"};
  static constexpr const char* kCst[8] = {"0", "1", "2", "1/2", "3", "1/3", "1/4", "1/6"};
  std::string out;
  for (uint8_t i = 0; i < lanes; ++i) {
    if (i > 0) out += ',';
    const uint32_t swz = (pfx >> (i * 2)) & 3u;
    const bool is_abs = ((pfx >> (8 + i)) & 1u) != 0;
    const bool is_cst = ((pfx >> (12 + i)) & 1u) != 0;
    const bool is_neg = ((pfx >> (16 + i)) & 1u) != 0;
    if (is_neg) out += '-';
    if (is_cst) {
      out += kCst[swz | (is_abs ? 4u : 0u)];
    } else {
      if (is_abs) out += '|';
      out += kSwz[swz];
      if (is_abs) out += '|';
    }
  }
  return out;
}

std::string format_vfpu_d_prefix(uint32_t pfx, uint8_t lanes) {
  static constexpr const char* kSat[4] = {"", "0:1", "?", "-1:1"};
  std::string out;
  for (uint8_t i = 0; i < lanes; ++i) {
    if (i > 0) out += ',';
    const uint32_t sat = (pfx >> (i * 2)) & 3u;
    const bool msk = ((pfx >> (8 + i)) & 1u) != 0;
    if (msk) {
      out += 'm';
    } else if (sat != 0) {
      out += kSat[sat];
    }
  }
  return out;
}

bool decode_vfpu_detailed(uint32_t word, uint64_t addr, VfpuDecoded& out) {
  out = VfpuDecoded{};
  const uint8_t op = static_cast<uint8_t>(word >> 26);
  const uint8_t rs = static_cast<uint8_t>((word >> 21) & 0x1Fu);
  const uint8_t rt = static_cast<uint8_t>((word >> 16) & 0x1Fu);
  out.vd = static_cast<uint8_t>(word & 0x7Fu);
  out.vs = static_cast<uint8_t>((word >> 8) & 0x7Fu);
  out.vt = static_cast<uint8_t>((word >> 16) & 0x7Fu);
  out.size = decode_vec_size(word);

  switch (op) {
    case 0x12: {  // COP2: mfv/mtv/mfvc/mtvc/bvf/bvt/bvfl/bvtl
      switch (rs) {
        case 0x03: {  // mfv / mfvc
          const uint8_t vr = static_cast<uint8_t>(word & 0xFFu);
          out.gpr = rt;
          out.prefix_behavior = VfpuPrefixBehavior::Preserves;
          if (vr >= 128) {
            out.op = VfpuOp::Mfvc;
            out.ctrl = static_cast<uint8_t>(vr - 128);
          } else {
            out.op = VfpuOp::Mfv;
            out.vs = vr;
          }
          return true;
        }
        case 0x07: {  // mtv / mtvc
          const uint8_t vr = static_cast<uint8_t>(word & 0xFFu);
          out.gpr = rt;
          if (vr >= 128) {
            out.op = VfpuOp::Mtvc;
            out.ctrl = static_cast<uint8_t>(vr - 128);
            out.prefix_behavior = (out.ctrl <= 2) ? VfpuPrefixBehavior::WritesCtrlReg : VfpuPrefixBehavior::Preserves;
          } else {
            out.op = VfpuOp::Mtv;
            out.vd = vr;
            out.prefix_behavior = VfpuPrefixBehavior::Preserves;
          }
          return true;
        }
        case 0x08: {  // BC2: bvf/bvt/bvfl/bvtl
          const uint8_t kind = rt & 3u;
          out.imm8 = static_cast<uint8_t>((word >> 18) & 7u);
          out.simm = sext16(word);
          out.target = branch_target(addr, out.simm);
          out.branch_likely = (kind >= 2);
          out.prefix_behavior = VfpuPrefixBehavior::Preserves;
          switch (kind) {
            case 0:
              out.op = VfpuOp::Bvf;
              return true;
            case 1:
              out.op = VfpuOp::Bvt;
              return true;
            case 2:
              out.op = VfpuOp::Bvfl;
              return true;
            case 3:
              out.op = VfpuOp::Bvtl;
              return true;
          }
          return false;
        }
        default:
          return false;
      }
    }

    case 0x32:  // lv.s
    case 0x3A:  // sv.s
      out.op = (op == 0x32) ? VfpuOp::LvS : VfpuOp::SvS;
      out.size = VfpuSize::S;
      out.gpr = rs;
      out.vt = static_cast<uint8_t>(rt | ((word & 3u) << 5));
      out.simm = sext16(word & 0xFFFCu);
      out.prefix_behavior = VfpuPrefixBehavior::Preserves;
      return true;

    case 0x35:  // lvl.q / lvr.q
    case 0x3D:  // svl.q / svr.q
      if (op == 0x35) {
        out.op = (word & 2u) ? VfpuOp::LvrQ : VfpuOp::LvlQ;
      } else {
        out.op = (word & 2u) ? VfpuOp::SvrQ : VfpuOp::SvlQ;
      }
      out.size = VfpuSize::Q;
      out.gpr = rs;
      out.vt = static_cast<uint8_t>(rt | ((word & 1u) << 5));
      out.simm = sext16(word & 0xFFFCu);
      out.prefix_behavior = VfpuPrefixBehavior::Preserves;
      return true;

    case 0x36:  // lv.q
    case 0x3E:  // sv.q
      out.op = (op == 0x36) ? VfpuOp::LvQ : VfpuOp::SvQ;
      out.size = VfpuSize::Q;
      out.gpr = rs;
      out.vt = static_cast<uint8_t>(rt | ((word & 1u) << 5));
      out.simm = sext16(word & 0xFFFCu);
      out.wb = (op == 0x3E) && ((word & 2u) != 0);
      out.prefix_behavior = VfpuPrefixBehavior::Preserves;
      return true;

    case 0x18: {  // VFPU0
      out.prefix_behavior = VfpuPrefixBehavior::Consumes;
      switch ((word >> 23) & 7u) {
        case 0:
          out.op = VfpuOp::Vadd;
          return true;
        case 1:
          out.op = VfpuOp::Vsub;
          return true;
        case 2:
          out.op = VfpuOp::Vsbn;
          return true;
        case 7:
          out.op = VfpuOp::Vdiv;
          return true;
        default:
          return false;
      }
    }

    case 0x19: {  // VFPU1
      out.prefix_behavior = VfpuPrefixBehavior::Consumes;
      switch ((word >> 23) & 7u) {
        case 0:
          out.op = VfpuOp::Vmul;
          return true;
        case 1:
          out.op = VfpuOp::Vdot;
          return true;
        case 2:
          out.op = VfpuOp::Vscl;
          return true;
        case 4:
          out.op = VfpuOp::Vhdp;
          return true;
        case 5:
          if (out.size != VfpuSize::T) return false;
          out.op = VfpuOp::Vcrs;
          return true;
        case 6:
          if (out.size != VfpuSize::P) return false;
          out.op = VfpuOp::Vdet;
          return true;
        default:
          return false;
      }
    }

    case 0x1B: {  // VFPU3
      out.prefix_behavior = VfpuPrefixBehavior::Consumes;
      switch ((word >> 23) & 7u) {
        case 0:
          out.op = VfpuOp::Vcmp;
          out.imm8 = static_cast<uint8_t>(word & 0xFu);
          return true;
        case 2:
          out.op = VfpuOp::Vmin;
          return true;
        case 3:
          out.op = VfpuOp::Vmax;
          return true;
        case 5:
          out.op = VfpuOp::Vscmp;
          return true;
        case 6:
          out.op = VfpuOp::Vsge;
          return true;
        case 7:
          out.op = VfpuOp::Vslt;
          return true;
        default:
          return false;
      }
    }

    case 0x34: {  // VFPU4Jump
      out.prefix_behavior = VfpuPrefixBehavior::Consumes;
      switch (rs) {
        case 0x00: {  // VFPU4
          switch (rt) {
            case 0x00:
              out.op = VfpuOp::Vmov;
              return true;
            case 0x01:
              out.op = VfpuOp::Vabs;
              return true;
            case 0x02:
              out.op = VfpuOp::Vneg;
              return true;
            case 0x03:
              out.op = VfpuOp::Vidt;
              return true;
            case 0x04:
              out.op = VfpuOp::Vsat0;
              return true;
            case 0x05:
              out.op = VfpuOp::Vsat1;
              return true;
            case 0x06:
              out.op = VfpuOp::Vzero;
              return true;
            case 0x07:
              out.op = VfpuOp::Vone;
              return true;
            case 0x10:
              out.op = VfpuOp::Vrcp;
              return true;
            case 0x11:
              out.op = VfpuOp::Vrsq;
              return true;
            case 0x12:
              out.op = VfpuOp::Vsin;
              return true;
            case 0x13:
              out.op = VfpuOp::Vcos;
              return true;
            case 0x14:
              out.op = VfpuOp::Vexp2;
              return true;
            case 0x15:
              out.op = VfpuOp::Vlog2;
              return true;
            case 0x16:
              out.op = VfpuOp::Vsqrt;
              return true;
            case 0x17:
              out.op = VfpuOp::Vasin;
              return true;
            case 0x18:
              out.op = VfpuOp::Vnrcp;
              return true;
            case 0x1A:
              out.op = VfpuOp::Vnsin;
              return true;
            case 0x1C:
              out.op = VfpuOp::Vrexp2;
              return true;
            default:
              return false;
          }
        }
        case 0x01: {  // VFPU7
          switch (rt) {
            case 0x00:
              out.op = VfpuOp::Vrnds;
              return true;
            case 0x01:
              out.op = VfpuOp::VrndI;
              return true;
            case 0x02:
              out.op = VfpuOp::VrndF1;
              return true;
            case 0x03:
              out.op = VfpuOp::VrndF2;
              return true;
            case 0x12:
              if (out.size != VfpuSize::P && out.size != VfpuSize::Q) return false;
              out.op = VfpuOp::Vf2h;
              return true;
            case 0x13:
              if (out.size != VfpuSize::S && out.size != VfpuSize::P) return false;
              out.op = VfpuOp::Vh2f;
              return true;
            case 0x16:
              out.op = VfpuOp::Vsbz;
              return true;
            case 0x17:
              out.op = VfpuOp::Vlgb;
              return true;
            case 0x18:
              if (out.size != VfpuSize::S) return false;
              out.op = VfpuOp::Vuc2i;
              return true;
            case 0x19:
              if (out.size != VfpuSize::S) return false;
              out.op = VfpuOp::Vc2i;
              return true;
            case 0x1A:
              if (out.size != VfpuSize::S && out.size != VfpuSize::P) return false;
              out.op = VfpuOp::Vus2i;
              return true;
            case 0x1B:
              if (out.size != VfpuSize::S && out.size != VfpuSize::P) return false;
              out.op = VfpuOp::Vs2i;
              return true;
            case 0x1C:
              if (out.size != VfpuSize::Q) return false;
              out.op = VfpuOp::Vi2uc;
              return true;
            case 0x1D:
              if (out.size != VfpuSize::Q) return false;
              out.op = VfpuOp::Vi2c;
              return true;
            case 0x1E:
              if (out.size != VfpuSize::P && out.size != VfpuSize::Q) return false;
              out.op = VfpuOp::Vi2us;
              return true;
            case 0x1F:
              if (out.size != VfpuSize::P && out.size != VfpuSize::Q) return false;
              out.op = VfpuOp::Vi2s;
              return true;
            default:
              return false;
          }
        }
        case 0x02: {  // VFPU9
          switch (rt) {
            case 0x00:
              if (out.size != VfpuSize::Q) return false;
              out.op = VfpuOp::Vsrt1;
              return true;
            case 0x01:
              if (out.size != VfpuSize::Q) return false;
              out.op = VfpuOp::Vsrt2;
              return true;
            case 0x02:
              if (out.size != VfpuSize::P && out.size != VfpuSize::Q) return false;
              out.op = VfpuOp::Vbfy1;
              return true;
            case 0x03:
              if (out.size != VfpuSize::Q) return false;
              out.op = VfpuOp::Vbfy2;
              return true;
            case 0x04:
              out.op = VfpuOp::Vocp;
              return true;
            case 0x05:
              if (out.size != VfpuSize::S && out.size != VfpuSize::P) return false;
              out.op = VfpuOp::Vsocp;
              return true;
            case 0x06:
              out.op = VfpuOp::Vfad;
              return true;
            case 0x07:
              out.op = VfpuOp::Vavg;
              return true;
            case 0x08:
              if (out.size != VfpuSize::Q) return false;
              out.op = VfpuOp::Vsrt3;
              return true;
            case 0x09:
              if (out.size != VfpuSize::Q) return false;
              out.op = VfpuOp::Vsrt4;
              return true;
            case 0x0A:
              out.op = VfpuOp::Vsgn;
              return true;
            case 0x10:
              out.op = VfpuOp::Vmfvc;
              out.size = VfpuSize::S;
              out.ctrl = static_cast<uint8_t>((word >> 8) & 0x7Fu);
              out.prefix_behavior = VfpuPrefixBehavior::Preserves;
              return true;
            case 0x11:
              out.op = VfpuOp::Vmtvc;
              out.size = VfpuSize::S;
              out.ctrl = static_cast<uint8_t>(word & 0x7Fu);
              out.prefix_behavior = (out.ctrl <= 2) ? VfpuPrefixBehavior::WritesCtrlReg : VfpuPrefixBehavior::Preserves;
              return true;
            case 0x19:
              if (out.size != VfpuSize::Q) return false;
              out.op = VfpuOp::Vt4444;
              return true;
            case 0x1A:
              if (out.size != VfpuSize::Q) return false;
              out.op = VfpuOp::Vt5551;
              return true;
            case 0x1B:
              if (out.size != VfpuSize::Q) return false;
              out.op = VfpuOp::Vt5650;
              return true;
            default:
              return false;
          }
        }
        case 0x03:
          out.op = VfpuOp::Vcst;
          out.imm8 = rt;
          return true;
        case 0x10:
          out.op = VfpuOp::Vf2in;
          out.imm8 = rt;
          return true;
        case 0x11:
          out.op = VfpuOp::Vf2iz;
          out.imm8 = rt;
          return true;
        case 0x12:
          out.op = VfpuOp::Vf2iu;
          out.imm8 = rt;
          return true;
        case 0x13:
          out.op = VfpuOp::Vf2id;
          out.imm8 = rt;
          return true;
        case 0x14:
          out.op = VfpuOp::Vi2f;
          out.imm8 = rt;
          return true;
        case 0x15: {
          const uint8_t tf = static_cast<uint8_t>((word >> 19) & 3u);
          if (tf > 1) return false;
          out.op = (tf == 0) ? VfpuOp::Vcmovt : VfpuOp::Vcmovf;
          out.imm8 = static_cast<uint8_t>((word >> 16) & 7u);
          return true;
        }
        default:
          if (rs >= 0x18) {
            out.op = VfpuOp::Vwbn;
            out.imm8 = static_cast<uint8_t>((word >> 16) & 0xFFu);
            return true;
          }
          return false;
      }
    }

    case 0x37: {  // VFPU5: vpfxs, vpfxt, vpfxd, viim.s, vfim.s
      const uint8_t sub = static_cast<uint8_t>((word >> 23) & 7u);
      switch (sub) {
        case 0:
        case 1:
          out.op = VfpuOp::Vpfxs;
          out.uimm = word & 0xFFFFFu;
          out.prefix_behavior = VfpuPrefixBehavior::SetsSpfx;
          return true;
        case 2:
        case 3:
          out.op = VfpuOp::Vpfxt;
          out.uimm = word & 0xFFFFFu;
          out.prefix_behavior = VfpuPrefixBehavior::SetsTpfx;
          return true;
        case 4:
        case 5:
          out.op = VfpuOp::Vpfxd;
          out.uimm = word & 0xFFFu;
          out.prefix_behavior = VfpuPrefixBehavior::SetsDpfx;
          return true;
        case 6:
          out.op = VfpuOp::Viim;
          out.size = VfpuSize::S;
          out.vd = out.vt;
          out.simm = sext16(word);
          out.prefix_behavior = VfpuPrefixBehavior::Consumes;
          return true;
        case 7:
          out.op = VfpuOp::Vfim;
          out.size = VfpuSize::S;
          out.vd = out.vt;
          out.uimm = word & 0xFFFFu;
          out.prefix_behavior = VfpuPrefixBehavior::Consumes;
          return true;
      }
      return false;
    }

    case 0x3C: {  // VFPU6: matrix ops, vtfm/vhtfm, vcrsp/vqmul, vrot
      out.prefix_behavior = VfpuPrefixBehavior::Consumes;
      if (rs < 4) {
        out.op = VfpuOp::Vmmul;
        return true;
      }
      if (rs < 16) {
        // vtfm2/3/4 or vhtfm2/3/4: matrix side is ((word >> 23) & 3) + 1 in [2..4].
        const uint8_t ins = static_cast<uint8_t>((word >> 23) & 3u);  // 1=2x2, 2=3x3, 3=4x4
        const VfpuSize msz = static_cast<VfpuSize>(ins + 1);
        const VfpuSize tsz = decode_vec_size(word);
        out.size = msz;
        if (static_cast<uint8_t>(tsz) == static_cast<uint8_t>(msz)) {
          out.op = VfpuOp::Vtfm;
          return true;
        }
        if (static_cast<uint8_t>(tsz) + 1 == static_cast<uint8_t>(msz)) {
          out.op = VfpuOp::Vhtfm;
          return true;
        }
        return false;
      }
      if (rs < 20) {
        out.op = VfpuOp::Vmscl;
        return true;
      }
      if (rs < 24) {
        if (out.size == VfpuSize::T) {
          out.op = VfpuOp::Vcrsp;
          return true;
        }
        if (out.size == VfpuSize::Q) {
          out.op = VfpuOp::Vqmul;
          return true;
        }
        return false;
      }
      if (rs == 28) {  // VFPUMatrix1
        switch (rt & 0x0Fu) {
          case 0:
            out.op = VfpuOp::Vmmov;
            return true;
          case 3:
            out.op = VfpuOp::Vmidt;
            return true;
          case 6:
            out.op = VfpuOp::Vmzero;
            return true;
          case 7:
            out.op = VfpuOp::Vmone;
            return true;
          default:
            return false;
        }
      }
      if (rs == 29) {
        out.op = VfpuOp::Vrot;
        out.imm8 = rt;
        return true;
      }
      return false;
    }

    case 0x3F: {  // vnop / vsync / vflush (0xFFFFxxxx preserves prefixes!)
      if ((word >> 16) != 0xFFFFu) return false;
      out.prefix_behavior = VfpuPrefixBehavior::Preserves;
      if (word == 0xFFFF0000u) {
        out.op = VfpuOp::Vnop;
        return true;
      }
      if (word == 0xFFFF0320u) {
        out.op = VfpuOp::Vsync;
        return true;
      }
      if (word == 0xFFFF040Du) {
        out.op = VfpuOp::Vflush;
        return true;
      }
      return false;
    }

    default:
      return false;
  }
}

bool decode_allegrex_vfpu(uint32_t word, uint64_t addr, MipsInsn& out) {
  VfpuDecoded v;
  if (!decode_vfpu_detailed(word, addr, v)) return false;

  out.op = MipsOp::VfpuOp;
  out.word = word;
  if (v.op == VfpuOp::Bvf || v.op == VfpuOp::Bvt || v.op == VfpuOp::Bvfl || v.op == VfpuOp::Bvtl) {
    out.has_delay_slot = true;
    out.branch_kind = BranchKind::Conditional;
    out.branch_likely = v.branch_likely;
    out.cond = v.imm8;
    out.sel = (v.op == VfpuOp::Bvt || v.op == VfpuOp::Bvtl) ? 1 : 0;
    out.target = v.target;
  }
  return true;
}

void format_allegrex_vfpu(const MipsInsn& insn, uint64_t addr, const MipsFnCtx* fn_ctx,
                          std::vector<InstructionTextToken>& t) {
  VfpuDecoded v;
  if (!decode_vfpu_detailed(insn.word, addr, v)) {
    t.emplace_back(InstructionToken, "vfpu?");
    return;
  }

  // Retrieve active prefix state for contextual disassembly annotations on VFPU compute ops!
  const VfpuPrefixState* pfx = nullptr;
  if (fn_ctx && v.prefix_behavior == VfpuPrefixBehavior::Consumes) {
    if (auto it = fn_ctx->vfpu_prefixes.find(addr); it != fn_ctx->vfpu_prefixes.end()) {
      pfx = &it->second;
    }
  }

  const uint8_t lanes = static_cast<uint8_t>(v.size);
  const bool has_s_pfx = pfx && pfx->spfx_known && pfx->spfx != VfpuPrefixState::kDefaultST;
  const bool has_t_pfx = pfx && pfx->tpfx_known && pfx->tpfx != VfpuPrefixState::kDefaultST;
  const bool has_d_pfx = pfx && pfx->dpfx_known && pfx->dpfx != VfpuPrefixState::kDefaultD;

  auto emit_vreg = [&](uint8_t reg7, VfpuSize sz, bool show_s = false, bool show_t = false) {
    t.emplace_back(RegisterToken, vfpu_vec_name(reg7, sz));
    if (show_s && has_s_pfx) {
      t.emplace_back(AnnotationToken, "[" + format_vfpu_st_prefix(pfx->spfx, static_cast<uint8_t>(sz)) + "]");
    } else if (show_t && has_t_pfx) {
      t.emplace_back(AnnotationToken, "[" + format_vfpu_st_prefix(pfx->tpfx, static_cast<uint8_t>(sz)) + "]");
    }
  };
  auto emit_mreg = [&](uint8_t reg7, VfpuSize sz) { t.emplace_back(RegisterToken, vfpu_mtx_name(reg7, sz)); };
  auto emit_d_note = [&]() {
    if (has_d_pfx) {
      t.emplace_back(AnnotationToken, "  ; D=[" + format_vfpu_d_prefix(pfx->dpfx, lanes) + "]");
    } else if (pfx && (!pfx->spfx_known || !pfx->tpfx_known || !pfx->dpfx_known)) {
      t.emplace_back(AnnotationToken, "  ; [dyn prefix]");
    }
  };

  auto emit_v1 = [&](const char* base) {
    emit_mnem(t, std::string(base) + vfpu_size_suffix(v.size));
    emit_vreg(v.vd, v.size);
    emit_d_note();
  };
  auto emit_v2 = [&](const char* base, VfpuSize dsz, VfpuSize ssz) {
    emit_mnem(t, std::string(base) + vfpu_size_suffix(v.size));
    emit_vreg(v.vd, dsz);
    emit_sep(t);
    emit_vreg(v.vs, ssz, true, false);
    emit_d_note();
  };
  auto emit_v3 = [&](const char* base, VfpuSize dsz, VfpuSize ssz, VfpuSize tsz) {
    emit_mnem(t, std::string(base) + vfpu_size_suffix(v.size));
    emit_vreg(v.vd, dsz);
    emit_sep(t);
    emit_vreg(v.vs, ssz, true, false);
    emit_sep(t);
    emit_vreg(v.vt, tsz, false, true);
    emit_d_note();
  };

  switch (v.op) {
    case VfpuOp::Mfv:
      emit_mnem(t, "mfv");
      t.emplace_back(RegisterToken, gpr_name(v.gpr));
      emit_sep(t);
      emit_vreg(v.vs, VfpuSize::S);
      break;
    case VfpuOp::Mtv:
      emit_mnem(t, "mtv");
      t.emplace_back(RegisterToken, gpr_name(v.gpr));
      emit_sep(t);
      emit_vreg(v.vd, VfpuSize::S);
      break;
    case VfpuOp::Mfvc:
      emit_mnem(t, "mfvc");
      t.emplace_back(RegisterToken, gpr_name(v.gpr));
      emit_sep(t);
      t.emplace_back(RegisterToken, vfpu_ctrl_name(v.ctrl));
      break;
    case VfpuOp::Mtvc:
      emit_mnem(t, "mtvc");
      t.emplace_back(RegisterToken, gpr_name(v.gpr));
      emit_sep(t);
      t.emplace_back(RegisterToken, vfpu_ctrl_name(v.ctrl));
      break;
    case VfpuOp::Vmfvc:
      emit_mnem(t, "vmfvc");
      emit_vreg(v.vd, VfpuSize::S);
      emit_sep(t);
      t.emplace_back(RegisterToken, vfpu_ctrl_name(v.ctrl));
      break;
    case VfpuOp::Vmtvc:
      emit_mnem(t, "vmtvc");
      emit_vreg(v.vs, VfpuSize::S);
      emit_sep(t);
      t.emplace_back(RegisterToken, vfpu_ctrl_name(v.ctrl));
      break;

    case VfpuOp::Bvf:
    case VfpuOp::Bvt:
    case VfpuOp::Bvfl:
    case VfpuOp::Bvtl: {
      const char* m =
          (v.op == VfpuOp::Bvf) ? "bvf" : (v.op == VfpuOp::Bvt ? "bvt" : (v.op == VfpuOp::Bvfl ? "bvfl" : "bvtl"));
      emit_mnem(t, m);
      t.emplace_back(IntegerToken, std::to_string(v.imm8), v.imm8);
      emit_sep(t);
      t.emplace_back(PossibleAddressToken, hex_addr(v.target), v.target);
      break;
    }

    case VfpuOp::LvS:
    case VfpuOp::SvS:
    case VfpuOp::LvQ:
    case VfpuOp::SvQ:
    case VfpuOp::LvlQ:
    case VfpuOp::LvrQ:
    case VfpuOp::SvlQ:
    case VfpuOp::SvrQ: {
      const char* m = "lv.s";
      if (v.op == VfpuOp::SvS)
        m = "sv.s";
      else if (v.op == VfpuOp::LvQ)
        m = "lv.q";
      else if (v.op == VfpuOp::SvQ)
        m = "sv.q";
      else if (v.op == VfpuOp::LvlQ)
        m = "lvl.q";
      else if (v.op == VfpuOp::LvrQ)
        m = "lvr.q";
      else if (v.op == VfpuOp::SvlQ)
        m = "svl.q";
      else if (v.op == VfpuOp::SvrQ)
        m = "svr.q";
      emit_mnem(t, m);
      emit_vreg(v.vt, v.size);
      emit_sep(t);
      t.emplace_back(IntegerToken, hex_s32(v.simm), static_cast<uint64_t>(static_cast<int64_t>(v.simm)));
      t.emplace_back(BeginMemoryOperandToken, "(");
      t.emplace_back(RegisterToken, gpr_name(v.gpr));
      t.emplace_back(EndMemoryOperandToken, ")");
      if (v.wb) {
        emit_sep(t);
        t.emplace_back(KeywordToken, "wb");
      }
      break;
    }

    case VfpuOp::Vpfxs:
      emit_mnem(t, "vpfxs");
      t.emplace_back(TextToken, "[" + format_vfpu_st_prefix(v.uimm, 4) + "]");
      break;
    case VfpuOp::Vpfxt:
      emit_mnem(t, "vpfxt");
      t.emplace_back(TextToken, "[" + format_vfpu_st_prefix(v.uimm, 4) + "]");
      break;
    case VfpuOp::Vpfxd:
      emit_mnem(t, "vpfxd");
      t.emplace_back(TextToken, "[" + format_vfpu_d_prefix(v.uimm, 4) + "]");
      break;
    case VfpuOp::Viim:
      emit_mnem(t, "viim.s");
      emit_vreg(v.vd, VfpuSize::S);
      emit_sep(t);
      t.emplace_back(IntegerToken, hex_s32(v.simm), static_cast<uint64_t>(static_cast<int64_t>(v.simm)));
      emit_d_note();
      break;
    case VfpuOp::Vfim: {
      char buf[48];
      std::snprintf(buf, sizeof(buf), "%.7g", static_cast<double>(vfpu_half_to_float(static_cast<uint16_t>(v.uimm))));
      emit_mnem(t, "vfim.s");
      emit_vreg(v.vd, VfpuSize::S);
      emit_sep(t);
      t.emplace_back(FloatingPointToken, buf, v.uimm);
      emit_d_note();
      break;
    }

    case VfpuOp::Vnop:
      t.emplace_back(InstructionToken, "vnop");
      break;
    case VfpuOp::Vsync:
      t.emplace_back(InstructionToken, "vsync");
      break;
    case VfpuOp::Vflush:
      t.emplace_back(InstructionToken, "vflush");
      break;

    // VFPU0
    case VfpuOp::Vadd:
      emit_v3("vadd", v.size, v.size, v.size);
      break;
    case VfpuOp::Vsub:
      emit_v3("vsub", v.size, v.size, v.size);
      break;
    case VfpuOp::Vsbn:
      emit_v3("vsbn", v.size, v.size, v.size);
      break;
    case VfpuOp::Vdiv:
      emit_v3("vdiv", v.size, v.size, v.size);
      break;

    // VFPU1
    case VfpuOp::Vmul:
      emit_v3("vmul", v.size, v.size, v.size);
      break;
    case VfpuOp::Vdot:
      emit_v3("vdot", VfpuSize::S, v.size, v.size);
      break;
    case VfpuOp::Vscl:
      emit_v3("vscl", v.size, v.size, VfpuSize::S);
      break;
    case VfpuOp::Vhdp:
      emit_v3("vhdp", VfpuSize::S, v.size, v.size);
      break;
    case VfpuOp::Vcrs:
      emit_v3("vcrs", v.size, v.size, v.size);
      break;
    case VfpuOp::Vdet:
      emit_v3("vdet", VfpuSize::S, v.size, v.size);
      break;

    // VFPU3
    case VfpuOp::Vcmp:
      emit_mnem(t, std::string("vcmp") + vfpu_size_suffix(v.size));
      t.emplace_back(KeywordToken, vcmp_cond_name(v.imm8));
      emit_sep(t);
      emit_vreg(v.vs, v.size, true, false);
      emit_sep(t);
      emit_vreg(v.vt, v.size, false, true);
      break;
    case VfpuOp::Vmin:
      emit_v3("vmin", v.size, v.size, v.size);
      break;
    case VfpuOp::Vmax:
      emit_v3("vmax", v.size, v.size, v.size);
      break;
    case VfpuOp::Vscmp:
      emit_v3("vscmp", v.size, v.size, v.size);
      break;
    case VfpuOp::Vsge:
      emit_v3("vsge", v.size, v.size, v.size);
      break;
    case VfpuOp::Vslt:
      emit_v3("vslt", v.size, v.size, v.size);
      break;

    // VFPU4
    case VfpuOp::Vmov:
      emit_v2("vmov", v.size, v.size);
      break;
    case VfpuOp::Vabs:
      emit_v2("vabs", v.size, v.size);
      break;
    case VfpuOp::Vneg:
      emit_v2("vneg", v.size, v.size);
      break;
    case VfpuOp::Vidt:
      emit_v1("vidt");
      break;
    case VfpuOp::Vsat0:
      emit_v2("vsat0", v.size, v.size);
      break;
    case VfpuOp::Vsat1:
      emit_v2("vsat1", v.size, v.size);
      break;
    case VfpuOp::Vzero:
      emit_v1("vzero");
      break;
    case VfpuOp::Vone:
      emit_v1("vone");
      break;
    case VfpuOp::Vrcp:
      emit_v2("vrcp", v.size, v.size);
      break;
    case VfpuOp::Vrsq:
      emit_v2("vrsq", v.size, v.size);
      break;
    case VfpuOp::Vsin:
      emit_v2("vsin", v.size, v.size);
      break;
    case VfpuOp::Vcos:
      emit_v2("vcos", v.size, v.size);
      break;
    case VfpuOp::Vexp2:
      emit_v2("vexp2", v.size, v.size);
      break;
    case VfpuOp::Vlog2:
      emit_v2("vlog2", v.size, v.size);
      break;
    case VfpuOp::Vsqrt:
      emit_v2("vsqrt", v.size, v.size);
      break;
    case VfpuOp::Vasin:
      emit_v2("vasin", v.size, v.size);
      break;
    case VfpuOp::Vnrcp:
      emit_v2("vnrcp", v.size, v.size);
      break;
    case VfpuOp::Vnsin:
      emit_v2("vnsin", v.size, v.size);
      break;
    case VfpuOp::Vrexp2:
      emit_v2("vrexp2", v.size, v.size);
      break;

    // VFPU7
    case VfpuOp::Vrnds:
      emit_mnem(t, "vrnds.s");
      emit_vreg(v.vs, VfpuSize::S);
      break;
    case VfpuOp::VrndI:
      emit_v1("vrndi");
      break;
    case VfpuOp::VrndF1:
      emit_v1("vrndf1");
      break;
    case VfpuOp::VrndF2:
      emit_v1("vrndf2");
      break;
    case VfpuOp::Vf2h:
      emit_v2("vf2h", half_size(v.size), v.size);
      break;
    case VfpuOp::Vh2f:
      emit_v2("vh2f", double_size(v.size), v.size);
      break;
    case VfpuOp::Vsbz:
      emit_v2("vsbz", v.size, v.size);
      break;
    case VfpuOp::Vlgb:
      emit_v2("vlgb", v.size, v.size);
      break;
    case VfpuOp::Vuc2i:
      emit_v2("vuc2i", VfpuSize::Q, VfpuSize::S);
      break;
    case VfpuOp::Vc2i:
      emit_v2("vc2i", VfpuSize::Q, VfpuSize::S);
      break;
    case VfpuOp::Vus2i:
      emit_v2("vus2i", double_size(v.size), v.size);
      break;
    case VfpuOp::Vs2i:
      emit_v2("vs2i", double_size(v.size), v.size);
      break;
    case VfpuOp::Vi2uc:
      emit_v2("vi2uc", VfpuSize::S, VfpuSize::Q);
      break;
    case VfpuOp::Vi2c:
      emit_v2("vi2c", VfpuSize::S, VfpuSize::Q);
      break;
    case VfpuOp::Vi2us:
      emit_v2("vi2us", half_size(v.size), v.size);
      break;
    case VfpuOp::Vi2s:
      emit_v2("vi2s", half_size(v.size), v.size);
      break;

    // VFPU9
    case VfpuOp::Vsrt1:
      emit_v2("vsrt1", v.size, v.size);
      break;
    case VfpuOp::Vsrt2:
      emit_v2("vsrt2", v.size, v.size);
      break;
    case VfpuOp::Vsrt3:
      emit_v2("vsrt3", v.size, v.size);
      break;
    case VfpuOp::Vsrt4:
      emit_v2("vsrt4", v.size, v.size);
      break;
    case VfpuOp::Vbfy1:
      emit_v2("vbfy1", v.size, v.size);
      break;
    case VfpuOp::Vbfy2:
      emit_v2("vbfy2", v.size, v.size);
      break;
    case VfpuOp::Vocp:
      emit_v2("vocp", v.size, v.size);
      break;
    case VfpuOp::Vsocp:
      emit_v2("vsocp", double_size(v.size), v.size);
      break;
    case VfpuOp::Vfad:
      emit_v2("vfad", VfpuSize::S, v.size);
      break;
    case VfpuOp::Vavg:
      emit_v2("vavg", VfpuSize::S, v.size);
      break;
    case VfpuOp::Vsgn:
      emit_v2("vsgn", v.size, v.size);
      break;
    case VfpuOp::Vt4444:
      emit_v2("vt4444", half_size(v.size), v.size);
      break;
    case VfpuOp::Vt5551:
      emit_v2("vt5551", half_size(v.size), v.size);
      break;
    case VfpuOp::Vt5650:
      emit_v2("vt5650", half_size(v.size), v.size);
      break;

    // VFPU4Jump direct
    case VfpuOp::Vcst:
      emit_mnem(t, std::string("vcst") + vfpu_size_suffix(v.size));
      emit_vreg(v.vd, v.size);
      emit_sep(t);
      t.emplace_back(KeywordToken, vcst_name(v.imm8));
      emit_d_note();
      break;
    case VfpuOp::Vf2in:
    case VfpuOp::Vf2iz:
    case VfpuOp::Vf2iu:
    case VfpuOp::Vf2id:
    case VfpuOp::Vi2f: {
      const char* m = "vf2in";
      if (v.op == VfpuOp::Vf2iz)
        m = "vf2iz";
      else if (v.op == VfpuOp::Vf2iu)
        m = "vf2iu";
      else if (v.op == VfpuOp::Vf2id)
        m = "vf2id";
      else if (v.op == VfpuOp::Vi2f)
        m = "vi2f";
      emit_mnem(t, std::string(m) + vfpu_size_suffix(v.size));
      emit_vreg(v.vd, v.size);
      emit_sep(t);
      emit_vreg(v.vs, v.size, true, false);
      emit_sep(t);
      t.emplace_back(IntegerToken, std::to_string(v.imm8), v.imm8);
      emit_d_note();
      break;
    }
    case VfpuOp::Vcmovt:
    case VfpuOp::Vcmovf:
      emit_mnem(t, std::string(v.op == VfpuOp::Vcmovt ? "vcmovt" : "vcmovf") + vfpu_size_suffix(v.size));
      emit_vreg(v.vd, v.size, false, true);
      emit_sep(t);
      emit_vreg(v.vs, v.size, true, false);
      emit_sep(t);
      t.emplace_back(IntegerToken, std::to_string(v.imm8), v.imm8);
      emit_d_note();
      break;
    case VfpuOp::Vwbn:
      emit_mnem(t, std::string("vwbn") + vfpu_size_suffix(v.size));
      emit_vreg(v.vd, v.size);
      emit_sep(t);
      emit_vreg(v.vs, v.size, true, false);
      emit_sep(t);
      t.emplace_back(IntegerToken, std::to_string(v.imm8), v.imm8);
      emit_d_note();
      break;

    // VFPU6
    case VfpuOp::Vmmul:
      // Hardware flips vs ^ 0x20 (Xpose) in vmmul encoding/disassembly!
      emit_mnem(t, std::string("vmmul") + vfpu_size_suffix(v.size));
      emit_mreg(v.vd, v.size);
      emit_sep(t);
      emit_mreg(static_cast<uint8_t>(v.vs ^ 0x20u), v.size);
      emit_sep(t);
      emit_mreg(v.vt, v.size);
      emit_d_note();
      break;
    case VfpuOp::Vtfm:
    case VfpuOp::Vhtfm: {
      // vtfm/vhtfm do NOT flip vs!
      const std::string m = std::string(v.op == VfpuOp::Vhtfm ? "vhtfm" : "vtfm") +
                            std::to_string(static_cast<unsigned>(v.size)) + vfpu_size_suffix(v.size);
      emit_mnem(t, m);
      emit_vreg(v.vd, v.size);
      emit_sep(t);
      emit_mreg(v.vs, v.size);
      emit_sep(t);
      emit_vreg(v.vt, v.size);
      emit_d_note();
      break;
    }
    case VfpuOp::Vmscl:
      emit_mnem(t, std::string("vmscl") + vfpu_size_suffix(v.size));
      emit_mreg(v.vd, v.size);
      emit_sep(t);
      emit_mreg(v.vs, v.size);
      emit_sep(t);
      emit_vreg(v.vt, VfpuSize::S);
      emit_d_note();
      break;
    case VfpuOp::Vcrsp:
      emit_v3("vcrsp", VfpuSize::T, VfpuSize::T, VfpuSize::T);
      break;
    case VfpuOp::Vqmul:
      emit_v3("vqmul", VfpuSize::Q, VfpuSize::Q, VfpuSize::Q);
      break;
    case VfpuOp::Vmmov:
      emit_mnem(t, std::string("vmmov") + vfpu_size_suffix(v.size));
      emit_mreg(v.vd, v.size);
      emit_sep(t);
      emit_mreg(v.vs, v.size);
      emit_d_note();
      break;
    case VfpuOp::Vmidt:
    case VfpuOp::Vmzero:
    case VfpuOp::Vmone: {
      const char* m = (v.op == VfpuOp::Vmidt) ? "vmidt" : (v.op == VfpuOp::Vmzero ? "vmzero" : "vmone");
      emit_mnem(t, std::string(m) + vfpu_size_suffix(v.size));
      emit_mreg(v.vd, v.size);
      emit_d_note();
      break;
    }
    case VfpuOp::Vrot: {
      const bool neg_sin = (v.imm8 & 0x10u) != 0;
      const uint8_t sin_lane = (v.imm8 >> 2) & 3u;
      const uint8_t cos_lane = v.imm8 & 3u;
      char c[4] = {'0', '0', '0', '0'};
      if (sin_lane == cos_lane) {
        c[0] = c[1] = c[2] = c[3] = 's';
      }
      c[sin_lane] = 's';
      c[cos_lane] = 'c';
      std::string rot = "[";
      for (uint8_t i = 0; i < lanes; ++i) {
        if (i > 0) rot += ',';
        if (c[i] == 's' && neg_sin) rot += '-';
        rot += c[i];
      }
      rot += ']';
      emit_mnem(t, std::string("vrot") + vfpu_size_suffix(v.size));
      emit_vreg(v.vd, v.size);
      emit_sep(t);
      emit_vreg(v.vs, VfpuSize::S, true, false);
      emit_sep(t);
      t.emplace_back(TextToken, rot);
      emit_d_note();
      break;
    }
    default:
      t.emplace_back(InstructionToken, "vfpu?");
      break;
  }
}

}  // namespace ps2psp::mips
