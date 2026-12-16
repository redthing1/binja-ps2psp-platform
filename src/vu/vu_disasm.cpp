#include <cstdio>
#include <cstring>
#include <string>

#include "util.hpp"
#include "vu/vu_types.hpp"

using namespace BinaryNinja;

namespace ps2psp::vu {

namespace {

std::string vf_name(uint8_t n) {
  char buf[8];
  std::snprintf(buf, sizeof(buf), "vf%02u", static_cast<unsigned>(n & 31u));
  return buf;
}

std::string vi_name(uint8_t n) {
  char buf[8];
  std::snprintf(buf, sizeof(buf), "vi%02u", static_cast<unsigned>(n & 15u));
  return buf;
}

char lane_ch(uint8_t l) {
  static constexpr char kL[4] = {'x', 'y', 'z', 'w'};
  return kL[l & 3u];
}

std::string dest_dot(uint8_t d) {
  std::string s = ".";
  if (d & 8u) s += 'x';
  if (d & 4u) s += 'y';
  if (d & 2u) s += 'z';
  if (d & 1u) s += 'w';
  return (s.size() > 1) ? s : "";
}

void tok_comma(std::vector<InstructionTextToken>& t) { t.emplace_back(OperandSeparatorToken, ", "); }
void tok_vf(std::vector<InstructionTextToken>& t, uint8_t n) { t.emplace_back(RegisterToken, vf_name(n)); }
void tok_vf_bc(std::vector<InstructionTextToken>& t, uint8_t n, uint8_t bc) {
  t.emplace_back(RegisterToken, vf_name(n) + "." + lane_ch(bc));
}
void tok_vi(std::vector<InstructionTextToken>& t, uint8_t n) { t.emplace_back(RegisterToken, vi_name(n)); }

void format_upper(const VuUpperInsn& u, std::vector<InstructionTextToken>& t) {
  // Emit upper packet flag prefix when non-empty (excluding I which is shown via `loi`).
  std::string flags;
  if (u.e_bit) flags += 'E';
  if (u.m_bit) flags += 'M';
  if (u.d_bit) flags += 'D';
  if (u.t_bit) flags += 'T';
  if (!flags.empty()) {
    t.emplace_back(AnnotationToken, "[" + flags + "] ");
  }

  const std::string ds = dest_dot(u.dest);
  auto emit_3 = [&](const char* base) {
    t.emplace_back(InstructionToken, std::string(base) + ds);
    t.emplace_back(TextToken, " ");
    tok_vf(t, u.fd);
    tok_comma(t);
    tok_vf(t, u.fs);
    tok_comma(t);
    tok_vf(t, u.ft);
  };
  auto emit_bc = [&](const char* base) {
    t.emplace_back(InstructionToken, std::string(base) + lane_ch(u.bc) + ds);
    t.emplace_back(TextToken, " ");
    tok_vf(t, u.fd);
    tok_comma(t);
    tok_vf(t, u.fs);
    tok_comma(t);
    tok_vf_bc(t, u.ft, u.bc);
  };
  auto emit_iq = [&](const char* base, const char* reg) {
    t.emplace_back(InstructionToken, std::string(base) + ds);
    t.emplace_back(TextToken, " ");
    tok_vf(t, u.fd);
    tok_comma(t);
    tok_vf(t, u.fs);
    tok_comma(t);
    t.emplace_back(RegisterToken, reg);
  };
  auto emit_a3 = [&](const char* base) {
    t.emplace_back(InstructionToken, std::string(base) + ds);
    t.emplace_back(TextToken, " ");
    t.emplace_back(RegisterToken, "acc");
    tok_comma(t);
    tok_vf(t, u.fs);
    tok_comma(t);
    tok_vf(t, u.ft);
  };
  auto emit_abc = [&](const char* base) {
    t.emplace_back(InstructionToken, std::string(base) + lane_ch(u.bc) + ds);
    t.emplace_back(TextToken, " ");
    t.emplace_back(RegisterToken, "acc");
    tok_comma(t);
    tok_vf(t, u.fs);
    tok_comma(t);
    tok_vf_bc(t, u.ft, u.bc);
  };
  auto emit_aiq = [&](const char* base, const char* reg) {
    t.emplace_back(InstructionToken, std::string(base) + ds);
    t.emplace_back(TextToken, " ");
    t.emplace_back(RegisterToken, "acc");
    tok_comma(t);
    tok_vf(t, u.fs);
    tok_comma(t);
    t.emplace_back(RegisterToken, reg);
  };
  auto emit_cv = [&](const char* base) {
    t.emplace_back(InstructionToken, std::string(base) + ds);
    t.emplace_back(TextToken, " ");
    tok_vf(t, u.ft);
    tok_comma(t);
    tok_vf(t, u.fs);
  };

  switch (u.op) {
    case VuUpperOp::Nop:
      t.emplace_back(InstructionToken, "nop");
      break;
    case VuUpperOp::Add:
      emit_3("add");
      break;
    case VuUpperOp::AddBc:
      emit_bc("add");
      break;
    case VuUpperOp::AddI:
      emit_iq("addi", "I");
      break;
    case VuUpperOp::AddQ:
      emit_iq("addq", "Q");
      break;
    case VuUpperOp::Sub:
      emit_3("sub");
      break;
    case VuUpperOp::SubBc:
      emit_bc("sub");
      break;
    case VuUpperOp::SubI:
      emit_iq("subi", "I");
      break;
    case VuUpperOp::SubQ:
      emit_iq("subq", "Q");
      break;
    case VuUpperOp::Mul:
      emit_3("mul");
      break;
    case VuUpperOp::MulBc:
      emit_bc("mul");
      break;
    case VuUpperOp::MulI:
      emit_iq("muli", "I");
      break;
    case VuUpperOp::MulQ:
      emit_iq("mulq", "Q");
      break;
    case VuUpperOp::Madd:
      emit_3("madd");
      break;
    case VuUpperOp::MaddBc:
      emit_bc("madd");
      break;
    case VuUpperOp::MaddI:
      emit_iq("maddi", "I");
      break;
    case VuUpperOp::MaddQ:
      emit_iq("maddq", "Q");
      break;
    case VuUpperOp::Msub:
      emit_3("msub");
      break;
    case VuUpperOp::MsubBc:
      emit_bc("msub");
      break;
    case VuUpperOp::MsubI:
      emit_iq("msubi", "I");
      break;
    case VuUpperOp::MsubQ:
      emit_iq("msubq", "Q");
      break;
    case VuUpperOp::Max:
      emit_3("max");
      break;
    case VuUpperOp::MaxBc:
      emit_bc("max");
      break;
    case VuUpperOp::MaxI:
      emit_iq("maxi", "I");
      break;
    case VuUpperOp::Mini:
      emit_3("mini");
      break;
    case VuUpperOp::MiniBc:
      emit_bc("mini");
      break;
    case VuUpperOp::MiniI:
      emit_iq("minii", "I");
      break;
    case VuUpperOp::Opmsub:
      t.emplace_back(InstructionToken, "opmsub.xyz");
      t.emplace_back(TextToken, " ");
      tok_vf(t, u.fd);
      tok_comma(t);
      tok_vf(t, u.fs);
      tok_comma(t);
      tok_vf(t, u.ft);
      break;
    case VuUpperOp::Adda:
      emit_a3("adda");
      break;
    case VuUpperOp::AddaBc:
      emit_abc("adda");
      break;
    case VuUpperOp::AddaI:
      emit_aiq("addai", "I");
      break;
    case VuUpperOp::AddaQ:
      emit_aiq("addaq", "Q");
      break;
    case VuUpperOp::Suba:
      emit_a3("suba");
      break;
    case VuUpperOp::SubaBc:
      emit_abc("suba");
      break;
    case VuUpperOp::SubaI:
      emit_aiq("subai", "I");
      break;
    case VuUpperOp::SubaQ:
      emit_aiq("subaq", "Q");
      break;
    case VuUpperOp::Mula:
      emit_a3("mula");
      break;
    case VuUpperOp::MulaBc:
      emit_abc("mula");
      break;
    case VuUpperOp::MulaI:
      emit_aiq("mulai", "I");
      break;
    case VuUpperOp::MulaQ:
      emit_aiq("mulaq", "Q");
      break;
    case VuUpperOp::Madda:
      emit_a3("madda");
      break;
    case VuUpperOp::MaddaBc:
      emit_abc("madda");
      break;
    case VuUpperOp::MaddaI:
      emit_aiq("maddai", "I");
      break;
    case VuUpperOp::MaddaQ:
      emit_aiq("maddaq", "Q");
      break;
    case VuUpperOp::Msuba:
      emit_a3("msuba");
      break;
    case VuUpperOp::MsubaBc:
      emit_abc("msuba");
      break;
    case VuUpperOp::MsubaI:
      emit_aiq("msubai", "I");
      break;
    case VuUpperOp::MsubaQ:
      emit_aiq("msubaq", "Q");
      break;
    case VuUpperOp::Opmula:
      t.emplace_back(InstructionToken, "opmula.xyz");
      t.emplace_back(TextToken, " ");
      t.emplace_back(RegisterToken, "acc");
      tok_comma(t);
      tok_vf(t, u.fs);
      tok_comma(t);
      tok_vf(t, u.ft);
      break;
    case VuUpperOp::Abs:
      emit_cv("abs");
      break;
    case VuUpperOp::Clipw:
      t.emplace_back(InstructionToken, "clipw.xyz");
      t.emplace_back(TextToken, " ");
      tok_vf(t, u.fs);
      tok_comma(t);
      tok_vf_bc(t, u.ft, 3);
      break;
    case VuUpperOp::Itof0:
      emit_cv("itof0");
      break;
    case VuUpperOp::Itof4:
      emit_cv("itof4");
      break;
    case VuUpperOp::Itof12:
      emit_cv("itof12");
      break;
    case VuUpperOp::Itof15:
      emit_cv("itof15");
      break;
    case VuUpperOp::Ftoi0:
      emit_cv("ftoi0");
      break;
    case VuUpperOp::Ftoi4:
      emit_cv("ftoi4");
      break;
    case VuUpperOp::Ftoi12:
      emit_cv("ftoi12");
      break;
    case VuUpperOp::Ftoi15:
      emit_cv("ftoi15");
      break;
    default:
      t.emplace_back(InstructionToken, "?upper");
      break;
  }
}

void format_lower(const VuLowerInsn& l, std::vector<InstructionTextToken>& t) {
  const std::string ds = dest_dot(l.dest);
  auto emit_i3 = [&](const char* mnem) {
    t.emplace_back(InstructionToken, mnem);
    t.emplace_back(TextToken, " ");
    tok_vi(t, l.id);
    tok_comma(t);
    tok_vi(t, l.is);
    tok_comma(t);
    tok_vi(t, l.it);
  };
  auto emit_efu_vec = [&](const char* mnem) {
    t.emplace_back(InstructionToken, mnem);
    t.emplace_back(TextToken, " ");
    t.emplace_back(RegisterToken, "P");
    tok_comma(t);
    tok_vf(t, l.is);
  };
  auto emit_efu_scalar = [&](const char* mnem) {
    t.emplace_back(InstructionToken, mnem);
    t.emplace_back(TextToken, " ");
    t.emplace_back(RegisterToken, "P");
    tok_comma(t);
    tok_vf_bc(t, l.is, l.fsf);
  };

  switch (l.op) {
    case VuLowerOp::Nop:
      t.emplace_back(InstructionToken, "nop");
      break;
    case VuLowerOp::Loi: {
      float fval = 0.0f;
      std::memcpy(&fval, &l.uimm, sizeof(fval));
      char buf[48];
      std::snprintf(buf, sizeof(buf), "%.7g", static_cast<double>(fval));
      t.emplace_back(InstructionToken, "loi");
      t.emplace_back(TextToken, " ");
      t.emplace_back(FloatingPointToken, buf, l.uimm);
      break;
    }
    case VuLowerOp::Move:
    case VuLowerOp::Mr32:
      t.emplace_back(InstructionToken, std::string(l.op == VuLowerOp::Move ? "move" : "mr32") + ds);
      t.emplace_back(TextToken, " ");
      tok_vf(t, l.it);
      tok_comma(t);
      tok_vf(t, l.is);
      break;
    case VuLowerOp::Mfir:
      t.emplace_back(InstructionToken, "mfir" + ds);
      t.emplace_back(TextToken, " ");
      tok_vf(t, l.it);
      tok_comma(t);
      tok_vi(t, l.is);
      break;
    case VuLowerOp::Mtir:
      t.emplace_back(InstructionToken, "mtir");
      t.emplace_back(TextToken, " ");
      tok_vi(t, l.it);
      tok_comma(t);
      tok_vf_bc(t, l.is, l.fsf);
      break;
    case VuLowerOp::Lq:
      t.emplace_back(InstructionToken, "lq" + ds);
      t.emplace_back(TextToken, " ");
      tok_vf(t, l.it);
      tok_comma(t);
      t.emplace_back(IntegerToken, hex_s32(l.simm), static_cast<uint64_t>(static_cast<int64_t>(l.simm)));
      t.emplace_back(BeginMemoryOperandToken, "(");
      tok_vi(t, l.is);
      t.emplace_back(EndMemoryOperandToken, ")");
      break;
    case VuLowerOp::Sq:
      t.emplace_back(InstructionToken, "sq" + ds);
      t.emplace_back(TextToken, " ");
      tok_vf(t, l.is);
      tok_comma(t);
      t.emplace_back(IntegerToken, hex_s32(l.simm), static_cast<uint64_t>(static_cast<int64_t>(l.simm)));
      t.emplace_back(BeginMemoryOperandToken, "(");
      tok_vi(t, l.it);
      t.emplace_back(EndMemoryOperandToken, ")");
      break;
    case VuLowerOp::Lqi:
    case VuLowerOp::Lqd:
      t.emplace_back(InstructionToken, std::string(l.op == VuLowerOp::Lqi ? "lqi" : "lqd") + ds);
      t.emplace_back(TextToken, " ");
      tok_vf(t, l.it);
      tok_comma(t);
      t.emplace_back(BeginMemoryOperandToken, l.op == VuLowerOp::Lqd ? "(--" : "(");
      tok_vi(t, l.is);
      t.emplace_back(EndMemoryOperandToken, l.op == VuLowerOp::Lqi ? "++)" : ")");
      break;
    case VuLowerOp::Sqi:
    case VuLowerOp::Sqd:
      t.emplace_back(InstructionToken, std::string(l.op == VuLowerOp::Sqi ? "sqi" : "sqd") + ds);
      t.emplace_back(TextToken, " ");
      tok_vf(t, l.is);
      tok_comma(t);
      t.emplace_back(BeginMemoryOperandToken, l.op == VuLowerOp::Sqd ? "(--" : "(");
      tok_vi(t, l.it);
      t.emplace_back(EndMemoryOperandToken, l.op == VuLowerOp::Sqi ? "++)" : ")");
      break;
    case VuLowerOp::Ilw:
    case VuLowerOp::Isw:
      t.emplace_back(InstructionToken, std::string(l.op == VuLowerOp::Ilw ? "ilw" : "isw") + ds);
      t.emplace_back(TextToken, " ");
      tok_vi(t, l.it);
      tok_comma(t);
      t.emplace_back(IntegerToken, hex_s32(l.simm), static_cast<uint64_t>(static_cast<int64_t>(l.simm)));
      t.emplace_back(BeginMemoryOperandToken, "(");
      tok_vi(t, l.is);
      t.emplace_back(EndMemoryOperandToken, ")");
      break;
    case VuLowerOp::Ilwr:
    case VuLowerOp::Iswr:
      t.emplace_back(InstructionToken, std::string(l.op == VuLowerOp::Ilwr ? "ilwr" : "iswr") + ds);
      t.emplace_back(TextToken, " ");
      tok_vi(t, l.it);
      tok_comma(t);
      t.emplace_back(BeginMemoryOperandToken, "(");
      tok_vi(t, l.is);
      t.emplace_back(EndMemoryOperandToken, ")");
      break;
    case VuLowerOp::Iadd:
      emit_i3("iadd");
      break;
    case VuLowerOp::Isub:
      emit_i3("isub");
      break;
    case VuLowerOp::Iand:
      emit_i3("iand");
      break;
    case VuLowerOp::Ior:
      emit_i3("ior");
      break;
    case VuLowerOp::Iaddi:
      t.emplace_back(InstructionToken, "iaddi");
      t.emplace_back(TextToken, " ");
      tok_vi(t, l.it);
      tok_comma(t);
      tok_vi(t, l.is);
      tok_comma(t);
      t.emplace_back(IntegerToken, hex_s32(l.simm), static_cast<uint64_t>(static_cast<int64_t>(l.simm)));
      break;
    case VuLowerOp::Iaddiu:
    case VuLowerOp::Isubiu:
      t.emplace_back(InstructionToken, l.op == VuLowerOp::Iaddiu ? "iaddiu" : "isubiu");
      t.emplace_back(TextToken, " ");
      tok_vi(t, l.it);
      tok_comma(t);
      tok_vi(t, l.is);
      tok_comma(t);
      t.emplace_back(IntegerToken, hex_u32(l.uimm), l.uimm);
      break;
    case VuLowerOp::Div:
    case VuLowerOp::Rsqrt:
      t.emplace_back(InstructionToken, l.op == VuLowerOp::Div ? "div" : "rsqrt");
      t.emplace_back(TextToken, " ");
      t.emplace_back(RegisterToken, "Q");
      tok_comma(t);
      tok_vf_bc(t, l.is, l.fsf);
      tok_comma(t);
      tok_vf_bc(t, l.it, l.ftf);
      break;
    case VuLowerOp::Sqrt:
      t.emplace_back(InstructionToken, "sqrt");
      t.emplace_back(TextToken, " ");
      t.emplace_back(RegisterToken, "Q");
      tok_comma(t);
      tok_vf_bc(t, l.it, l.ftf);
      break;
    case VuLowerOp::Waitq:
      t.emplace_back(InstructionToken, "waitq");
      break;
    case VuLowerOp::Waitp:
      t.emplace_back(InstructionToken, "waitp");
      break;
    case VuLowerOp::Rnext:
    case VuLowerOp::Rget:
      t.emplace_back(InstructionToken, std::string(l.op == VuLowerOp::Rnext ? "rnext" : "rget") + ds);
      t.emplace_back(TextToken, " ");
      tok_vf(t, l.it);
      tok_comma(t);
      t.emplace_back(RegisterToken, "R");
      break;
    case VuLowerOp::Rinit:
    case VuLowerOp::Rxor:
      t.emplace_back(InstructionToken, l.op == VuLowerOp::Rinit ? "rinit" : "rxor");
      t.emplace_back(TextToken, " ");
      t.emplace_back(RegisterToken, "R");
      tok_comma(t);
      tok_vf_bc(t, l.is, l.fsf);
      break;
    case VuLowerOp::Fcset:
      t.emplace_back(InstructionToken, "fcset");
      t.emplace_back(TextToken, " ");
      t.emplace_back(IntegerToken, hex_u32(l.uimm), l.uimm);
      break;
    case VuLowerOp::Fceq:
    case VuLowerOp::Fcand:
    case VuLowerOp::Fcor: {
      const char* m = (l.op == VuLowerOp::Fceq) ? "fceq" : (l.op == VuLowerOp::Fcand ? "fcand" : "fcor");
      t.emplace_back(InstructionToken, m);
      t.emplace_back(TextToken, " ");
      tok_vi(t, 1);
      tok_comma(t);
      t.emplace_back(IntegerToken, hex_u32(l.uimm), l.uimm);
      break;
    }
    case VuLowerOp::Fcget:
      t.emplace_back(InstructionToken, "fcget");
      t.emplace_back(TextToken, " ");
      tok_vi(t, l.it);
      break;
    case VuLowerOp::Fsset:
      t.emplace_back(InstructionToken, "fsset");
      t.emplace_back(TextToken, " ");
      t.emplace_back(IntegerToken, hex_u32(l.uimm), l.uimm);
      break;
    case VuLowerOp::Fseq:
    case VuLowerOp::Fsand:
    case VuLowerOp::Fsor: {
      const char* m = (l.op == VuLowerOp::Fseq) ? "fseq" : (l.op == VuLowerOp::Fsand ? "fsand" : "fsor");
      t.emplace_back(InstructionToken, m);
      t.emplace_back(TextToken, " ");
      tok_vi(t, l.it);
      tok_comma(t);
      t.emplace_back(IntegerToken, hex_u32(l.uimm), l.uimm);
      break;
    }
    case VuLowerOp::Fmeq:
    case VuLowerOp::Fmand:
    case VuLowerOp::Fmor: {
      const char* m = (l.op == VuLowerOp::Fmeq) ? "fmeq" : (l.op == VuLowerOp::Fmand ? "fmand" : "fmor");
      t.emplace_back(InstructionToken, m);
      t.emplace_back(TextToken, " ");
      tok_vi(t, l.it);
      tok_comma(t);
      tok_vi(t, l.is);
      break;
    }
    case VuLowerOp::B:
      t.emplace_back(InstructionToken, "b");
      t.emplace_back(TextToken, " ");
      t.emplace_back(PossibleAddressToken, hex_addr(l.target), l.target);
      break;
    case VuLowerOp::Bal:
      t.emplace_back(InstructionToken, "bal");
      t.emplace_back(TextToken, " ");
      tok_vi(t, l.it);
      tok_comma(t);
      t.emplace_back(PossibleAddressToken, hex_addr(l.target), l.target);
      break;
    case VuLowerOp::Jr:
      t.emplace_back(InstructionToken, "jr");
      t.emplace_back(TextToken, " ");
      tok_vi(t, l.is);
      break;
    case VuLowerOp::Jalr:
      t.emplace_back(InstructionToken, "jalr");
      t.emplace_back(TextToken, " ");
      tok_vi(t, l.it);
      tok_comma(t);
      tok_vi(t, l.is);
      break;
    case VuLowerOp::Ibeq:
    case VuLowerOp::Ibne:
      t.emplace_back(InstructionToken, l.op == VuLowerOp::Ibeq ? "ibeq" : "ibne");
      t.emplace_back(TextToken, " ");
      tok_vi(t, l.it);
      tok_comma(t);
      tok_vi(t, l.is);
      tok_comma(t);
      t.emplace_back(PossibleAddressToken, hex_addr(l.target), l.target);
      break;
    case VuLowerOp::Ibltz:
    case VuLowerOp::Ibgtz:
    case VuLowerOp::Iblez:
    case VuLowerOp::Ibgez: {
      const char* m = "ibltz";
      if (l.op == VuLowerOp::Ibgtz)
        m = "ibgtz";
      else if (l.op == VuLowerOp::Iblez)
        m = "iblez";
      else if (l.op == VuLowerOp::Ibgez)
        m = "ibgez";
      t.emplace_back(InstructionToken, m);
      t.emplace_back(TextToken, " ");
      tok_vi(t, l.is);
      tok_comma(t);
      t.emplace_back(PossibleAddressToken, hex_addr(l.target), l.target);
      break;
    }
    case VuLowerOp::Mfp:
      t.emplace_back(InstructionToken, "mfp" + ds);
      t.emplace_back(TextToken, " ");
      tok_vf(t, l.it);
      tok_comma(t);
      t.emplace_back(RegisterToken, "P");
      break;
    case VuLowerOp::Xtop:
    case VuLowerOp::Xitop:
      t.emplace_back(InstructionToken, l.op == VuLowerOp::Xtop ? "xtop" : "xitop");
      t.emplace_back(TextToken, " ");
      tok_vi(t, l.it);
      break;
    case VuLowerOp::Xgkick:
      t.emplace_back(InstructionToken, "xgkick");
      t.emplace_back(TextToken, " ");
      tok_vi(t, l.is);
      break;
    case VuLowerOp::Esadd:
      emit_efu_vec("esadd");
      break;
    case VuLowerOp::Ersadd:
      emit_efu_vec("ersadd");
      break;
    case VuLowerOp::Eleng:
      emit_efu_vec("eleng");
      break;
    case VuLowerOp::Erleng:
      emit_efu_vec("erleng");
      break;
    case VuLowerOp::Eatanxy:
      emit_efu_vec("eatanxy");
      break;
    case VuLowerOp::Eatanxz:
      emit_efu_vec("eatanxz");
      break;
    case VuLowerOp::Esum:
      emit_efu_vec("esum");
      break;
    case VuLowerOp::Esqrt:
      emit_efu_scalar("esqrt");
      break;
    case VuLowerOp::Ersqrt:
      emit_efu_scalar("ersqrt");
      break;
    case VuLowerOp::Ercpr:
      emit_efu_scalar("ercpr");
      break;
    case VuLowerOp::Esin:
      emit_efu_scalar("esin");
      break;
    case VuLowerOp::Eatan:
      emit_efu_scalar("eatan");
      break;
    case VuLowerOp::Eexp:
      emit_efu_scalar("eexp");
      break;
    default:
      t.emplace_back(InstructionToken, "?lower");
      break;
  }
}

}  // namespace

void format_vu_packet(const VuPacket& pkt, const VuFnCtx* fn_ctx, std::vector<InstructionTextToken>& tokens) {
  format_upper(pkt.upper, tokens);
  tokens.emplace_back(TextToken, " | ");
  format_lower(pkt.lower, tokens);

  if (fn_ctx) {
    if (auto it = fn_ctx->vi_backup_use.find(pkt.addr); it != fn_ctx->vi_backup_use.end()) {
      tokens.emplace_back(AnnotationToken, "  ; [stale " + vi_name(it->second) + "]");
    }
  }
}

}  // namespace ps2psp::vu
