#include <string>

#include "mips/mips_context.hpp"
#include "util.hpp"

using namespace BinaryNinja;

namespace ps2psp::mips {

namespace {

std::string fpr_name(uint32_t f) { return "$f" + std::to_string(f & 31u); }

void add_mnemonic(std::vector<InstructionTextToken>& t, const char* name) { t.emplace_back(InstructionToken, name); }

void add_pad(std::vector<InstructionTextToken>& t, const char* mnemonic) {
  size_t len = std::char_traits<char>::length(mnemonic);
  size_t spaces = (len < 10) ? (10 - len) : 1;
  t.emplace_back(TextToken, std::string(spaces, ' '));
}

void add_sep(std::vector<InstructionTextToken>& t) { t.emplace_back(OperandSeparatorToken, ", "); }

void add_gpr(std::vector<InstructionTextToken>& t, uint32_t r) { t.emplace_back(RegisterToken, gpr_name(r)); }

void add_fpr(std::vector<InstructionTextToken>& t, uint32_t f) { t.emplace_back(RegisterToken, fpr_name(f)); }

void add_simm(std::vector<InstructionTextToken>& t, int32_t v) {
  t.emplace_back(IntegerToken, hex_s32(v), static_cast<uint64_t>(static_cast<int64_t>(v)));
}

void add_uimm(std::vector<InstructionTextToken>& t, uint32_t v) { t.emplace_back(IntegerToken, hex_u32(v), v); }

void add_target(std::vector<InstructionTextToken>& t, uint64_t target) {
  t.emplace_back(PossibleAddressToken, hex_addr(target), target);
}

void add_mem(std::vector<InstructionTextToken>& t, int32_t off, uint32_t base) {
  t.emplace_back(IntegerToken, hex_s32(off), static_cast<uint64_t>(static_cast<int64_t>(off)));
  t.emplace_back(BeginMemoryOperandToken, "(");
  add_gpr(t, base);
  t.emplace_back(EndMemoryOperandToken, ")");
}

const char* fpu_cmp_mnemonic(MipsProfile profile, uint8_t cond) {
  if (profile == MipsProfile::R5900) {
    switch (cond & 0xFu) {
      case 0:
        return "c.f.s";
      case 2:
        return "c.eq.s";
      case 4:
        return "c.lt.s";
      case 6:
        return "c.le.s";
      default:
        break;
    }
  }
  static constexpr const char* kCmp[16] = {
      "c.f.s",  "c.un.s",   "c.eq.s",  "c.ueq.s", "c.olt.s", "c.ult.s", "c.ole.s", "c.ule.s",
      "c.sf.s", "c.ngle.s", "c.seq.s", "c.ngl.s", "c.lt.s",  "c.nge.s", "c.le.s",  "c.ngt.s",
  };
  return kCmp[cond & 0xFu];
}

const char* r5900_cache_op_name(uint8_t op) {
  switch (op) {
    case 0x00:
      return "ixltg";
    case 0x01:
      return "ixldt";
    case 0x02:
      return "bxlbt";
    case 0x04:
      return "ixstg";
    case 0x05:
      return "ixsdt";
    case 0x06:
      return "bxsbt";
    case 0x07:
      return "ixin";
    case 0x08:
      return "bpr";
    case 0x0A:
      return "bhinbt";
    case 0x0B:
      return "ihin";
    case 0x0C:
      return "bfh";
    case 0x0E:
      return "ifl";
    case 0x10:
      return "dxltg";
    case 0x11:
      return "dxldt";
    case 0x12:
      return "dxstg";
    case 0x13:
      return "dxsdt";
    case 0x14:
      return "dxwbin";
    case 0x16:
      return "dxin";
    case 0x18:
      return "dhwbin";
    case 0x1A:
      return "dhin";
    case 0x1C:
      return "dhwoin";
    default:
      return nullptr;
  }
}

const char* r5900_debug_perf_name(bool write, uint8_t rd, uint8_t sel) {
  if (rd == 24) {
    switch (sel) {
      case 0:
        return write ? "mtbpc" : "mfbpc";
      case 2:
        return write ? "mtiab" : "mfiab";
      case 3:
        return write ? "mtiabm" : "mfiabm";
      case 4:
        return write ? "mtdab" : "mfdab";
      case 5:
        return write ? "mtdabm" : "mfdabm";
      case 6:
        return write ? "mtdvb" : "mfdvb";
      case 7:
        return write ? "mtdvbm" : "mfdvbm";
      default:
        return nullptr;
    }
  }
  if (rd == 25) {
    switch (sel) {
      case 0:
        return write ? "mtps" : "mfps";
      case 1:
      case 3:
        return write ? "mtpc" : "mfpc";
      default:
        return nullptr;
    }
  }
  return nullptr;
}

}  // namespace

void format_mips_insn(MipsProfile profile, const MipsInsn& insn, uint64_t addr, const MipsFnCtx* fn_ctx,
                      std::vector<InstructionTextToken>& tokens) {
  // Dispatch coprocessor formatters
  if (insn.op >= MipsOp::MmiMadd && insn.op <= MipsOp::Pexcw) {
    format_r5900_mmi(insn, tokens);
    return;
  }
  if (insn.op >= MipsOp::Lqc2 && insn.op <= MipsOp::Vrxor) {
    format_r5900_cop2(insn, addr, tokens);
    return;
  }
  if (insn.op == MipsOp::VfpuOp) {
    format_allegrex_vfpu(insn, addr, fn_ctx, tokens);
    return;
  }

  auto emit_r3 = [&](const char* mnem) {
    add_mnemonic(tokens, mnem);
    add_pad(tokens, mnem);
    add_gpr(tokens, insn.rd);
    add_sep(tokens);
    add_gpr(tokens, insn.rs);
    add_sep(tokens);
    add_gpr(tokens, insn.rt);
  };
  auto emit_shift_imm = [&](const char* mnem) {
    add_mnemonic(tokens, mnem);
    add_pad(tokens, mnem);
    add_gpr(tokens, insn.rd);
    add_sep(tokens);
    add_gpr(tokens, insn.rt);
    add_sep(tokens);
    add_uimm(tokens, insn.sa);
  };
  auto emit_shift_var = [&](const char* mnem) {
    add_mnemonic(tokens, mnem);
    add_pad(tokens, mnem);
    add_gpr(tokens, insn.rd);
    add_sep(tokens);
    add_gpr(tokens, insn.rt);
    add_sep(tokens);
    add_gpr(tokens, insn.rs);
  };
  auto emit_isimm = [&](const char* mnem) {
    add_mnemonic(tokens, mnem);
    add_pad(tokens, mnem);
    add_gpr(tokens, insn.rt);
    add_sep(tokens);
    add_gpr(tokens, insn.rs);
    add_sep(tokens);
    add_simm(tokens, insn.simm);
  };
  auto emit_iuimm = [&](const char* mnem) {
    add_mnemonic(tokens, mnem);
    add_pad(tokens, mnem);
    add_gpr(tokens, insn.rt);
    add_sep(tokens);
    add_gpr(tokens, insn.rs);
    add_sep(tokens);
    add_uimm(tokens, insn.uimm);
  };
  auto emit_mem = [&](const char* mnem) {
    add_mnemonic(tokens, mnem);
    add_pad(tokens, mnem);
    add_gpr(tokens, insn.rt);
    add_sep(tokens);
    add_mem(tokens, insn.simm, insn.rs);
  };
  auto emit_br2 = [&](const char* mnem) {
    add_mnemonic(tokens, mnem);
    add_pad(tokens, mnem);
    add_gpr(tokens, insn.rs);
    add_sep(tokens);
    add_gpr(tokens, insn.rt);
    add_sep(tokens);
    add_target(tokens, insn.target);
  };
  auto emit_br1 = [&](const char* mnem) {
    add_mnemonic(tokens, mnem);
    add_pad(tokens, mnem);
    add_gpr(tokens, insn.rs);
    add_sep(tokens);
    add_target(tokens, insn.target);
  };
  auto emit_br0 = [&](const char* mnem) {
    add_mnemonic(tokens, mnem);
    add_pad(tokens, mnem);
    add_target(tokens, insn.target);
  };
  auto emit_muldiv = [&](const char* mnem, bool allow_rd) {
    add_mnemonic(tokens, mnem);
    add_pad(tokens, mnem);
    if (allow_rd && insn.rd != 0) {
      add_gpr(tokens, insn.rd);
      add_sep(tokens);
    }
    add_gpr(tokens, insn.rs);
    add_sep(tokens);
    add_gpr(tokens, insn.rt);
  };
  auto emit_f3 = [&](const char* mnem) {
    add_mnemonic(tokens, mnem);
    add_pad(tokens, mnem);
    add_fpr(tokens, insn.sa);
    add_sep(tokens);
    add_fpr(tokens, insn.rd);
    add_sep(tokens);
    add_fpr(tokens, insn.rt);
  };
  auto emit_f2 = [&](const char* mnem, uint8_t dst, uint8_t src) {
    add_mnemonic(tokens, mnem);
    add_pad(tokens, mnem);
    add_fpr(tokens, dst);
    add_sep(tokens);
    add_fpr(tokens, src);
  };
  auto emit_facc = [&](const char* mnem) {
    add_mnemonic(tokens, mnem);
    add_pad(tokens, mnem);
    add_fpr(tokens, insn.rd);
    add_sep(tokens);
    add_fpr(tokens, insn.rt);
  };
  auto emit_trap_r = [&](const char* mnem) {
    add_mnemonic(tokens, mnem);
    add_pad(tokens, mnem);
    add_gpr(tokens, insn.rs);
    add_sep(tokens);
    add_gpr(tokens, insn.rt);
    if (insn.uimm != 0) {
      add_sep(tokens);
      add_uimm(tokens, insn.uimm);
    }
  };
  auto emit_trap_i = [&](const char* mnem) {
    add_mnemonic(tokens, mnem);
    add_pad(tokens, mnem);
    add_gpr(tokens, insn.rs);
    add_sep(tokens);
    add_simm(tokens, insn.simm);
  };

  switch (insn.op) {
    case MipsOp::Nop:
      add_mnemonic(tokens, "nop");
      break;
    case MipsOp::Sll:
      emit_shift_imm("sll");
      break;
    case MipsOp::Srl:
      emit_shift_imm("srl");
      break;
    case MipsOp::Sra:
      emit_shift_imm("sra");
      break;
    case MipsOp::Rotr:
      emit_shift_imm("rotr");
      break;
    case MipsOp::Sllv:
      emit_shift_var("sllv");
      break;
    case MipsOp::Srlv:
      emit_shift_var("srlv");
      break;
    case MipsOp::Srav:
      emit_shift_var("srav");
      break;
    case MipsOp::Rotrv:
      emit_shift_var("rotrv");
      break;
    case MipsOp::Dsll:
      emit_shift_imm("dsll");
      break;
    case MipsOp::Dsrl:
      emit_shift_imm("dsrl");
      break;
    case MipsOp::Dsra:
      emit_shift_imm("dsra");
      break;
    case MipsOp::Dsll32:
      emit_shift_imm("dsll32");
      break;
    case MipsOp::Dsrl32:
      emit_shift_imm("dsrl32");
      break;
    case MipsOp::Dsra32:
      emit_shift_imm("dsra32");
      break;
    case MipsOp::Dsllv:
      emit_shift_var("dsllv");
      break;
    case MipsOp::Dsrlv:
      emit_shift_var("dsrlv");
      break;
    case MipsOp::Dsrav:
      emit_shift_var("dsrav");
      break;

    case MipsOp::Jr:
      add_mnemonic(tokens, "jr");
      add_pad(tokens, "jr");
      add_gpr(tokens, insn.rs);
      break;
    case MipsOp::Jalr:
      add_mnemonic(tokens, "jalr");
      add_pad(tokens, "jalr");
      if (insn.rd != REG_RA) {
        add_gpr(tokens, insn.rd);
        add_sep(tokens);
      }
      add_gpr(tokens, insn.rs);
      break;
    case MipsOp::Movz:
      emit_r3("movz");
      break;
    case MipsOp::Movn:
      emit_r3("movn");
      break;
    case MipsOp::Syscall:
      add_mnemonic(tokens, "syscall");
      if (insn.uimm != 0 || profile == MipsProfile::Allegrex) {
        add_pad(tokens, "syscall");
        add_uimm(tokens, insn.uimm);
      }
      break;
    case MipsOp::Break:
      add_mnemonic(tokens, "break");
      if (insn.uimm != 0) {
        add_pad(tokens, "break");
        add_uimm(tokens, insn.uimm);
      }
      break;
    case MipsOp::Sync:
      if (profile == MipsProfile::R5900) {
        add_mnemonic(tokens, (insn.sa == 0x10) ? "sync.p" : "sync.l");
      } else {
        add_mnemonic(tokens, "sync");
      }
      break;
    case MipsOp::Synci:
      add_mnemonic(tokens, "synci");
      add_pad(tokens, "synci");
      add_mem(tokens, insn.simm, insn.rs);
      break;
    case MipsOp::Mfhi:
      add_mnemonic(tokens, "mfhi");
      add_pad(tokens, "mfhi");
      add_gpr(tokens, insn.rd);
      break;
    case MipsOp::Mthi:
      add_mnemonic(tokens, "mthi");
      add_pad(tokens, "mthi");
      add_gpr(tokens, insn.rs);
      break;
    case MipsOp::Mflo:
      add_mnemonic(tokens, "mflo");
      add_pad(tokens, "mflo");
      add_gpr(tokens, insn.rd);
      break;
    case MipsOp::Mtlo:
      add_mnemonic(tokens, "mtlo");
      add_pad(tokens, "mtlo");
      add_gpr(tokens, insn.rs);
      break;
    case MipsOp::Mfsa:
      add_mnemonic(tokens, "mfsa");
      add_pad(tokens, "mfsa");
      add_gpr(tokens, insn.rd);
      break;
    case MipsOp::Mtsa:
      add_mnemonic(tokens, "mtsa");
      add_pad(tokens, "mtsa");
      add_gpr(tokens, insn.rs);
      break;
    case MipsOp::Mtsab:
      add_mnemonic(tokens, "mtsab");
      add_pad(tokens, "mtsab");
      add_gpr(tokens, insn.rs);
      add_sep(tokens);
      add_simm(tokens, insn.simm);
      break;
    case MipsOp::Mtsah:
      add_mnemonic(tokens, "mtsah");
      add_pad(tokens, "mtsah");
      add_gpr(tokens, insn.rs);
      add_sep(tokens);
      add_simm(tokens, insn.simm);
      break;
    case MipsOp::Mult:
      emit_muldiv("mult", profile == MipsProfile::R5900);
      break;
    case MipsOp::Multu:
      emit_muldiv("multu", profile == MipsProfile::R5900);
      break;
    case MipsOp::Div:
      emit_muldiv("div", false);
      break;
    case MipsOp::Divu:
      emit_muldiv("divu", false);
      break;
    case MipsOp::Madd:
      emit_muldiv("madd", false);
      break;
    case MipsOp::Maddu:
      emit_muldiv("maddu", false);
      break;
    case MipsOp::Msub:
      emit_muldiv("msub", false);
      break;
    case MipsOp::Msubu:
      emit_muldiv("msubu", false);
      break;

    case MipsOp::Add:
      emit_r3("add");
      break;
    case MipsOp::Addu:
      if ((insn.rt == REG_ZERO || insn.rs == REG_ZERO) && profile != MipsProfile::R5900) {
        add_mnemonic(tokens, "move");
        add_pad(tokens, "move");
        add_gpr(tokens, insn.rd);
        add_sep(tokens);
        add_gpr(tokens, insn.rt == REG_ZERO ? insn.rs : insn.rt);
      } else {
        emit_r3("addu");
      }
      break;
    case MipsOp::Sub:
      emit_r3("sub");
      break;
    case MipsOp::Subu:
      emit_r3("subu");
      break;
    case MipsOp::And:
      emit_r3("and");
      break;
    case MipsOp::Or:
      if (insn.rt == REG_ZERO || insn.rs == REG_ZERO) {
        add_mnemonic(tokens, "move");
        add_pad(tokens, "move");
        add_gpr(tokens, insn.rd);
        add_sep(tokens);
        add_gpr(tokens, insn.rt == REG_ZERO ? insn.rs : insn.rt);
      } else {
        emit_r3("or");
      }
      break;
    case MipsOp::Xor:
      emit_r3("xor");
      break;
    case MipsOp::Nor:
      emit_r3("nor");
      break;
    case MipsOp::Slt:
      emit_r3("slt");
      break;
    case MipsOp::Sltu:
      emit_r3("sltu");
      break;
    case MipsOp::Dadd:
      emit_r3("dadd");
      break;
    case MipsOp::Daddu:
      if (insn.rt == REG_ZERO || insn.rs == REG_ZERO) {
        add_mnemonic(tokens, "move");
        add_pad(tokens, "move");
        add_gpr(tokens, insn.rd);
        add_sep(tokens);
        add_gpr(tokens, insn.rt == REG_ZERO ? insn.rs : insn.rt);
      } else {
        emit_r3("daddu");
      }
      break;
    case MipsOp::Dsub:
      emit_r3("dsub");
      break;
    case MipsOp::Dsubu:
      emit_r3("dsubu");
      break;
    case MipsOp::Max:
      emit_r3("max");
      break;
    case MipsOp::Min:
      emit_r3("min");
      break;

    case MipsOp::Clz:
      add_mnemonic(tokens, "clz");
      add_pad(tokens, "clz");
      add_gpr(tokens, insn.rd);
      add_sep(tokens);
      add_gpr(tokens, insn.rs);
      break;
    case MipsOp::Clo:
      add_mnemonic(tokens, "clo");
      add_pad(tokens, "clo");
      add_gpr(tokens, insn.rd);
      add_sep(tokens);
      add_gpr(tokens, insn.rs);
      break;
    case MipsOp::Halt:
      add_mnemonic(tokens, "halt");
      break;
    case MipsOp::Mfic:
      add_mnemonic(tokens, "mfic");
      add_pad(tokens, "mfic");
      add_gpr(tokens, insn.rt);
      if (insn.rd != 0) {
        add_sep(tokens);
        add_uimm(tokens, insn.rd);
      }
      break;
    case MipsOp::Mtic:
      add_mnemonic(tokens, "mtic");
      add_pad(tokens, "mtic");
      add_gpr(tokens, insn.rt);
      if (insn.rd != 0) {
        add_sep(tokens);
        add_uimm(tokens, insn.rd);
      }
      break;
    case MipsOp::Ext:
      add_mnemonic(tokens, "ext");
      add_pad(tokens, "ext");
      add_gpr(tokens, insn.rt);
      add_sep(tokens);
      add_gpr(tokens, insn.rs);
      add_sep(tokens);
      add_uimm(tokens, insn.sa);
      add_sep(tokens);
      add_uimm(tokens, static_cast<uint32_t>(insn.rd) + 1u);
      break;
    case MipsOp::Ins:
      add_mnemonic(tokens, "ins");
      add_pad(tokens, "ins");
      add_gpr(tokens, insn.rt);
      add_sep(tokens);
      add_gpr(tokens, insn.rs);
      add_sep(tokens);
      add_uimm(tokens, insn.sa);
      add_sep(tokens);
      add_uimm(tokens, static_cast<uint32_t>(insn.rd - insn.sa) + 1u);
      break;
    case MipsOp::Wsbh:
      add_mnemonic(tokens, "wsbh");
      add_pad(tokens, "wsbh");
      add_gpr(tokens, insn.rd);
      add_sep(tokens);
      add_gpr(tokens, insn.rt);
      break;
    case MipsOp::Wsbw:
      add_mnemonic(tokens, "wsbw");
      add_pad(tokens, "wsbw");
      add_gpr(tokens, insn.rd);
      add_sep(tokens);
      add_gpr(tokens, insn.rt);
      break;
    case MipsOp::Seb:
      add_mnemonic(tokens, "seb");
      add_pad(tokens, "seb");
      add_gpr(tokens, insn.rd);
      add_sep(tokens);
      add_gpr(tokens, insn.rt);
      break;
    case MipsOp::Seh:
      add_mnemonic(tokens, "seh");
      add_pad(tokens, "seh");
      add_gpr(tokens, insn.rd);
      add_sep(tokens);
      add_gpr(tokens, insn.rt);
      break;
    case MipsOp::Bitrev:
      add_mnemonic(tokens, "bitrev");
      add_pad(tokens, "bitrev");
      add_gpr(tokens, insn.rd);
      add_sep(tokens);
      add_gpr(tokens, insn.rt);
      break;
    case MipsOp::Rdhwr:
      add_mnemonic(tokens, "rdhwr");
      add_pad(tokens, "rdhwr");
      add_gpr(tokens, insn.rt);
      add_sep(tokens);
      add_uimm(tokens, insn.rd);
      break;

    case MipsOp::Addi:
      emit_isimm("addi");
      break;
    case MipsOp::Addiu:
      if (insn.rs == REG_ZERO) {
        add_mnemonic(tokens, "li");
        add_pad(tokens, "li");
        add_gpr(tokens, insn.rt);
        add_sep(tokens);
        add_simm(tokens, insn.simm);
      } else {
        emit_isimm("addiu");
      }
      break;
    case MipsOp::Daddi:
      emit_isimm("daddi");
      break;
    case MipsOp::Daddiu:
      emit_isimm("daddiu");
      break;
    case MipsOp::Slti:
      emit_isimm("slti");
      break;
    case MipsOp::Sltiu:
      emit_isimm("sltiu");
      break;
    case MipsOp::Andi:
      emit_iuimm("andi");
      break;
    case MipsOp::Ori:
      if (insn.rs == REG_ZERO) {
        add_mnemonic(tokens, "li");
        add_pad(tokens, "li");
        add_gpr(tokens, insn.rt);
        add_sep(tokens);
        add_uimm(tokens, insn.uimm);
      } else {
        emit_iuimm("ori");
      }
      break;
    case MipsOp::Xori:
      emit_iuimm("xori");
      break;
    case MipsOp::Lui:
      add_mnemonic(tokens, "lui");
      add_pad(tokens, "lui");
      add_gpr(tokens, insn.rt);
      add_sep(tokens);
      add_uimm(tokens, insn.uimm);
      break;

    case MipsOp::J:
      emit_br0("j");
      break;
    case MipsOp::Jal:
      emit_br0("jal");
      break;
    case MipsOp::Beq:
      if (insn.rs == insn.rt) {
        emit_br0("b");
      } else {
        emit_br2("beq");
      }
      break;
    case MipsOp::Bne:
      emit_br2("bne");
      break;
    case MipsOp::Blez:
      emit_br1("blez");
      break;
    case MipsOp::Bgtz:
      emit_br1("bgtz");
      break;
    case MipsOp::Bltz:
      emit_br1("bltz");
      break;
    case MipsOp::Bgez:
      if (insn.rs == REG_ZERO) {
        emit_br0("b");
      } else {
        emit_br1("bgez");
      }
      break;
    case MipsOp::Bltzal:
      emit_br1("bltzal");
      break;
    case MipsOp::Bgezal:
      if (insn.rs == REG_ZERO) {
        emit_br0("bal");
      } else {
        emit_br1("bgezal");
      }
      break;
    case MipsOp::Beql:
      emit_br2("beql");
      break;
    case MipsOp::Bnel:
      emit_br2("bnel");
      break;
    case MipsOp::Blezl:
      emit_br1("blezl");
      break;
    case MipsOp::Bgtzl:
      emit_br1("bgtzl");
      break;
    case MipsOp::Bltzl:
      emit_br1("bltzl");
      break;
    case MipsOp::Bgezl:
      emit_br1("bgezl");
      break;
    case MipsOp::Bltzall:
      emit_br1("bltzall");
      break;
    case MipsOp::Bgezall:
      emit_br1("bgezall");
      break;

    case MipsOp::Tge:
      emit_trap_r("tge");
      break;
    case MipsOp::Tgeu:
      emit_trap_r("tgeu");
      break;
    case MipsOp::Tlt:
      emit_trap_r("tlt");
      break;
    case MipsOp::Tltu:
      emit_trap_r("tltu");
      break;
    case MipsOp::Teq:
      emit_trap_r("teq");
      break;
    case MipsOp::Tne:
      emit_trap_r("tne");
      break;
    case MipsOp::Tgei:
      emit_trap_i("tgei");
      break;
    case MipsOp::Tgeiu:
      emit_trap_i("tgeiu");
      break;
    case MipsOp::Tlti:
      emit_trap_i("tlti");
      break;
    case MipsOp::Tltiu:
      emit_trap_i("tltiu");
      break;
    case MipsOp::Teqi:
      emit_trap_i("teqi");
      break;
    case MipsOp::Tnei:
      emit_trap_i("tnei");
      break;

    case MipsOp::Lb:
      emit_mem("lb");
      break;
    case MipsOp::Lbu:
      emit_mem("lbu");
      break;
    case MipsOp::Lh:
      emit_mem("lh");
      break;
    case MipsOp::Lhu:
      emit_mem("lhu");
      break;
    case MipsOp::Lw:
      emit_mem("lw");
      break;
    case MipsOp::Lwu:
      emit_mem("lwu");
      break;
    case MipsOp::Lwl:
      emit_mem("lwl");
      break;
    case MipsOp::Lwr:
      emit_mem("lwr");
      break;
    case MipsOp::Ld:
      emit_mem("ld");
      break;
    case MipsOp::Ldl:
      emit_mem("ldl");
      break;
    case MipsOp::Ldr:
      emit_mem("ldr");
      break;
    case MipsOp::Lq:
      emit_mem("lq");
      break;
    case MipsOp::Sq:
      emit_mem("sq");
      break;
    case MipsOp::Sb:
      emit_mem("sb");
      break;
    case MipsOp::Sh:
      emit_mem("sh");
      break;
    case MipsOp::Sw:
      emit_mem("sw");
      break;
    case MipsOp::Swl:
      emit_mem("swl");
      break;
    case MipsOp::Swr:
      emit_mem("swr");
      break;
    case MipsOp::Sd:
      emit_mem("sd");
      break;
    case MipsOp::Sdl:
      emit_mem("sdl");
      break;
    case MipsOp::Sdr:
      emit_mem("sdr");
      break;
    case MipsOp::Ll:
      emit_mem("ll");
      break;
    case MipsOp::Sc:
      emit_mem("sc");
      break;
    case MipsOp::Cache: {
      add_mnemonic(tokens, "cache");
      add_pad(tokens, "cache");
      const char* cname = (profile == MipsProfile::R5900) ? r5900_cache_op_name(insn.rt) : nullptr;
      if (cname) {
        tokens.emplace_back(KeywordToken, cname);
      } else {
        add_uimm(tokens, insn.rt);
      }
      add_sep(tokens);
      add_mem(tokens, insn.simm, insn.rs);
      break;
    }
    case MipsOp::Pref:
      add_mnemonic(tokens, "pref");
      add_pad(tokens, "pref");
      add_uimm(tokens, insn.rt);
      add_sep(tokens);
      add_mem(tokens, insn.simm, insn.rs);
      break;

    case MipsOp::Mfc0:
    case MipsOp::Mtc0: {
      const char* mnem = (insn.op == MipsOp::Mfc0) ? "mfc0" : "mtc0";
      add_mnemonic(tokens, mnem);
      add_pad(tokens, mnem);
      add_gpr(tokens, insn.rt);
      add_sep(tokens);
      tokens.emplace_back(RegisterToken, cop0_reg_name(profile, insn.rd));
      if (insn.sel != 0) {
        add_sep(tokens);
        add_uimm(tokens, insn.sel);
      }
      break;
    }
    case MipsOp::Cfc0:
    case MipsOp::Ctc0: {
      const char* mnem = (insn.op == MipsOp::Cfc0) ? "cfc0" : "ctc0";
      add_mnemonic(tokens, mnem);
      add_pad(tokens, mnem);
      add_gpr(tokens, insn.rt);
      add_sep(tokens);
      tokens.emplace_back(RegisterToken, "$cop0_ctrl" + std::to_string(insn.rd));
      break;
    }
    case MipsOp::Mfdr:
    case MipsOp::Mtdr: {
      bool is_wr = (insn.op == MipsOp::Mtdr);
      const char* mnem = r5900_debug_perf_name(is_wr, insn.rd, insn.sel);
      if (!mnem) mnem = is_wr ? "mtc0" : "mfc0";
      add_mnemonic(tokens, mnem);
      add_pad(tokens, mnem);
      add_gpr(tokens, insn.rt);
      if (insn.rd == 25 && (insn.sel == 1 || insn.sel == 3)) {
        add_sep(tokens);
        add_uimm(tokens, (insn.sel == 3) ? 1u : 0u);
      }
      break;
    }
    case MipsOp::Bc0f:
      emit_br0("bc0f");
      break;
    case MipsOp::Bc0t:
      emit_br0("bc0t");
      break;
    case MipsOp::Bc0fl:
      emit_br0("bc0fl");
      break;
    case MipsOp::Bc0tl:
      emit_br0("bc0tl");
      break;
    case MipsOp::Tlbr:
      add_mnemonic(tokens, "tlbr");
      break;
    case MipsOp::Tlbwi:
      add_mnemonic(tokens, "tlbwi");
      break;
    case MipsOp::Tlbwr:
      add_mnemonic(tokens, "tlbwr");
      break;
    case MipsOp::Tlbp:
      add_mnemonic(tokens, "tlbp");
      break;
    case MipsOp::Eret:
      add_mnemonic(tokens, "eret");
      break;
    case MipsOp::Deret:
      add_mnemonic(tokens, "deret");
      break;
    case MipsOp::Rfe:
      add_mnemonic(tokens, "rfe");
      break;
    case MipsOp::Wait:
      add_mnemonic(tokens, "wait");
      break;
    case MipsOp::Iack:
      add_mnemonic(tokens, "iack");
      break;
    case MipsOp::Ei:
      add_mnemonic(tokens, "ei");
      if (profile == MipsProfile::Allegrex && insn.rt != 0) {
        add_pad(tokens, "ei");
        add_gpr(tokens, insn.rt);
      }
      break;
    case MipsOp::Di:
      add_mnemonic(tokens, "di");
      if (profile == MipsProfile::Allegrex && insn.rt != 0) {
        add_pad(tokens, "di");
        add_gpr(tokens, insn.rt);
      }
      break;
    case MipsOp::Rdpgpr:
      add_mnemonic(tokens, "rdpgpr");
      add_pad(tokens, "rdpgpr");
      add_gpr(tokens, insn.rd);
      add_sep(tokens);
      add_gpr(tokens, insn.rt);
      break;
    case MipsOp::Wrpgpr:
      add_mnemonic(tokens, "wrpgpr");
      add_pad(tokens, "wrpgpr");
      add_gpr(tokens, insn.rd);
      add_sep(tokens);
      add_gpr(tokens, insn.rt);
      break;
    case MipsOp::Me2c:
      add_mnemonic(tokens, "me2c");
      add_pad(tokens, "me2c");
      add_uimm(tokens, insn.word & 0x03FFFFFFu);
      break;

    case MipsOp::Lwc1:
      add_mnemonic(tokens, "lwc1");
      add_pad(tokens, "lwc1");
      add_fpr(tokens, insn.rt);
      add_sep(tokens);
      add_mem(tokens, insn.simm, insn.rs);
      break;
    case MipsOp::Swc1:
      add_mnemonic(tokens, "swc1");
      add_pad(tokens, "swc1");
      add_fpr(tokens, insn.rt);
      add_sep(tokens);
      add_mem(tokens, insn.simm, insn.rs);
      break;
    case MipsOp::Mfc1:
    case MipsOp::Mtc1: {
      const char* mnem = (insn.op == MipsOp::Mfc1) ? "mfc1" : "mtc1";
      add_mnemonic(tokens, mnem);
      add_pad(tokens, mnem);
      add_gpr(tokens, insn.rt);
      add_sep(tokens);
      add_fpr(tokens, insn.rd);
      break;
    }
    case MipsOp::Cfc1:
    case MipsOp::Ctc1: {
      const char* mnem = (insn.op == MipsOp::Cfc1) ? "cfc1" : "ctc1";
      add_mnemonic(tokens, mnem);
      add_pad(tokens, mnem);
      add_gpr(tokens, insn.rt);
      add_sep(tokens);
      tokens.emplace_back(RegisterToken, "$fcr" + std::to_string(insn.rd));
      break;
    }
    case MipsOp::Bc1f:
      emit_br0("bc1f");
      break;
    case MipsOp::Bc1t:
      emit_br0("bc1t");
      break;
    case MipsOp::Bc1fl:
      emit_br0("bc1fl");
      break;
    case MipsOp::Bc1tl:
      emit_br0("bc1tl");
      break;
    case MipsOp::AddS:
      emit_f3("add.s");
      break;
    case MipsOp::SubS:
      emit_f3("sub.s");
      break;
    case MipsOp::MulS:
      emit_f3("mul.s");
      break;
    case MipsOp::DivS:
      emit_f3("div.s");
      break;
    case MipsOp::SqrtS:
      // R5900 reads ft; Allegrex reads fs (rd).
      emit_f2("sqrt.s", insn.sa, (profile == MipsProfile::R5900) ? insn.rt : insn.rd);
      break;
    case MipsOp::AbsS:
      emit_f2("abs.s", insn.sa, insn.rd);
      break;
    case MipsOp::MovS:
      emit_f2("mov.s", insn.sa, insn.rd);
      break;
    case MipsOp::NegS:
      emit_f2("neg.s", insn.sa, insn.rd);
      break;
    case MipsOp::RsqrtS:
      emit_f3("rsqrt.s");
      break;
    case MipsOp::AddaS:
      emit_facc("adda.s");
      break;
    case MipsOp::SubaS:
      emit_facc("suba.s");
      break;
    case MipsOp::MulaS:
      emit_facc("mula.s");
      break;
    case MipsOp::MaddS:
      emit_f3("madd.s");
      break;
    case MipsOp::MsubS:
      emit_f3("msub.s");
      break;
    case MipsOp::MaddaS:
      emit_facc("madda.s");
      break;
    case MipsOp::MsubaS:
      emit_facc("msuba.s");
      break;
    case MipsOp::MaxS:
      emit_f3("max.s");
      break;
    case MipsOp::MinS:
      emit_f3("min.s");
      break;
    case MipsOp::RoundWS:
      emit_f2("round.w.s", insn.sa, insn.rd);
      break;
    case MipsOp::TruncWS:
      emit_f2("trunc.w.s", insn.sa, insn.rd);
      break;
    case MipsOp::CeilWS:
      emit_f2("ceil.w.s", insn.sa, insn.rd);
      break;
    case MipsOp::FloorWS:
      emit_f2("floor.w.s", insn.sa, insn.rd);
      break;
    case MipsOp::CvtWS:
      emit_f2("cvt.w.s", insn.sa, insn.rd);
      break;
    case MipsOp::CvtSW:
      emit_f2("cvt.s.w", insn.sa, insn.rd);
      break;
    case MipsOp::CmpS: {
      const char* mnem = fpu_cmp_mnemonic(profile, insn.cond);
      add_mnemonic(tokens, mnem);
      add_pad(tokens, mnem);
      add_fpr(tokens, insn.rd);
      add_sep(tokens);
      add_fpr(tokens, insn.rt);
      break;
    }
    case MipsOp::DisInt:
      add_mnemonic(tokens, "dis.int");
      break;
    default:
      add_mnemonic(tokens, "??");
      break;
  }
}

}  // namespace ps2psp::mips
