#include "render/ps2_renderers.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "binaryninjaapi.h"
#include "highlevelilinstruction.h"
#include "loader/elf_common.hpp"

using namespace BinaryNinja;

namespace ps2psp::render {

namespace {

bool type_has_name(Type* type, const char* expected) {
  if (!type) return false;
  if (auto rn = type->GetRegisteredName()) {
    if (rn->GetName().GetString() == expected) return true;
  }
  if (type->GetClass() == NamedTypeReferenceClass) {
    if (auto ntr = type->GetNamedTypeReference()) {
      if (ntr->GetName().GetString() == expected) return true;
    }
  }
  return false;
}

Ref<Type> resolve_callee_func_type(const HighLevelILInstruction& call_expr) {
  if (!call_expr.function) return nullptr;
  HighLevelILInstruction dest;
  if (call_expr.operation == HLIL_CALL) {
    dest = call_expr.GetDestExpr<HLIL_CALL>();
  } else if (call_expr.operation == HLIL_CALL_SSA) {
    dest = call_expr.GetDestExpr<HLIL_CALL_SSA>();
  } else if (call_expr.operation == HLIL_TAILCALL) {
    dest = call_expr.GetDestExpr<HLIL_TAILCALL>();
  } else {
    return nullptr;
  }

  if (dest.operation == HLIL_CONST_PTR || dest.operation == HLIL_IMPORT) {
    const uint64_t addr = dest.GetConstant();
    if (auto fn = call_expr.function->GetFunction()) {
      if (auto view = fn->GetView()) {
        if (auto plat = fn->GetPlatform()) {
          if (auto callee = view->GetAnalysisFunction(plat, addr)) {
            if (auto fty = callee->GetType()) return fty;
          }
        }
        auto funcs = view->GetAnalysisFunctionsForAddress(addr);
        if (!funcs.empty() && funcs[0]) {
          if (auto fty = funcs[0]->GetType()) return fty;
        }
      }
    }
  }
  if (auto dt = dest.GetType().GetValue()) {
    if (dt->GetClass() == FunctionTypeClass) return dt;
    if (dt->GetClass() == PointerTypeClass) {
      if (auto ct = dt->GetChildType().GetValue(); ct && ct->GetClass() == FunctionTypeClass) return ct;
    }
  }
  return nullptr;
}

bool expr_has_type_name(const HighLevelILInstruction& expr, const char* expected, int depth = 0);

bool ssa_var_has_type_name(HighLevelILFunction* ssa, Function* fn, const SSAVariable& sv, const char* expected,
                           int depth) {
  if (!ssa || !fn || depth > 4) return false;
  if (auto vt = fn->GetVariableType(sv.var).GetValue(); vt && type_has_name(vt, expected)) return true;
  const size_t def_idx = ssa->GetSSAVarDefinition(sv);
  if (def_idx >= ssa->GetExprCount()) return false;
  const auto def = ssa->GetExpr(def_idx);
  switch (def.operation) {
    case HLIL_VAR_INIT_SSA:
      return expr_has_type_name(def.GetSourceExpr<HLIL_VAR_INIT_SSA>(), expected, depth + 1);
    case HLIL_ASSIGN:
      return expr_has_type_name(def.GetSourceExpr<HLIL_ASSIGN>(), expected, depth + 1);
    case HLIL_ASSIGN_MEM_SSA:
      return expr_has_type_name(def.GetSourceExpr<HLIL_ASSIGN_MEM_SSA>(), expected, depth + 1);
    case HLIL_ASSIGN_UNPACK:
      return expr_has_type_name(def.GetSourceExpr<HLIL_ASSIGN_UNPACK>(), expected, depth + 1);
    case HLIL_ASSIGN_UNPACK_MEM_SSA:
      return expr_has_type_name(def.GetSourceExpr<HLIL_ASSIGN_UNPACK_MEM_SSA>(), expected, depth + 1);
    case HLIL_VAR_PHI: {
      for (const auto& src_sv : def.GetSourceSSAVariables<HLIL_VAR_PHI>()) {
        if (src_sv == sv) continue;
        if (ssa_var_has_type_name(ssa, fn, src_sv, expected, depth + 1)) return true;
      }
      return false;
    }
    default:
      return false;
  }
}

bool expr_has_type_name(const HighLevelILInstruction& expr, const char* expected, int depth) {
  if (depth > 4 || !expr.function) return false;
  if (auto t = expr.GetType().GetValue(); t && type_has_name(t, expected)) return true;

  switch (expr.operation) {
    case HLIL_SX:
    case HLIL_ZX:
    case HLIL_LOW_PART:
      return expr_has_type_name(expr.GetSourceExpr(), expected, depth + 1);

    case HLIL_CALL:
    case HLIL_CALL_SSA:
    case HLIL_TAILCALL: {
      if (auto fty = resolve_callee_func_type(expr)) {
        if (auto rt = fty->GetChildType().GetValue(); rt && type_has_name(rt, expected)) return true;
      }
      return false;
    }

    case HLIL_VAR:
    case HLIL_VAR_SSA: {
      auto fn = expr.function->GetFunction();
      if (!fn) return false;
      const Variable var = (expr.operation == HLIL_VAR) ? expr.GetVariable<HLIL_VAR>()
                                                        : expr.GetSSAVariable<HLIL_VAR_SSA>().var;
      if (auto vt = fn->GetVariableType(var).GetValue(); vt && type_has_name(vt, expected)) return true;

      // BN's HLIL type propagator unwraps scalar typedefs (`typedef uint32_t Ps2VifCode`) on local vars.
      // Follow SSA definitions (and PHIs) to recover the producer typedef!
      Ref<HighLevelILFunction> ssa = expr.function->GetSSAForm();
      if (!ssa) return false;
      SSAVariable sv;
      if (expr.operation == HLIL_VAR_SSA) {
        sv = expr.GetSSAVariable<HLIL_VAR_SSA>();
      } else {
        const size_t ssa_idx = expr.function->GetSSAExprIndex(expr.exprIndex);
        if (ssa_idx >= ssa->GetExprCount()) return false;
        const auto ssa_e = ssa->GetExpr(ssa_idx);
        if (ssa_e.operation != HLIL_VAR_SSA) return false;
        sv = ssa_e.GetSSAVariable<HLIL_VAR_SSA>();
      }
      return ssa_var_has_type_name(ssa, fn, sv, expected, depth + 1);
    }

    default:
      return false;
  }
}

bool unwrap_cast_parents(const HighLevelILInstruction& instr, HighLevelILInstruction& out_child,
                         HighLevelILInstruction& out_parent) {
  if (!instr.function || !instr.HasParent()) return false;
  HighLevelILInstruction cur = instr;
  HighLevelILInstruction parent = cur.GetParent();
  for (int hop = 0; hop < 3 && parent.exprIndex != cur.exprIndex &&
                    (parent.operation == HLIL_SX || parent.operation == HLIL_ZX || parent.operation == HLIL_LOW_PART);
       ++hop) {
    if (!parent.HasParent()) return false;
    cur = parent;
    parent = cur.GetParent();
  }
  if (parent.exprIndex == cur.exprIndex) return false;
  out_child = cur;
  out_parent = parent;
  return true;
}

bool parent_context_matches(const HighLevelILInstruction& instr, const char* expected) {
  HighLevelILInstruction cur, parent;
  if (!unwrap_cast_parents(instr, cur, parent)) return false;

  switch (parent.operation) {
    case HLIL_CMP_E:
    case HLIL_CMP_NE: {
      const auto left = parent.GetLeftExpr();
      const auto right = parent.GetRightExpr();
      if (left.exprIndex == cur.exprIndex) return expr_has_type_name(right, expected);
      if (right.exprIndex == cur.exprIndex) return expr_has_type_name(left, expected);
      return false;
    }
    case HLIL_ASSIGN: {
      const auto dest = parent.GetDestExpr<HLIL_ASSIGN>();
      return dest.exprIndex != cur.exprIndex && expr_has_type_name(dest, expected);
    }
    case HLIL_ASSIGN_MEM_SSA: {
      const auto dest = parent.GetDestExpr<HLIL_ASSIGN_MEM_SSA>();
      return dest.exprIndex != cur.exprIndex && expr_has_type_name(dest, expected);
    }
    case HLIL_VAR_INIT: {
      const auto var = parent.GetDestVariable<HLIL_VAR_INIT>();
      auto fn = instr.function->GetFunction();
      if (!fn) return false;
      auto vt = fn->GetVariableType(var).GetValue();
      return vt && type_has_name(vt, expected);
    }
    case HLIL_VAR_INIT_SSA: {
      const auto sv = parent.GetDestSSAVariable<HLIL_VAR_INIT_SSA>();
      auto fn = instr.function->GetFunction();
      if (!fn) return false;
      auto vt = fn->GetVariableType(sv.var).GetValue();
      return vt && type_has_name(vt, expected);
    }
    case HLIL_RET: {
      auto fn = instr.function->GetFunction();
      if (!fn) return false;
      auto rt = fn->GetReturnType().GetValue();
      return rt && type_has_name(rt, expected);
    }
    case HLIL_CASE: {
      if (!parent.HasParent()) return false;
      const auto sw = parent.GetParent();
      if (sw.operation != HLIL_SWITCH) return false;
      return expr_has_type_name(sw.GetConditionExpr<HLIL_SWITCH>(), expected);
    }
    case HLIL_CALL:
    case HLIL_CALL_SSA:
    case HLIL_TAILCALL: {
      auto fty = resolve_callee_func_type(parent);
      if (!fty) return false;
      const auto params = fty->GetParameters();
      const auto args = parent.GetParameterExprs();
      size_t idx = 0;
      for (const auto& arg : args) {
        if (arg.exprIndex == cur.exprIndex) {
          if (idx < params.size()) {
            auto pt = params[idx].type.GetValue();
            return pt && type_has_name(pt, expected);
          }
          return false;
        }
        ++idx;
      }
      return false;
    }
    default:
      return false;
  }
}

bool is_ps2_hlil_func(HighLevelILFunction* func) {
  if (!func) return false;
  auto fn = func->GetFunction();
  if (!fn) return false;
  auto plat = fn->GetPlatform();
  if (!plat) return false;
  const std::string& n = plat->GetName();
  return n == "ps2-ee" || n == "ps2-vu0" || n == "ps2-vu1";
}

const char* vif_cmd_name(uint8_t cmd) {
  switch (cmd) {
    case 0x00: return "NOP";
    case 0x01: return "STCYCL";
    case 0x02: return "OFFSET";
    case 0x03: return "BASE";
    case 0x04: return "ITOP";
    case 0x05: return "STMOD";
    case 0x06: return "MSKPATH3";
    case 0x07: return "MARK";
    case 0x10: return "FLUSHE";
    case 0x11: return "FLUSH";
    case 0x13: return "FLUSHA";
    case 0x14: return "MSCAL";
    case 0x15: return "MSCALF";
    case 0x17: return "MSCNT";
    case 0x20: return "STMASK";
    case 0x30: return "STROW";
    case 0x31: return "STCOL";
    case 0x4A: return "MPG";
    case 0x50: return "DIRECT";
    case 0x51: return "DIRECTHL";
    default: return nullptr;
  }
}

class Ps2VifCodeRenderer final : public ConstantRenderer {
 public:
  Ps2VifCodeRenderer() : ConstantRenderer("ps2psp.ps2.vif_code") {}

  bool IsValidForType(HighLevelILFunction* func, Type* type) override {
    if (!is_ps2_hlil_func(func) || !type) return false;
    if (type_has_name(type, "Ps2VifCode")) return true;
    const size_t w = type->GetWidth();
    return type->GetClass() == IntegerTypeClass && (w == 4 || w == 8);
  }

  bool RenderConstant(const HighLevelILInstruction& instr, Type* type, int64_t val,
                      HighLevelILTokenEmitter& tokens, DisassemblySettings*,
                      BNOperatorPrecedence) override {
    if (!is_ps2_hlil_func(instr.function)) return false;
    if (!type_has_name(type, "Ps2VifCode") && !parent_context_matches(instr, "Ps2VifCode")) {
      return false;
    }

    const uint32_t u = static_cast<uint32_t>(val);
    const bool irq = (u >> 31) & 1u;
    const uint8_t cmd = static_cast<uint8_t>((u >> 24) & 0x7Fu);
    const uint8_t num = static_cast<uint8_t>((u >> 16) & 0xFFu);
    const uint16_t imm = static_cast<uint16_t>(u & 0xFFFFu);

    if ((cmd & 0x60u) == 0x60u) {
      // VIF UNPACK: [4]=m(mask), [3:2]=vn (S/V2/V3/V4), [1:0]=vl (32/16/8/5)
      static constexpr const char* kVn[4] = {"S", "V2", "V3", "V4"};
      static constexpr const char* kVl[4] = {"32", "16", "8", "5"};
      const uint8_t vn = (cmd >> 2) & 3u;
      const uint8_t vl = cmd & 3u;
      const bool masked = (cmd & 0x10u) != 0;
      const uint32_t count = (num == 0) ? 256u : num;
      const uint32_t addr = imm & 0x3FFu;
      const bool usn = (imm & 0x4000u) != 0;
      const bool flg = (imm & 0x8000u) != 0;

      std::string fmt = std::string(kVn[vn]) + "_" + kVl[vl];
      if (masked) fmt += "_M";

      char abuf[16];
      std::snprintf(abuf, sizeof(abuf), "0x%x", addr);

      tokens.Append(CodeSymbolToken, "VIF_UNPACK");
      tokens.AppendOpenParen();
      tokens.Append(TypeNameToken, fmt);
      tokens.Append(TextToken, ", ");
      tokens.Append(IntegerToken, std::to_string(count), count);
      tokens.Append(TextToken, ", ");
      tokens.Append(IntegerToken, abuf, addr);
      if (flg) tokens.Append(TextToken, ", FLG");
      if (usn) tokens.Append(TextToken, ", USN");
      if (irq) tokens.Append(TextToken, ", IRQ");
      tokens.AppendCloseParen();
      return true;
    }

    const char* cname = vif_cmd_name(cmd);
    tokens.Append(CodeSymbolToken, "VIF_CMD");
    tokens.AppendOpenParen();
    if (cname) {
      tokens.Append(TypeNameToken, cname);
    } else {
      char cbuf[16];
      std::snprintf(cbuf, sizeof(cbuf), "0x%02x", cmd);
      tokens.Append(IntegerToken, cbuf, cmd);
    }
    if (cmd == 0x4Au) {
      const uint32_t count = (num == 0) ? 256u : num;
      char ibuf[16];
      std::snprintf(ibuf, sizeof(ibuf), "0x%x", imm);
      tokens.Append(TextToken, ", num=");
      tokens.Append(IntegerToken, std::to_string(count), count);
      tokens.Append(TextToken, ", ");
      tokens.Append(IntegerToken, ibuf, imm);
    } else if (num != 0 || imm != 0) {
      char ibuf[16];
      std::snprintf(ibuf, sizeof(ibuf), "0x%x", imm);
      if (num != 0) {
        tokens.Append(TextToken, ", num=");
        tokens.Append(IntegerToken, std::to_string(num), num);
      }
      tokens.Append(TextToken, ", ");
      tokens.Append(IntegerToken, ibuf, imm);
    }
    if (irq) tokens.Append(TextToken, ", IRQ");
    tokens.AppendCloseParen();
    return true;
  }
};

class Ps2DmaTagDataRenderer final : public DataRenderer {
 public:
  bool IsValidForData(BinaryView*, uint64_t, Type* type,
                      std::vector<std::pair<Type*, size_t>>& context) override {
    return DataRenderer::IsStructOfTypeName(type, "Ps2DmaTag", context);
  }

  std::vector<DisassemblyTextLine> GetLinesForData(
      BinaryView* data, uint64_t addr, Type*, const std::vector<InstructionTextToken>& prefix,
      size_t, std::vector<std::pair<Type*, size_t>>&, const std::string&) override {
    uint8_t b[16];
    if (!data || data->Read(b, addr, sizeof(b)) < sizeof(b)) return {};

    static constexpr const char* kIds[8] = {"REFE", "CNT", "NEXT", "REF", "REFS", "CALL", "RET", "END"};
    const uint16_t qwc = loader::rd_u16_le(b + 0);
    const uint8_t id_flags = b[3];
    const uint8_t pce = (id_flags >> 2) & 3u;
    const uint8_t id = (id_flags >> 4) & 7u;
    const bool irq = (id_flags >> 7) & 1u;
    const uint32_t raw_addr = loader::rd_u32_le(b + 4);
    const bool spr = (raw_addr >> 31) & 1u;
    const uint32_t dma_addr = raw_addr & 0x7FFFFFF0u;
    const uint32_t vif0 = loader::rd_u32_le(b + 8);
    const uint32_t vif1 = loader::rd_u32_le(b + 12);

    char buf[160];
    std::snprintf(buf, sizeof(buf), "(%s, qwc=%u, addr=0x%08x%s%s%s, vif=[0x%08x, 0x%08x])",
                  kIds[id], qwc, dma_addr, spr ? "|SPR" : "", irq ? ", IRQ" : "",
                  pce ? ", PCE" : "", vif0, vif1);

    DisassemblyTextLine line;
    line.addr = addr;
    line.tokens = prefix;
    line.tokens.emplace_back(CodeSymbolToken, "DMATAG");
    line.tokens.emplace_back(TextToken, buf);
    return {line};
  }
};

class Ps2GifTagDataRenderer final : public DataRenderer {
 public:
  bool IsValidForData(BinaryView*, uint64_t, Type* type,
                      std::vector<std::pair<Type*, size_t>>& context) override {
    return DataRenderer::IsStructOfTypeName(type, "Ps2GifTag", context);
  }

  std::vector<DisassemblyTextLine> GetLinesForData(
      BinaryView* data, uint64_t addr, Type*, const std::vector<InstructionTextToken>& prefix,
      size_t, std::vector<std::pair<Type*, size_t>>&, const std::string&) override {
    uint8_t b[16];
    if (!data || data->Read(b, addr, sizeof(b)) < sizeof(b)) return {};

    const uint64_t lo = static_cast<uint64_t>(loader::rd_u32_le(b + 0)) |
                        (static_cast<uint64_t>(loader::rd_u32_le(b + 4)) << 32);
    const uint64_t hi = static_cast<uint64_t>(loader::rd_u32_le(b + 8)) |
                        (static_cast<uint64_t>(loader::rd_u32_le(b + 12)) << 32);

    static constexpr const char* kFlg[4] = {"PACKED", "REGLIST", "IMAGE", "DISABLE"};
    static constexpr const char* kReg[16] = {
        "PRIM", "RGBAQ", "ST", "UV", "XYZF2", "XYZ2", "TEX0_1", "TEX0_2",
        "CLAMP_1", "CLAMP_2", "FOG", "R11", "XYZF3", "XYZ3", "A+D", "NOP"};

    const uint32_t nloop = static_cast<uint32_t>(lo & 0x7FFFu);
    const bool eop = ((lo >> 15) & 1u) != 0;
    const bool pre = ((lo >> 46) & 1u) != 0;
    const uint32_t prim = static_cast<uint32_t>((lo >> 47) & 0x7FFu);
    const uint32_t flg = static_cast<uint32_t>((lo >> 58) & 3u);
    uint32_t nreg = static_cast<uint32_t>((lo >> 60) & 0xFu);
    if (nreg == 0) nreg = 16;

    std::string regs_str;
    if (flg == 0 || flg == 1) {
      regs_str = ", regs=[";
      for (uint32_t i = 0; i < nreg; ++i) {
        if (i) regs_str += ",";
        regs_str += kReg[(hi >> (i * 4)) & 0xFu];
      }
      regs_str += "]";
    }

    char head[128];
    if (pre) {
      std::snprintf(head, sizeof(head), "(%s, nloop=%u, eop=%u, prim=0x%x, nreg=%u",
                    kFlg[flg], nloop, eop ? 1u : 0u, prim, nreg);
    } else {
      std::snprintf(head, sizeof(head), "(%s, nloop=%u, eop=%u, nreg=%u",
                    kFlg[flg], nloop, eop ? 1u : 0u, nreg);
    }

    DisassemblyTextLine line;
    line.addr = addr;
    line.tokens = prefix;
    line.tokens.emplace_back(CodeSymbolToken, "GIFTAG");
    line.tokens.emplace_back(TextToken, std::string(head) + regs_str + ")");
    return {line};
  }
};

class IopModHeaderDataRenderer final : public DataRenderer {
 public:
  bool IsValidForData(BinaryView*, uint64_t, Type* type,
                      std::vector<std::pair<Type*, size_t>>& context) override {
    return DataRenderer::IsStructOfTypeName(type, "IopModHeader", context);
  }

  std::vector<DisassemblyTextLine> GetLinesForData(
      BinaryView* data, uint64_t addr, Type*, const std::vector<InstructionTextToken>& prefix,
      size_t, std::vector<std::pair<Type*, size_t>>&, const std::string&) override {
    uint8_t b[0x3A] = {};
    const size_t n = data ? data->Read(b, addr, sizeof(b)) : 0;
    if (n < 28) return {};

    const uint32_t entry = loader::rd_u32_le(b + 4);
    const uint32_t gp = loader::rd_u32_le(b + 8);
    const uint32_t tsz = loader::rd_u32_le(b + 12);
    const uint32_t dsz = loader::rd_u32_le(b + 16);
    const uint32_t bsz = loader::rd_u32_le(b + 20);
    const uint16_t ver = loader::rd_u16_le(b + 24);
    const size_t name_max = std::min<size_t>(32, n - 26);
    const void* nul = std::memchr(b + 26, '\0', name_max);
    const std::string name(reinterpret_cast<const char*>(b + 26),
                           nul ? static_cast<size_t>(static_cast<const uint8_t*>(nul) - (b + 26)) : name_max);

    char tail[160];
    std::snprintf(tail, sizeof(tail), " v%u.%u entry=0x%x gp=0x%x text=0x%x data=0x%x bss=0x%x",
                  (ver >> 8) & 0xFFu, ver & 0xFFu, entry, gp, tsz, dsz, bsz);

    DisassemblyTextLine line;
    line.addr = addr;
    line.tokens = prefix;
    line.tokens.emplace_back(TypeNameToken, "IopModHeader");
    line.tokens.emplace_back(TextToken, " ");
    line.tokens.emplace_back(StringToken, "\"" + name + "\"");
    line.tokens.emplace_back(TextToken, tail);
    return {line};
  }
};

}  // namespace

void register_ps2_renderers() {
  ConstantRenderer::Register(new Ps2VifCodeRenderer());
  DataRendererContainer::RegisterTypeSpecificDataRenderer(new Ps2DmaTagDataRenderer());
  DataRendererContainer::RegisterTypeSpecificDataRenderer(new Ps2GifTagDataRenderer());
  DataRendererContainer::RegisterTypeSpecificDataRenderer(new IopModHeaderDataRenderer());
}

}  // namespace ps2psp::render
