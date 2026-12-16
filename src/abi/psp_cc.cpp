#include "abi/psp_cc.hpp"

#include <algorithm>
#include <array>
#include <set>
#include <vector>

#include "mips/mips_types.hpp"

using namespace BinaryNinja;
using namespace ps2psp::mips;

namespace ps2psp::abi {

namespace {

constexpr std::array<uint32_t, 8> kPspIntArgs = {
    REG_A0, REG_A1, REG_A2, REG_A3, REG_T0, REG_T1, REG_T2, REG_T3,
};
constexpr std::array<uint32_t, 8> kPspFloatArgs = {
    REG_F0 + 12, REG_F0 + 13, REG_F0 + 14, REG_F0 + 15,
    REG_F0 + 16, REG_F0 + 17, REG_F0 + 18, REG_F0 + 19,
};

Ref<Type> resolve_named(BinaryView* view, Ref<Type> t) {
  std::set<std::string> seen;
  while (t && t->GetClass() == NamedTypeReferenceClass && view) {
    auto ntr = t->GetNamedTypeReference();
    if (!ntr) break;
    const std::string key = ntr->GetTypeId().empty() ? ntr->GetName().GetString() : ntr->GetTypeId();
    if (!seen.insert(key).second) break;
    auto d = t->DerefNamedTypeReference(view);
    if (!d) break;
    t = d;
  }
  return t;
}

bool is_f32_scalar(BinaryView* view, Ref<Type> t) {
  t = resolve_named(view, std::move(t));
  return t && t->IsFloat() && t->GetWidth() == 4;
}

int64_t align_up(int64_t v, int64_t a) {
  if (a <= 1) return v;
  const int64_t r = v % a;
  return r ? (v + (a - r)) : v;
}

RegisterValue query_gp_metadata(Function* func) {
  RegisterValue rv;
  if (!func) return rv;
  Ref<BinaryView> bv = func->GetView();
  if (!bv) return rv;
  Ref<Metadata> md = bv->QueryMetadata("ps2psp.gp");
  if (md && md->IsUnsignedInteger()) {
    rv.state = ConstantPointerValue;
    rv.value = static_cast<int64_t>(md->GetUnsignedInteger());
  }
  return rv;
}

// ---------------------------------------------------------------------------
// 1. PSP Allegrex EABI32 (8 int regs, 8 4B float regs, all 12 $f20..$f31 saved,
//    aligned even-odd GPR pairs for 8-byte SceInt64 / SceOff / soft-float double)
// ---------------------------------------------------------------------------
class PspEabi32Convention final : public CallingConvention {
 public:
  explicit PspEabi32Convention(Architecture* arch) : CallingConvention(arch, "psp-eabi32") {}

  std::vector<uint32_t> GetCallerSavedRegisters() override {
    std::vector<uint32_t> r = {
        REG_AT, REG_V0, REG_V1, REG_A0, REG_A1, REG_A2, REG_A3,
        REG_T0, REG_T1, REG_T2, REG_T3, REG_T4, REG_T5, REG_T6, REG_T7,
        REG_T8, REG_T9, REG_RA, REG_LO, REG_HI,
    };
    for (uint32_t f = 0; f < 20; ++f) r.push_back(fpr_reg(f));
    return r;
  }

  std::vector<uint32_t> GetCalleeSavedRegisters() override {
    std::vector<uint32_t> r = {
        REG_S0, REG_S1, REG_S2, REG_S3, REG_S4, REG_S5, REG_S6, REG_S7,
        REG_FP, REG_SP, REG_GP,
    };
    // Commercial Sony PSP EABI32 saves ALL 12 FPRs $f20..$f31!
    for (uint32_t f = 20; f <= 31; ++f) r.push_back(fpr_reg(f));
    return r;
  }

  std::vector<uint32_t> GetIntegerArgumentRegisters() override {
    return {kPspIntArgs.begin(), kPspIntArgs.end()};
  }
  std::vector<uint32_t> GetFloatArgumentRegisters() override {
    return {kPspFloatArgs.begin(), kPspFloatArgs.end()};
  }
  bool AreArgumentRegistersSharedIndex() override { return false; }
  bool IsStackReservedForArgumentRegisters() override { return false; }

  uint32_t GetIntegerReturnValueRegister() override { return REG_V0; }
  uint32_t GetHighIntegerReturnValueRegister() override { return REG_V1; }
  uint32_t GetFloatReturnValueRegister() override { return fpr_reg(0); }

  std::vector<uint32_t> GetGlobalPointerRegisters() override { return {}; }
  std::vector<uint32_t> GetImplicitlyDefinedRegisters() override { return {REG_ZERO, REG_GP, REG_K1}; }
  RegisterValue GetIncomingRegisterValue(uint32_t reg, Function* func) override {
    if (reg == REG_GP) return query_gp_metadata(func);
    return CallingConvention::GetIncomingRegisterValue(reg, func);
  }

  bool IsArgumentTypeRegisterCompatible(BinaryView* view, Type* type) override {
    if (!type) return true;
    auto t = resolve_named(view, type);
    return !t || t->GetWidth() <= 8;
  }
  bool IsReturnTypeRegisterCompatible(BinaryView* view, Type* type) override {
    if (!type) return true;
    auto t = resolve_named(view, type);
    return !t || t->GetWidth() <= 8;
  }

  ValueLocation GetReturnValueLocation(BinaryView* view, const ReturnValue& rv) override {
    auto t = resolve_named(view, rv.type.GetValue());
    if (!t || t->GetClass() == VoidTypeClass) return ValueLocation();
    if (is_f32_scalar(view, t)) return ValueLocation(Variable::Register(fpr_reg(0)));
    const size_t w = t->GetWidth();
    if (w <= 4) return ValueLocation(Variable::Register(REG_V0));
    if (w <= 8) {
      // 8-byte SceInt64 / SceOff / soft-float double returns in ($v0, $v1)
      return ValueLocation({
          ValueLocationComponent(Variable::Register(REG_V0), 0, 4),
          ValueLocationComponent(Variable::Register(REG_V1), 4, 4),
      });
    }
    return ValueLocation(Variable::Register(REG_A0), true);
  }

  std::vector<ValueLocation> GetParameterLocations(BinaryView* view, const std::optional<ValueLocation>& returnValue,
                                                   const std::vector<FunctionParameter>& params,
                                                   const std::optional<std::set<uint32_t>>& permittedRegs) override {
    std::vector<ValueLocation> locs;
    locs.reserve(params.size());
    size_t ic = 0;
    size_t fc = 0;
    int64_t stack_off = 0;

    if (returnValue.has_value() && returnValue->indirect) ++ic;

    auto reg_allowed = [&](uint32_t r) {
      return !permittedRegs.has_value() || permittedRegs->contains(r);
    };

    for (const auto& p : params) {
      auto t = resolve_named(view, p.type.GetValue());
      const size_t w = t ? std::max<size_t>(1, t->GetWidth()) : 4;

      if (is_f32_scalar(view, t)) {
        if (fc < kPspFloatArgs.size() && reg_allowed(kPspFloatArgs[fc])) {
          locs.emplace_back(Variable::Register(kPspFloatArgs[fc]));
          ++fc;
          continue;
        }
        stack_off = align_up(stack_off, 4);
        locs.emplace_back(Variable::StackOffset(stack_off));
        stack_off += 4;
        continue;
      }

      if (w <= 4) {
        if (ic < kPspIntArgs.size() && reg_allowed(kPspIntArgs[ic])) {
          locs.emplace_back(Variable::Register(kPspIntArgs[ic]));
          ++ic;
          continue;
        }
        stack_off = align_up(stack_off, 4);
        locs.emplace_back(Variable::StackOffset(stack_off));
        stack_off += 4;
        continue;
      }

      if (w <= 8) {
        // EABI32 aligns 8-byte SceInt64 / SceOff / soft-float double to even-odd GPR pairs!
        if (ic & 1u) ++ic;
        if (ic + 1 < kPspIntArgs.size() && reg_allowed(kPspIntArgs[ic]) && reg_allowed(kPspIntArgs[ic + 1])) {
          locs.emplace_back(std::vector<ValueLocationComponent>{
              ValueLocationComponent(Variable::Register(kPspIntArgs[ic]), 0, 4),
              ValueLocationComponent(Variable::Register(kPspIntArgs[ic + 1]), 4, 4),
          });
          ic += 2;
          continue;
        }
        stack_off = align_up(stack_off, 8);
        locs.emplace_back(Variable::StackOffset(stack_off));
        stack_off += 8;
        continue;
      }

      // >8B aggregate passed indirectly by pointer
      if (ic < kPspIntArgs.size() && reg_allowed(kPspIntArgs[ic])) {
        locs.emplace_back(Variable::Register(kPspIntArgs[ic]), true);
        ++ic;
      } else {
        stack_off = align_up(stack_off, 4);
        locs.emplace_back(Variable::StackOffset(stack_off), true);
        stack_off += 4;
      }
    }
    return locs;
  }
};

// ---------------------------------------------------------------------------
// 2. PSP Syscall calling convention (4-byte REG_SYSCALL_NUM = imm20)
// ---------------------------------------------------------------------------
class PspSyscallConvention final : public CallingConvention {
 public:
  explicit PspSyscallConvention(Architecture* arch) : CallingConvention(arch, "psp-syscall") {}

  bool IsEligibleForHeuristics() override { return false; }

  std::vector<uint32_t> GetCallerSavedRegisters() override {
    std::vector<uint32_t> r = {
        REG_AT, REG_V0, REG_V1, REG_A0, REG_A1, REG_A2, REG_A3,
        REG_T0, REG_T1, REG_T2, REG_T3, REG_T4, REG_T5, REG_T6, REG_T7,
        REG_T8, REG_T9, REG_LO, REG_HI, REG_SYSCALL_NUM,
    };
    for (uint32_t f = 0; f < 20; ++f) r.push_back(fpr_reg(f));
    return r;
  }
  std::vector<uint32_t> GetCalleeSavedRegisters() override {
    std::vector<uint32_t> r = {
        REG_S0, REG_S1, REG_S2, REG_S3, REG_S4, REG_S5, REG_S6, REG_S7, REG_FP, REG_SP, REG_GP, REG_RA,
    };
    for (uint32_t f = 20; f <= 31; ++f) r.push_back(fpr_reg(f));
    return r;
  }
  std::vector<uint32_t> GetIntegerArgumentRegisters() override {
    return {REG_SYSCALL_NUM, REG_A0, REG_A1, REG_A2, REG_A3, REG_T0, REG_T1, REG_T2, REG_T3};
  }
  std::vector<uint32_t> GetFloatArgumentRegisters() override {
    return {kPspFloatArgs.begin(), kPspFloatArgs.end()};
  }
  uint32_t GetIntegerReturnValueRegister() override { return REG_V0; }
  uint32_t GetHighIntegerReturnValueRegister() override { return REG_V1; }
  uint32_t GetFloatReturnValueRegister() override { return fpr_reg(0); }
  std::vector<uint32_t> GetImplicitlyDefinedRegisters() override { return {REG_ZERO, REG_GP, REG_K1}; }
};

}  // namespace

void register_psp_calling_conventions(Architecture* allegrex_arch) {
  if (!allegrex_arch) return;
  Ref<CallingConvention> eabi32 = new PspEabi32Convention(allegrex_arch);
  Ref<CallingConvention> psp_sys = new PspSyscallConvention(allegrex_arch);
  allegrex_arch->RegisterCallingConvention(eabi32);
  allegrex_arch->RegisterCallingConvention(psp_sys);
  allegrex_arch->SetDefaultCallingConvention(eabi32);
}

}  // namespace ps2psp::abi
