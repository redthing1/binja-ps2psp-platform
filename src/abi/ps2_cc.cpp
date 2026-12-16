#include "abi/ps2_cc.hpp"

#include <algorithm>
#include <array>
#include <set>
#include <vector>

#include "mips/mips_types.hpp"
#include "vu/vu_types.hpp"

using namespace BinaryNinja;
using namespace ps2psp::mips;

namespace ps2psp::abi {

namespace {

constexpr std::array<uint32_t, 8> kEeIntArgs = {
    REG_A0, REG_A1, REG_A2, REG_A3, REG_T0, REG_T1, REG_T2, REG_T3,
};
constexpr std::array<uint32_t, 8> kEeFloatArgs = {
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

int64_t align_up(int64_t v, int64_t a) {
  if (a <= 1) return v;
  const int64_t r = v % a;
  return r ? (v + (a - r)) : v;
}

// ---------------------------------------------------------------------------
// 1. PS2 EE EABI64 (commercial Sony default) and N32 (modern ps2sdk EF_MIPS_ABI2)
// ---------------------------------------------------------------------------
class Ps2EeCallingConvention final : public CallingConvention {
 public:
  Ps2EeCallingConvention(Architecture* arch, const std::string& name, bool is_n32)
      : CallingConvention(arch, name), m_n32(is_n32) {}

  std::vector<uint32_t> GetCallerSavedRegisters() override {
    std::vector<uint32_t> r = {
        REG_AT, REG_V0, REG_V1, REG_A0, REG_A1, REG_A2, REG_A3,
        REG_T0, REG_T1, REG_T2, REG_T3, REG_T4, REG_T5, REG_T6, REG_T7,
        REG_T8, REG_T9, REG_RA, REG_LO, REG_HI, REG_LO1, REG_HI1, REG_SA, REG_FACC,
        gpr_hi(REG_AT), gpr_hi(REG_V0), gpr_hi(REG_V1),
        gpr_hi(REG_A0), gpr_hi(REG_A1), gpr_hi(REG_A2), gpr_hi(REG_A3),
        gpr_hi(REG_T0), gpr_hi(REG_T1), gpr_hi(REG_T2), gpr_hi(REG_T3),
        gpr_hi(REG_T4), gpr_hi(REG_T5), gpr_hi(REG_T6), gpr_hi(REG_T7),
        gpr_hi(REG_T8), gpr_hi(REG_T9), gpr_hi(REG_RA),
    };
    for (uint32_t f = 0; f < 20; ++f) r.push_back(fpr_reg(f));
    if (m_n32) {
      // N32 saves only even $f20,$f22..$f30; odd $f21..$f31 are caller-saved.
      for (uint32_t f = 21; f <= 31; f += 2) r.push_back(fpr_reg(f));
    }
    return r;
  }

  std::vector<uint32_t> GetCalleeSavedRegisters() override {
    std::vector<uint32_t> r = {
        REG_S0, REG_S1, REG_S2, REG_S3, REG_S4, REG_S5, REG_S6, REG_S7,
        REG_FP, REG_SP, REG_GP,
        gpr_hi(REG_S0), gpr_hi(REG_S1), gpr_hi(REG_S2), gpr_hi(REG_S3),
        gpr_hi(REG_S4), gpr_hi(REG_S5), gpr_hi(REG_S6), gpr_hi(REG_S7),
        gpr_hi(REG_FP), gpr_hi(REG_SP), gpr_hi(REG_GP),
    };
    if (m_n32) {
      for (uint32_t f = 20; f <= 30; f += 2) r.push_back(fpr_reg(f));
    } else {
      // Commercial Sony PS2 EABI64 saves ALL 12 FPRs $f20..$f31!
      for (uint32_t f = 20; f <= 31; ++f) r.push_back(fpr_reg(f));
    }
    return r;
  }

  std::vector<uint32_t> GetIntegerArgumentRegisters() override {
    return {kEeIntArgs.begin(), kEeIntArgs.end()};
  }
  std::vector<uint32_t> GetFloatArgumentRegisters() override {
    return {kEeFloatArgs.begin(), kEeFloatArgs.end()};
  }
  bool AreArgumentRegistersSharedIndex() override { return m_n32; }
  bool IsStackReservedForArgumentRegisters() override { return false; }

  uint32_t GetIntegerReturnValueRegister() override { return REG_V0; }
  uint32_t GetHighIntegerReturnValueRegister() override { return gpr_hi(REG_V0); }
  uint32_t GetFloatReturnValueRegister() override { return fpr_reg(0); }

  std::vector<uint32_t> GetGlobalPointerRegisters() override { return {}; }
  std::vector<uint32_t> GetImplicitlyDefinedRegisters() override { return {REG_ZERO, REG_GP}; }
  RegisterValue GetIncomingRegisterValue(uint32_t reg, Function* func) override {
    if (reg == REG_GP) return query_gp_metadata(func);
    return CallingConvention::GetIncomingRegisterValue(reg, func);
  }

  bool IsArgumentTypeRegisterCompatible(BinaryView* view, Type* type) override {
    if (!type) return true;
    auto t = resolve_named(view, type);
    return !t || t->GetWidth() <= 16;
  }

  bool IsReturnTypeRegisterCompatible(BinaryView* view, Type* type) override {
    if (!type) return true;
    auto t = resolve_named(view, type);
    return !t || t->GetWidth() <= 16;
  }

  ValueLocation GetReturnValueLocation(BinaryView* view, const ReturnValue& rv) override {
    auto t = resolve_named(view, rv.type.GetValue());
    if (!t || t->GetClass() == VoidTypeClass) return ValueLocation();
    if (is_f32_scalar(view, t)) return ValueLocation(Variable::Register(fpr_reg(0)));
    const size_t w = t->GetWidth();
    if (w <= 8) {
      // 1-8B int, pointer, AND 8B soft-float double all return in 64-bit $v0!
      return ValueLocation(Variable::Register(REG_V0));
    }
    if (w <= 16) {
      // 16B quadword (u_long128) returns in {$v0 (lo 8B), $v0_hi (hi 8B)}!
      return ValueLocation({
          ValueLocationComponent(Variable::Register(REG_V0), 0, 8),
          ValueLocationComponent(Variable::Register(gpr_hi(REG_V0)), 8, 8),
      });
    }
    // >16B returned indirectly via pointer passed in $a0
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

    // If return value is indirect via $a0, consume slot 0.
    if (returnValue.has_value() && returnValue->indirect) {
      ++ic;
      if (m_n32) ++fc;
    }

    auto reg_allowed = [&](uint32_t r) {
      return !permittedRegs.has_value() || permittedRegs->contains(r);
    };

    for (const auto& p : params) {
      auto t = resolve_named(view, p.type.GetValue());
      const size_t w = t ? std::max<size_t>(1, t->GetWidth()) : 4;
      const size_t align = t ? std::clamp<size_t>(t->GetAlignment(), 8, 16) : 8;

      if (is_f32_scalar(view, t)) {
        if (fc < kEeFloatArgs.size() && reg_allowed(kEeFloatArgs[fc])) {
          locs.emplace_back(Variable::Register(kEeFloatArgs[fc]));
          ++fc;
          if (m_n32) ic = std::max(ic, fc);
          continue;
        }
        stack_off = align_up(stack_off, 8);
        locs.emplace_back(Variable::StackOffset(stack_off));
        stack_off += 8;
        continue;
      }

      if (w <= 8) {
        // 1-8B int, ptr, or 8B soft-float double -> single 64-bit GPR!
        if (ic < kEeIntArgs.size() && reg_allowed(kEeIntArgs[ic])) {
          locs.emplace_back(Variable::Register(kEeIntArgs[ic]));
          ++ic;
          if (m_n32) fc = std::max(fc, ic);
          continue;
        }
        stack_off = align_up(stack_off, 8);
        locs.emplace_back(Variable::StackOffset(stack_off));
        stack_off += 8;
        continue;
      }

      if (w <= 16) {
        // 16B quadword (u_long128): single 128-bit GPR pair {r, r_hi}!
        if (ic < kEeIntArgs.size() && reg_allowed(kEeIntArgs[ic]) && reg_allowed(gpr_hi(kEeIntArgs[ic]))) {
          const uint32_t r = kEeIntArgs[ic];
          locs.emplace_back(std::vector<ValueLocationComponent>{
              ValueLocationComponent(Variable::Register(r), 0, 8),
              ValueLocationComponent(Variable::Register(gpr_hi(r)), 8, 8),
          });
          ++ic;
          if (m_n32) fc = std::max(fc, ic);
          continue;
        }
        stack_off = align_up(stack_off, static_cast<int64_t>(align));
        locs.emplace_back(Variable::StackOffset(stack_off));
        stack_off += 16;
        continue;
      }

      // >16B aggregate passed indirectly by pointer in GPR/stack
      if (ic < kEeIntArgs.size() && reg_allowed(kEeIntArgs[ic])) {
        locs.emplace_back(Variable::Register(kEeIntArgs[ic]), true);
        ++ic;
        if (m_n32) fc = std::max(fc, ic);
      } else {
        stack_off = align_up(stack_off, 8);
        locs.emplace_back(Variable::StackOffset(stack_off), true);
        stack_off += 8;
      }
    }
    return locs;
  }

 private:
  bool m_n32;
};

// ---------------------------------------------------------------------------
// 2. PS2 EE Syscall convention (4-byte REG_SYSCALL_NUM = LowPart(4, $v1))
// ---------------------------------------------------------------------------
class Ps2EeSyscallConvention final : public CallingConvention {
 public:
  explicit Ps2EeSyscallConvention(Architecture* arch) : CallingConvention(arch, "ps2-ee-syscall") {}

  bool IsEligibleForHeuristics() override { return false; }

  std::vector<uint32_t> GetCallerSavedRegisters() override {
    std::vector<uint32_t> r = {
        REG_AT, REG_V0, REG_V1, REG_A0, REG_A1, REG_A2, REG_A3,
        REG_T0, REG_T1, REG_T2, REG_T3, REG_T4, REG_T5, REG_T6, REG_T7,
        REG_T8, REG_T9, REG_LO, REG_HI, REG_LO1, REG_HI1, REG_SA, REG_FACC,
        REG_SYSCALL_NUM,
        gpr_hi(REG_AT), gpr_hi(REG_V0), gpr_hi(REG_V1),
        gpr_hi(REG_A0), gpr_hi(REG_A1), gpr_hi(REG_A2), gpr_hi(REG_A3),
        gpr_hi(REG_T0), gpr_hi(REG_T1), gpr_hi(REG_T2), gpr_hi(REG_T3),
        gpr_hi(REG_T4), gpr_hi(REG_T5), gpr_hi(REG_T6), gpr_hi(REG_T7),
        gpr_hi(REG_T8), gpr_hi(REG_T9),
    };
    for (uint32_t f = 0; f < 20; ++f) r.push_back(fpr_reg(f));
    return r;
  }
  std::vector<uint32_t> GetCalleeSavedRegisters() override {
    std::vector<uint32_t> r = {
        REG_S0, REG_S1, REG_S2, REG_S3, REG_S4, REG_S5, REG_S6, REG_S7,
        REG_FP, REG_SP, REG_GP, REG_RA,
        gpr_hi(REG_S0), gpr_hi(REG_S1), gpr_hi(REG_S2), gpr_hi(REG_S3),
        gpr_hi(REG_S4), gpr_hi(REG_S5), gpr_hi(REG_S6), gpr_hi(REG_S7),
        gpr_hi(REG_FP), gpr_hi(REG_SP), gpr_hi(REG_GP), gpr_hi(REG_RA),
    };
    for (uint32_t f = 20; f <= 31; ++f) r.push_back(fpr_reg(f));
    return r;
  }
  std::vector<uint32_t> GetIntegerArgumentRegisters() override {
    return {REG_SYSCALL_NUM, REG_A0, REG_A1, REG_A2, REG_A3, REG_T0, REG_T1, REG_T2, REG_T3};
  }
  uint32_t GetIntegerReturnValueRegister() override { return REG_V0; }
  std::vector<uint32_t> GetImplicitlyDefinedRegisters() override { return {REG_ZERO, REG_GP}; }
};

// ---------------------------------------------------------------------------
// 3. PS2 IOP O32 calling convention (MIPS I, no FPU, 16B stack home area)
// ---------------------------------------------------------------------------
class Ps2IopO32Convention final : public CallingConvention {
 public:
  explicit Ps2IopO32Convention(Architecture* arch) : CallingConvention(arch, "ps2-iop-o32") {}

  std::vector<uint32_t> GetCallerSavedRegisters() override {
    return {
        REG_AT, REG_V0, REG_V1, REG_A0, REG_A1, REG_A2, REG_A3,
        REG_T0, REG_T1, REG_T2, REG_T3, REG_T4, REG_T5, REG_T6, REG_T7,
        REG_T8, REG_T9, REG_RA, REG_LO, REG_HI,
    };
  }
  std::vector<uint32_t> GetCalleeSavedRegisters() override {
    return {REG_S0, REG_S1, REG_S2, REG_S3, REG_S4, REG_S5, REG_S6, REG_S7, REG_FP, REG_SP, REG_GP};
  }
  std::vector<uint32_t> GetIntegerArgumentRegisters() override { return {REG_A0, REG_A1, REG_A2, REG_A3}; }
  bool IsStackReservedForArgumentRegisters() override { return true; }
  uint32_t GetIntegerReturnValueRegister() override { return REG_V0; }
  uint32_t GetHighIntegerReturnValueRegister() override { return REG_V1; }
  std::vector<uint32_t> GetGlobalPointerRegisters() override { return {}; }
  std::vector<uint32_t> GetImplicitlyDefinedRegisters() override { return {REG_ZERO, REG_GP}; }
  RegisterValue GetIncomingRegisterValue(uint32_t reg, Function* func) override {
    if (reg == REG_GP) return query_gp_metadata(func);
    return CallingConvention::GetIncomingRegisterValue(reg, func);
  }
};

// ---------------------------------------------------------------------------
// 4. PS2 VU0/VU1 microcode calling convention
// ---------------------------------------------------------------------------
class Ps2VuCallConvention final : public CallingConvention {
 public:
  explicit Ps2VuCallConvention(Architecture* arch) : CallingConvention(arch, "ps2-vu-call") {}

  std::vector<uint32_t> GetCallerSavedRegisters() override {
    std::vector<uint32_t> r;
    for (uint8_t i = 1; i <= 15; ++i) r.push_back(vu::vi_reg(i));
    for (uint8_t vf = 1; vf <= 31; ++vf) {
      for (uint8_t l = 0; l < 4; ++l) r.push_back(vu::vf_reg(vf, l));
    }
    for (uint8_t l = 0; l < 4; ++l) r.push_back(vu::acc_reg(l));
    r.push_back(vu::VU_REG_I);
    r.push_back(vu::VU_REG_Q);
    r.push_back(vu::VU_REG_P);
    r.push_back(vu::VU_REG_R);
    r.push_back(vu::VU_REG_MAC);
    r.push_back(vu::VU_REG_STATUS);
    r.push_back(vu::VU_REG_CLIP);
    return r;
  }

  std::vector<uint32_t> GetCalleeSavedRegisters() override {
    return {vu::VU_REG_DATA_BASE, vu::VU_REG_SP};
  }

  std::vector<uint32_t> GetIntegerArgumentRegisters() override {
    return {vu::vi_reg(1), vu::vi_reg(2), vu::vi_reg(3), vu::vi_reg(4), vu::vi_reg(5), vu::vi_reg(6)};
  }

  std::vector<uint32_t> GetFloatArgumentRegisters() override {
    return {
        vu::vf_reg(1, 0), vu::vf_reg(1, 1), vu::vf_reg(1, 2), vu::vf_reg(1, 3),
        vu::vf_reg(2, 0), vu::vf_reg(2, 1), vu::vf_reg(2, 2), vu::vf_reg(2, 3),
    };
  }

  uint32_t GetIntegerReturnValueRegister() override { return vu::vi_reg(1); }
  uint32_t GetFloatReturnValueRegister() override { return vu::vf_reg(1, 0); }

  std::vector<uint32_t> GetImplicitlyDefinedRegisters() override {
    return {vu::vi_reg(0), vu::vf_reg(0, 0), vu::vf_reg(0, 1), vu::vf_reg(0, 2), vu::vf_reg(0, 3),
            vu::VU_REG_DATA_BASE};
  }

  RegisterValue GetIncomingRegisterValue(uint32_t reg, Function* func) override {
    if (reg == vu::VU_REG_DATA_BASE && func) {
      RegisterValue rv;
      rv.state = ConstantPointerValue;
      Ref<BinaryView> bv = func->GetView();
      if (bv) {
        if (Ref<Metadata> md = bv->QueryMetadata("ps2psp.vu_data_base"); md && md->IsUnsignedInteger()) {
          rv.value = static_cast<int64_t>(md->GetUnsignedInteger());
          return rv;
        }
      }
      Ref<Platform> plat = func->GetPlatform();
      if (plat && plat->GetName() == "ps2-vu0") {
        rv.value = 0x11004000;
      } else {
        rv.value = 0x1100C000;
      }
      return rv;
    }
    return CallingConvention::GetIncomingRegisterValue(reg, func);
  }
};

}  // namespace

void register_ps2_calling_conventions(Architecture* r5900_arch, Architecture* iop_arch, Architecture* vu_arch) {
  if (r5900_arch) {
    Ref<CallingConvention> eabi64 = new Ps2EeCallingConvention(r5900_arch, "ps2-eabi64", false);
    Ref<CallingConvention> n32 = new Ps2EeCallingConvention(r5900_arch, "ps2-n32", true);
    Ref<CallingConvention> ee_sys = new Ps2EeSyscallConvention(r5900_arch);
    r5900_arch->RegisterCallingConvention(eabi64);
    r5900_arch->RegisterCallingConvention(n32);
    r5900_arch->RegisterCallingConvention(ee_sys);
    r5900_arch->SetDefaultCallingConvention(eabi64);
  }
  if (iop_arch) {
    Ref<CallingConvention> o32 = new Ps2IopO32Convention(iop_arch);
    iop_arch->RegisterCallingConvention(o32);
    iop_arch->SetDefaultCallingConvention(o32);
  }
  if (vu_arch) {
    Ref<CallingConvention> vu_cc = new Ps2VuCallConvention(vu_arch);
    vu_arch->RegisterCallingConvention(vu_cc);
    vu_arch->SetDefaultCallingConvention(vu_cc);
  }
}

}  // namespace ps2psp::abi
