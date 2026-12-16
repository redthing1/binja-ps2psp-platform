#include "analysis/ps2_ee_analysis.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_set>
#include <vector>

#include "data/ps2_ee_syscalls.hpp"
#include "loader/elf_common.hpp"

using namespace BinaryNinja;

namespace ps2psp::analysis {

namespace {

bool decode_li_v1(uint32_t w, int32_t& out_num) {
  const uint32_t hi16 = w & 0xFFFF0000u;
  // addiu/addi/daddiu/daddi $v1, $zero, imm16 (signed!)
  if (hi16 == 0x24030000u || hi16 == 0x20030000u || hi16 == 0x64030000u || hi16 == 0x60030000u) {
    out_num = static_cast<int16_t>(w & 0xFFFFu);
    return true;
  }
  // ori $v1, $zero, imm16 -> 0x3403xxxx (unsigned!)
  if (hi16 == 0x34030000u) {
    out_num = static_cast<int32_t>(w & 0xFFFFu);
    return true;
  }
  return false;
}

bool is_syscall_word(uint32_t w) { return (w & 0xFC00003Fu) == 0x0000000Cu; }
bool is_jr_ra(uint32_t w) { return w == 0x03E00008u; }

bool target_is_syscall_thunk(BinaryView* view, uint64_t target) {
  if (!view || !view->IsValidOffset(target) || !view->IsOffsetExecutable(target)) return false;
  uint8_t buf[64];
  const size_t n = view->Read(buf, target, sizeof(buf));
  if (n < 8) return false;
  bool saw_syscall = false;
  for (size_t off = 0; off + 4 <= n; off += 4) {
    const uint32_t w = loader::rd_u32_le(buf + off);
    if (is_syscall_word(w)) saw_syscall = true;
    if (is_jr_ra(w)) {
      if (!saw_syscall && off + 8 <= n && is_syscall_word(loader::rd_u32_le(buf + off + 4))) {
        saw_syscall = true;
      }
      return saw_syscall;
    }
  }
  return false;
}

bool should_auto_name(BinaryView* view, uint64_t addr) {
  auto sym = view->GetSymbolByAddress(addr);
  if (!sym) return true;
  if (!sym->IsAutoDefined()) return false;
  const std::string& raw = sym->GetRawName();
  return raw.rfind("sub_", 0) == 0 || raw.rfind("j_sub_", 0) == 0;
}

Ref<Type> to_c_abi_type(Ref<Type> sys_ty, Ref<CallingConvention> c_cc, bool noreturn) {
  if (!sys_ty || sys_ty->GetClass() != FunctionTypeClass) return nullptr;
  TypeBuilder tb = TypeBuilder::FunctionType(
      sys_ty->GetChildType(), c_cc, sys_ty->GetParameters(), sys_ty->HasVariableArguments());
  tb.SetPure(Confidence<bool>(false, BN_FULL_CONFIDENCE));
  if (noreturn || !sys_ty->CanReturn().GetValue()) {
    tb.SetFunctionCanReturn(Confidence<bool>(false, BN_FULL_CONFIDENCE));
  }
  return tb.Finalize();
}

void apply_ee_syscall_stub(BinaryView* view, Platform* plat, TypeLibrary* syscalls_tl,
                           CallingConvention* c_cc, uint64_t stub_addr, int32_t sys_num) {
  const auto* entry = data::lookup_ps2_ee_syscall(sys_num);
  std::string name;
  bool noreturn = false;
  if (entry) {
    name = entry->name;
    noreturn = entry->noreturn;
  } else {
    char buf[48];
    if (sys_num < 0) std::snprintf(buf, sizeof(buf), "ee_isyscall_%02X", static_cast<unsigned>(-sys_num));
    else std::snprintf(buf, sizeof(buf), "ee_syscall_%02X", static_cast<unsigned>(sys_num));
    name = buf;
  }

  // Avoid colliding with another function that already owns this symbol name.
  if (should_auto_name(view, stub_addr)) {
    std::string chosen = name;
    if (auto existing = view->GetSymbolByRawName(chosen); existing && existing->GetAddress() != stub_addr) {
      char buf[96];
      std::snprintf(buf, sizeof(buf), "%s_%llx", name.c_str(), static_cast<unsigned long long>(stub_addr));
      chosen = buf;
    }
    view->DefineAutoSymbol(new Symbol(FunctionSymbol, chosen, stub_addr));
  }

  Ref<Symbol> sym = view->GetSymbolByAddress(stub_addr);
  Ref<Type> c_ty;
  if (entry && syscalls_tl) {
    if (Ref<Type> sys_ty = syscalls_tl->GetNamedObject(QualifiedName(entry->name))) {
      c_ty = to_c_abi_type(sys_ty, c_cc, noreturn);
    }
  }

  Ref<Function> fn = view->AddFunctionForAnalysis(plat, stub_addr, false, c_ty);
  if (!fn) fn = view->GetAnalysisFunction(plat, stub_addr);
  if (fn && !fn->HasUserType()) {
    if (c_ty && sym) {
      fn->ApplyImportedTypes(sym, c_ty);
    } else if (c_ty) {
      fn->ApplyAutoDiscoveredType(c_ty);
    }
    fn->SetAutoPure(Confidence<bool>(false, BN_FULL_CONFIDENCE));
    if (noreturn) {
      fn->SetAutoCanReturn(Confidence<bool>(false, BN_FULL_CONFIDENCE));
    }
  }
}

void run_ee_activity(Ref<AnalysisContext> ctx) {
  if (!ctx) return;
  Ref<BinaryView> view = ctx->GetBinaryView();
  run_ps2_ee_analysis(view);
}

}  // namespace

void run_ps2_ee_analysis(BinaryView* view) {
  if (!view) return;
  Ref<Platform> plat = view->GetDefaultPlatform();
  if (!plat || plat->GetName() != "ps2-ee") return;
  Ref<Architecture> arch = plat->GetArchitecture();
  if (!arch) return;

  // Determine C calling convention (commercial ps2-eabi64 vs ps2sdk ps2-n32)
  bool use_n32 = false;
  if (auto md = view->QueryMetadata("ps2psp.ee_abi"); md && md->IsString()) {
    use_n32 = (md->GetString() == "ps2-n32");
  }
  Ref<CallingConvention> c_cc = arch->GetCallingConventionByName(use_n32 ? "ps2-n32" : "ps2-eabi64");
  if (!c_cc) c_cc = plat->GetDefaultCallingConvention();

  Ref<TypeLibrary> syscalls_tl;
  if (auto libs = plat->GetTypeLibrariesByName("SYSCALLS"); !libs.empty()) {
    syscalls_tl = libs[0];
  }

  std::unordered_set<uint64_t> matched;

  auto try_match_at = [&](uint64_t addr, const uint8_t* p, size_t avail) {
    if (avail < 8 || matched.count(addr)) return;
    const uint32_t w0 = loader::rd_u32_le(p + 0);
    const uint32_t w1 = loader::rd_u32_le(p + 4);

    // Pattern 1: addiu/addi/daddiu/daddi/ori $v1, $zero, N; syscall; jr $ra; [nop]
    int32_t sys_num = 0;
    if (avail >= 12 && decode_li_v1(w0, sys_num)) {
      const uint32_t w2 = loader::rd_u32_le(p + 8);
      if ((is_syscall_word(w1) && is_jr_ra(w2)) || (is_jr_ra(w1) && is_syscall_word(w2))) {
        if (sys_num >= -255 && sys_num <= 255) {
          matched.insert(addr);
          apply_ee_syscall_stub(view, plat, syscalls_tl, c_cc, addr, sys_num);
          return;
        }
      }
    }

    // Pattern 2: USE_KMODE indirect stub: j __syscall; addiu/addi/daddiu/daddi/ori $v1, $zero, N
    if ((w0 >> 26) == 0x02u && decode_li_v1(w1, sys_num)) {
      if (sys_num >= -255 && sys_num <= 255) {
        const uint64_t target = ((addr + 4) & 0xF0000000ull) | (static_cast<uint64_t>(w0 & 0x03FFFFFFu) << 2);
        if (target_is_syscall_thunk(view, target)) {
          matched.insert(addr);
          apply_ee_syscall_stub(view, plat, syscalls_tl, c_cc, addr, sys_num);
          return;
        }
      }
    }
  };

  // Pass 1: check all existing analysis functions first (handles arbitrary alignment & caller-referenced stubs).
  for (const auto& fn : view->GetAnalysisFunctionList()) {
    if (!fn) continue;
    const uint64_t start = fn->GetStart();
    uint8_t buf[16];
    const size_t n = view->Read(buf, start, sizeof(buf));
    try_match_at(start, buf, n);
  }

  // Pass 2: scan executable segments for unreferenced/un-swept EE syscall stubs (skipping interiors of functions).
  for (const auto& seg : view->GetSegments()) {
    if (!(seg->GetFlags() & SegmentExecutable)) continue;
    const uint64_t seg_start = seg->GetStart();
    const uint64_t seg_len = seg->GetLength();
    if (seg_len < 8 || seg_len > 0x04000000) continue;

    DataBuffer buf = view->ReadBuffer(seg_start, static_cast<size_t>(seg_len));
    const auto* p = static_cast<const uint8_t*>(buf.GetData());
    const size_t blen = buf.GetLength();
    for (size_t off = 0; off + 8 <= blen; off += 4) {
      const uint32_t w0 = loader::rd_u32_le(p + off);
      const uint32_t w1 = loader::rd_u32_le(p + off + 4);
      int32_t sys_num = 0;
      const bool cand_direct = (off + 12 <= blen) && decode_li_v1(w0, sys_num) &&
                               ((is_syscall_word(w1) && is_jr_ra(loader::rd_u32_le(p + off + 8))) ||
                                (is_jr_ra(w1) && is_syscall_word(loader::rd_u32_le(p + off + 8))));
      const bool cand_j = !cand_direct && ((w0 >> 26) == 0x02u) && decode_li_v1(w1, sys_num);
      if (!cand_direct && !cand_j) continue;

      const uint64_t addr = seg_start + off;
      if (matched.count(addr)) continue;
      // Never split an existing larger function body in half.
      auto containing = view->GetAnalysisFunctionsContainingAddress(addr);
      bool inside_other = false;
      for (const auto& f : containing) {
        if (f && f->GetStart() != addr) {
          inside_other = true;
          break;
        }
      }
      if (inside_other) continue;

      try_match_at(addr, p + off, blen - off);
    }
  }

  if (use_n32 && c_cc) {
    for (const auto& fn : view->GetAnalysisFunctionList()) {
      if (fn && !fn->HasUserType()) {
        fn->SetAutoCallingConvention(Confidence<Ref<CallingConvention>>(c_cc, BN_DEFAULT_CONFIDENCE));
      }
    }
  }
}

bool register_ps2_ee_activity(Workflow* moduleWorkflow) {
  if (!moduleWorkflow) return false;
  static const char* kConfig = R"({
    "name": "analysis.ps2psp.eeSyscalls",
    "title": "Recognize PS2 EE BIOS Syscall Stubs",
    "description": "Identifies PS2 EE BIOS syscall wrapper stubs (positive and negative ISR) and applies SYSCALLS prototypes and ABI conventions.",
    "role": "action",
    "eligibility": {
      "runOnce": true,
      "predicates": [
        {
          "type": "platform",
          "operator": "in",
          "value": ["ps2-ee"]
        }
      ]
    },
    "dependencies": {
      "downstream": ["core.module.update"]
    }
  })";
  auto act = moduleWorkflow->RegisterActivity(kConfig, run_ee_activity);
  return act && moduleWorkflow->Insert("core.module.finishUpdate", "analysis.ps2psp.eeSyscalls");
}

}  // namespace ps2psp::analysis
