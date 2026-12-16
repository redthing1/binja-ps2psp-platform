#include "analysis/workflows.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_set>

#include "data/ps2_ee_syscalls.hpp"
#include "loader/ps2_iop_view.hpp"
#include "loader/psp_view.hpp"
#include "util.hpp"
#include "vu/vu_types.hpp"

using namespace BinaryNinja;

namespace ps2psp::analysis {

namespace {

// ---------------------------------------------------------------------------
// PS2 EE BIOS syscall stub recognition
// ---------------------------------------------------------------------------
bool decode_li_v1(uint32_t w, int32_t& out_num) {
  const uint32_t hi16 = w & 0xFFFF0000u;
  if (hi16 == 0x24030000u || hi16 == 0x20030000u || hi16 == 0x64030000u || hi16 == 0x60030000u) {
    out_num = static_cast<int16_t>(w & 0xFFFFu);
    return true;
  }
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
    const uint32_t w = rd_u32_le(buf + off);
    if (is_syscall_word(w)) saw_syscall = true;
    if (is_jr_ra(w)) {
      if (!saw_syscall && off + 8 <= n && is_syscall_word(rd_u32_le(buf + off + 4))) {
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
  TypeBuilder tb =
      TypeBuilder::FunctionType(sys_ty->GetChildType(), c_cc, sys_ty->GetParameters(), sys_ty->HasVariableArguments());
  tb.SetPure(Confidence<bool>(false, BN_FULL_CONFIDENCE));
  if (noreturn || !sys_ty->CanReturn().GetValue()) {
    tb.SetFunctionCanReturn(Confidence<bool>(false, BN_FULL_CONFIDENCE));
  }
  return tb.Finalize();
}

void apply_ee_syscall_stub(BinaryView* view, Platform* plat, TypeLibrary* syscalls_tl, CallingConvention* c_cc,
                           uint64_t stub_addr, int32_t sys_num) {
  const auto* entry = data::lookup_ps2_ee_syscall(sys_num);
  std::string name;
  bool noreturn = false;
  if (entry) {
    name = entry->name;
    noreturn = entry->noreturn;
  } else {
    char buf[48];
    if (sys_num < 0)
      std::snprintf(buf, sizeof(buf), "ee_isyscall_%02X", static_cast<unsigned>(-sys_num));
    else
      std::snprintf(buf, sizeof(buf), "ee_syscall_%02X", static_cast<unsigned>(sys_num));
    name = buf;
  }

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

bool match_ee_syscall_pattern(BinaryView* view, uint64_t addr, const uint8_t* p, size_t avail, int32_t& out_num) {
  if (avail < 8) return false;
  const uint32_t w0 = rd_u32_le(p + 0);
  const uint32_t w1 = rd_u32_le(p + 4);
  int32_t sys_num = 0;
  // Pattern 1: addiu/addi/daddiu/daddi/ori $v1, $zero, N; syscall; jr $ra
  if (avail >= 12 && decode_li_v1(w0, sys_num) && sys_num >= -255 && sys_num <= 255) {
    const uint32_t w2 = rd_u32_le(p + 8);
    if ((is_syscall_word(w1) && is_jr_ra(w2)) || (is_jr_ra(w1) && is_syscall_word(w2))) {
      out_num = sys_num;
      return true;
    }
  }
  // Pattern 2: USE_KMODE indirect stub: j __syscall; addiu/ori $v1, $zero, N
  if ((w0 >> 26) == 0x02u && decode_li_v1(w1, sys_num) && sys_num >= -255 && sys_num <= 255) {
    const uint64_t target = ((addr + 4) & 0xF0000000ull) | (static_cast<uint64_t>(w0 & 0x03FFFFFFu) << 2);
    if (target_is_syscall_thunk(view, target)) {
      out_num = sys_num;
      return true;
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// PS2 IOP IRX tables & PSP module tables + SDK prototypes
// ---------------------------------------------------------------------------
void run_iop_activity(Ref<AnalysisContext> ctx) {
  if (!ctx) return;
  Ref<BinaryView> view = ctx->GetBinaryView();
  if (!view) return;
  Ref<Platform> plat = view->GetDefaultPlatform();
  if (!plat || plat->GetName() != "ps2-iop") return;
  loader::resolve_iop_irx_tables(view, plat);
}

void run_psp_activity(Ref<AnalysisContext> ctx) {
  if (!ctx) return;
  Ref<BinaryView> view = ctx->GetBinaryView();
  if (!view) return;
  Ref<Platform> plat = view->GetDefaultPlatform();
  if (!plat || plat->GetName() != "psp-allegrex") return;

  if (auto md = view->QueryMetadata("ps2psp.modinfo_addr"); md && md->IsUnsignedInteger()) {
    loader::resolve_psp_module_tables(view, plat, md->GetUnsignedInteger());
  }

  Ref<TypeLibrary> sdk_tl;
  if (auto libs = plat->GetTypeLibrariesByName("psp-sdk"); !libs.empty()) sdk_tl = libs[0];
  if (!sdk_tl) return;

  for (const auto& fn : view->GetAnalysisFunctionList()) {
    if (!fn || fn->HasUserType()) continue;
    Ref<Symbol> sym = view->GetSymbolByAddress(fn->GetStart());
    if (!sym) continue;
    const std::string& name = sym->GetRawName();
    if (name.empty() || name.rfind("sub_", 0) == 0) continue;

    if (Ref<Type> fty = sdk_tl->GetNamedObject(QualifiedName(name))) {
      fn->ApplyImportedTypes(sym, fty);
      fn->SetAutoPure(Confidence<bool>(false, BN_FULL_CONFIDENCE));
      if (!fty->CanReturn().GetValue()) {
        fn->SetAutoCanReturn(Confidence<bool>(false, BN_FULL_CONFIDENCE));
      }
    } else if (sym->GetType() == ImportedFunctionSymbol) {
      fn->SetAutoPure(Confidence<bool>(false, BN_FULL_CONFIDENCE));
    }
  }
}

// ---------------------------------------------------------------------------
// PS2 VU entry-point discovery
// ---------------------------------------------------------------------------
bool is_vu_nop_packet(uint32_t lo, uint32_t hi) {
  if (lo == 0 && hi == 0) return true;
  if ((hi & 0xF8000000u) != 0) return false;
  return (hi & 0x07FFFFFFu) == 0x000002FFu && (lo == 0x8000033Cu || lo == 0x00000000u);
}

bool register_module_activity(Workflow* wf, const char* name, const char* title, const char* desc,
                              const char* platforms_json, const std::function<void(Ref<AnalysisContext>)>& fn) {
  const std::string cfg =
      std::string(R"({"name":")") + name + R"(","title":")" + title + R"(","description":")" + desc +
      R"(","role":"action","eligibility":{"runOnce":true,"predicates":[{"type":"platform","operator":"in","value":[)" +
      platforms_json + R"(]}]},"dependencies":{"downstream":["core.module.update"]}})";
  auto act = wf->RegisterActivity(cfg, fn);
  return act && wf->Insert("core.module.finishUpdate", name);
}

}  // namespace

void run_ps2_ee_analysis(BinaryView* view) {
  if (!view) return;
  Ref<Platform> plat = view->GetDefaultPlatform();
  if (!plat || plat->GetName() != "ps2-ee") return;
  Ref<Architecture> arch = plat->GetArchitecture();
  if (!arch) return;

  bool use_n32 = false;
  if (auto md = view->QueryMetadata("ps2psp.ee_abi"); md && md->IsString()) {
    use_n32 = (md->GetString() == "ps2-n32");
  }
  Ref<CallingConvention> c_cc = arch->GetCallingConventionByName(use_n32 ? "ps2-n32" : "ps2-eabi64");
  if (!c_cc) c_cc = plat->GetDefaultCallingConvention();

  Ref<TypeLibrary> syscalls_tl;
  if (auto libs = plat->GetTypeLibrariesByName("SYSCALLS"); !libs.empty()) syscalls_tl = libs[0];

  std::unordered_set<uint64_t> matched;

  auto try_match = [&](uint64_t addr, const uint8_t* p, size_t avail) {
    if (matched.count(addr)) return;
    int32_t sys_num = 0;
    if (match_ee_syscall_pattern(view, addr, p, avail, sys_num)) {
      matched.insert(addr);
      apply_ee_syscall_stub(view, plat, syscalls_tl, c_cc, addr, sys_num);
    }
  };

  for (const auto& fn : view->GetAnalysisFunctionList()) {
    if (!fn) continue;
    uint8_t buf[16];
    const size_t n = view->Read(buf, fn->GetStart(), sizeof(buf));
    try_match(fn->GetStart(), buf, n);
  }

  for (const auto& seg : view->GetSegments()) {
    if (!(seg->GetFlags() & SegmentExecutable)) continue;
    const uint64_t seg_start = seg->GetStart();
    const uint64_t seg_len = seg->GetLength();
    if (seg_len < 8 || seg_len > 0x04000000) continue;

    DataBuffer buf = view->ReadBuffer(seg_start, static_cast<size_t>(seg_len));
    const auto* p = static_cast<const uint8_t*>(buf.GetData());
    const size_t blen = buf.GetLength();
    for (size_t off = 0; off + 8 <= blen; off += 4) {
      const uint64_t addr = seg_start + off;
      if (matched.count(addr)) continue;
      int32_t sys_num = 0;
      if (!match_ee_syscall_pattern(view, addr, p + off, blen - off, sys_num)) continue;

      bool inside_other = false;
      for (const auto& f : view->GetAnalysisFunctionsContainingAddress(addr)) {
        if (f && f->GetStart() != addr) {
          inside_other = true;
          break;
        }
      }
      if (inside_other) continue;

      matched.insert(addr);
      apply_ee_syscall_stub(view, plat, syscalls_tl, c_cc, addr, sys_num);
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

void run_vu_entry_discovery(BinaryView* view) {
  if (!view) return;
  Ref<Platform> plat = view->GetDefaultPlatform();
  if (!plat || (plat->GetName() != "ps2-vu0" && plat->GetName() != "ps2-vu1")) return;

  for (const auto& seg : view->GetSegments()) {
    if (!(seg->GetFlags() & SegmentExecutable)) continue;
    const uint64_t seg_start = seg->GetStart();
    const uint64_t seg_len = seg->GetLength();
    if (seg_len < 24 || seg_len > 0x10000) continue;

    DataBuffer buf = view->ReadBuffer(seg_start, static_cast<size_t>(seg_len));
    const auto* p = static_cast<const uint8_t*>(buf.GetData());
    const size_t blen = buf.GetLength();

    for (size_t off = 0; off + 24 <= blen; off += 8) {
      const uint32_t hi = rd_u32_le(p + off + 4);
      if ((hi & 0x40000000u) == 0) continue;

      size_t cand_off = off + 16;
      while (cand_off + 8 <= blen && is_vu_nop_packet(rd_u32_le(p + cand_off), rd_u32_le(p + cand_off + 4))) {
        cand_off += 8;
      }
      if (cand_off + 8 > blen) break;

      vu::VuPacket pkt;
      const uint64_t cand_addr = seg_start + cand_off;
      if (!vu::decode_vu_packet(rd_u32_le(p + cand_off), rd_u32_le(p + cand_off + 4), cand_addr, pkt)) continue;
      if (!view->GetAnalysisFunctionsContainingAddress(cand_addr).empty()) continue;

      char name[48];
      std::snprintf(name, sizeof(name), "vu_entry_%04llx", static_cast<unsigned long long>(cand_addr));
      if (!view->GetSymbolByAddress(cand_addr)) {
        view->DefineAutoSymbol(new Symbol(FunctionSymbol, name, cand_addr));
      }
      view->AddFunctionForAnalysis(plat, cand_addr, false);
    }
  }
}

bool register_workflows() {
  Ref<Workflow> mod_wf = Workflow::GetOrCreate("core.module.metaAnalysis");
  if (!mod_wf) return false;
  mod_wf = mod_wf->Clone("core.module.metaAnalysis");
  if (!mod_wf) return false;

  bool ok = true;
  ok &= register_module_activity(
      mod_wf, "analysis.ps2psp.eeSyscalls", "Recognize PS2 EE BIOS Syscall Stubs",
      "Identifies PS2 EE BIOS syscall wrappers and applies SYSCALLS prototypes and ABI conventions.", R"("ps2-ee")",
      [](Ref<AnalysisContext> ctx) {
        if (ctx) run_ps2_ee_analysis(ctx->GetBinaryView());
      });
  ok &= register_module_activity(mod_wf, "analysis.ps2psp.iopTables", "Resolve PS2 IOP IRX Tables",
                                 "Discovers IOP IRX import/export headers and applies ps2-iop-sdk prototypes.",
                                 R"("ps2-iop")", run_iop_activity);
  ok &= register_module_activity(
      mod_wf, "analysis.ps2psp.pspTables", "Resolve PSP Module Tables & SDK Prototypes",
      "Applies PSP .lib.ent/.lib.stub NID resolutions, psp-sdk prototypes, and noreturn flags.", R"("psp-allegrex")",
      run_psp_activity);
  ok &=
      register_module_activity(mod_wf, "analysis.ps2psp.vuEntries", "Discover PS2 VU Microprogram Entries",
                               "Discovers additional VU0/VU1 microprogram entry points after [E]-bit halt delay slots.",
                               R"("ps2-vu0", "ps2-vu1")", [](Ref<AnalysisContext> ctx) {
                                 if (ctx) run_vu_entry_discovery(ctx->GetBinaryView());
                               });
  return ok && Workflow::RegisterWorkflow(mod_wf);
}

}  // namespace ps2psp::analysis
