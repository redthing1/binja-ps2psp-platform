#include "analysis/psp_analysis.hpp"

#include "data/psp_nids.hpp"
#include "loader/psp_view.hpp"

using namespace BinaryNinja;

namespace ps2psp::analysis {

namespace {

void run_psp_activity(Ref<AnalysisContext> ctx) {
  if (!ctx) return;
  Ref<BinaryView> view = ctx->GetBinaryView();
  if (!view) return;
  Ref<Platform> plat = view->GetDefaultPlatform();
  if (!plat || plat->GetName() != "psp-allegrex") return;

  // Ensure SceModuleInfo exports/imports are resolved (idempotent; also covers ELF-loaded or raw PSP dumps).
  if (auto md = view->QueryMetadata("ps2psp.modinfo_addr"); md && md->IsUnsignedInteger()) {
    loader::resolve_psp_module_tables(view, plat, md->GetUnsignedInteger());
  }

  // Ensure any known PSP SDK symbol on an analyzed function has its curated prototype & noreturn flag.
  Ref<TypeLibrary> sdk_tl;
  if (auto libs = plat->GetTypeLibrariesByName("psp-sdk"); !libs.empty()) {
    sdk_tl = libs[0];
  }
  if (!sdk_tl) return;

  for (const auto& fn : view->GetAnalysisFunctionList()) {
    if (!fn || fn->HasUserType()) continue;
    Ref<Symbol> sym = view->GetSymbolByAddress(fn->GetStart());
    if (!sym) continue;
    const std::string& name = sym->GetRawName();
    if (name.empty() || name.rfind("sub_", 0) == 0) continue;

    Ref<Type> fty = sdk_tl->GetNamedObject(QualifiedName(name));
    if (fty) {
      fn->ApplyImportedTypes(sym, fty);
      fn->SetAutoPure(Confidence<bool>(false, BN_FULL_CONFIDENCE));
      if (!fty->CanReturn().GetValue()) {
        fn->SetAutoCanReturn(Confidence<bool>(false, BN_FULL_CONFIDENCE));
      }
    } else {
      if (sym->GetType() == ImportedFunctionSymbol) {
        fn->SetAutoPure(Confidence<bool>(false, BN_FULL_CONFIDENCE));
      }
      if (const auto* pe = data::lookup_psp_proto(name); pe && pe->noreturn) {
        fn->SetAutoCanReturn(Confidence<bool>(false, BN_FULL_CONFIDENCE));
      }
    }
  }
}

}  // namespace

bool register_psp_activity(Workflow* moduleWorkflow) {
  if (!moduleWorkflow) return false;
  static const char* kConfig = R"({
    "name": "analysis.ps2psp.pspTables",
    "title": "Resolve PSP Module Tables & SDK Prototypes",
    "description": "Applies PSP .lib.ent/.lib.stub NID resolutions, psp-sdk C prototypes, and noreturn flags.",
    "role": "action",
    "eligibility": {
      "runOnce": true,
      "predicates": [
        {
          "type": "platform",
          "operator": "in",
          "value": ["psp-allegrex"]
        }
      ]
    },
    "dependencies": {
      "downstream": ["core.module.update"]
    }
  })";
  auto act = moduleWorkflow->RegisterActivity(kConfig, run_psp_activity);
  return act && moduleWorkflow->Insert("core.module.finishUpdate", "analysis.ps2psp.pspTables");
}

}  // namespace ps2psp::analysis
