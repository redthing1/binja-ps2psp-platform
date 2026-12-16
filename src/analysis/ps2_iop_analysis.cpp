#include "analysis/ps2_iop_analysis.hpp"

#include "loader/ps2_iop_view.hpp"

using namespace BinaryNinja;

namespace ps2psp::analysis {

namespace {

void run_iop_activity(Ref<AnalysisContext> ctx) {
  if (!ctx) return;
  Ref<BinaryView> view = ctx->GetBinaryView();
  if (!view) return;
  Ref<Platform> plat = view->GetDefaultPlatform();
  if (!plat || plat->GetName() != "ps2-iop") return;
  loader::resolve_iop_irx_tables(view, plat);
}

}  // namespace

bool register_ps2_iop_activity(Workflow* moduleWorkflow) {
  if (!moduleWorkflow) return false;
  static const char* kConfig = R"({
    "name": "analysis.ps2psp.iopTables",
    "title": "Resolve PS2 IOP IRX Import/Export Tables",
    "description": "Scans PS2 IOP binaries for 0x41E00000 import and 0x41C00000 export tables and applies ps2-iop-sdk prototypes.",
    "role": "action",
    "eligibility": {
      "runOnce": true,
      "predicates": [
        {
          "type": "platform",
          "operator": "in",
          "value": ["ps2-iop"]
        }
      ]
    },
    "dependencies": {
      "downstream": ["core.module.update"]
    }
  })";
  auto act = moduleWorkflow->RegisterActivity(kConfig, run_iop_activity);
  return act && moduleWorkflow->Insert("core.module.finishUpdate", "analysis.ps2psp.iopTables");
}

}  // namespace ps2psp::analysis
