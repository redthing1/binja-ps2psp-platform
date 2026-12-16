#include "analysis/workflows.hpp"

#include "analysis/ps2_ee_analysis.hpp"
#include "analysis/ps2_iop_analysis.hpp"
#include "analysis/psp_analysis.hpp"
#include "analysis/vu_analysis.hpp"
#include "binaryninjaapi.h"

using namespace BinaryNinja;

namespace ps2psp::analysis {

bool register_workflows() {
  Ref<Workflow> base = Workflow::Get("core.module.metaAnalysis");
  if (!base) return false;
  Ref<Workflow> modWf = base->Clone("core.module.metaAnalysis");
  if (!modWf) return false;

  if (!register_ps2_ee_activity(modWf) || !register_ps2_iop_activity(modWf) ||
      !register_psp_activity(modWf) || !register_vu_activity(modWf)) {
    return false;
  }
  return Workflow::RegisterWorkflow(modWf);
}

}  // namespace ps2psp::analysis
