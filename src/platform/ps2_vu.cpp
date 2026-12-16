#include "platform/ps2_vu.hpp"

#include "platform/platform_common.hpp"

using namespace BinaryNinja;

namespace ps2psp::platform {

std::pair<Ref<Platform>, Ref<Platform>> register_ps2_vu_platforms(Architecture* vu_arch) {
  auto cc = vu_arch->GetCallingConventionByName("ps2-vu-call");
  Ref<Platform> vu0 = new MipsElPlatform(vu_arch, "ps2-vu0");
  Ref<Platform> vu1 = new MipsElPlatform(vu_arch, "ps2-vu1");
  vu0->RegisterDefaultCallingConvention(cc);
  vu0->RegisterCdeclCallingConvention(cc);
  vu1->RegisterDefaultCallingConvention(cc);
  vu1->RegisterCdeclCallingConvention(cc);
  Platform::Register("ps2-vu0", vu0);
  Platform::Register("ps2-vu1", vu1);
  return {vu0, vu1};
}

}  // namespace ps2psp::platform
