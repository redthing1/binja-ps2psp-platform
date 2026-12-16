#include "platform/ps2_vu.hpp"

#include <string>

#include "platform/clang_target.hpp"

using namespace BinaryNinja;

namespace ps2psp::platform {

namespace {

class Ps2VuPlatform final : public Platform {
 public:
  Ps2VuPlatform(Architecture* arch, const std::string& name) : Platform(arch, name) {}

  void AdjustTypeParserInput(Ref<TypeParser> parser, std::vector<std::string>& arguments,
                             std::vector<std::pair<std::string, std::string>>&) override {
    adjust_clang_target(std::move(parser), arguments, "mipsel-unknown-elf");
  }
};

}  // namespace

std::pair<Ref<Platform>, Ref<Platform>> register_ps2_vu_platforms(Architecture* vu_arch) {
  auto cc = vu_arch->GetCallingConventionByName("ps2-vu-call");
  Ref<Platform> vu0 = new Ps2VuPlatform(vu_arch, "ps2-vu0");
  Ref<Platform> vu1 = new Ps2VuPlatform(vu_arch, "ps2-vu1");
  vu0->RegisterDefaultCallingConvention(cc);
  vu0->RegisterCdeclCallingConvention(cc);
  vu1->RegisterDefaultCallingConvention(cc);
  vu1->RegisterCdeclCallingConvention(cc);
  Platform::Register("ps2-vu0", vu0);
  Platform::Register("ps2-vu1", vu1);
  return {vu0, vu1};
}

}  // namespace ps2psp::platform
