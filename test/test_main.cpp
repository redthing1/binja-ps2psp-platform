#include <iostream>
#include <string>

#include "binaryninjaapi.h"
#include "test_harness.hpp"

extern "C" bool CorePluginInit();

TEST_CASE("ps2 and psp MIPS architectures register cleanly") {
  REQUIRE(BinaryNinja::Architecture::GetByName("ps2-iop") != nullptr);
  REQUIRE(BinaryNinja::Architecture::GetByName("ps2-r5900") != nullptr);
  REQUIRE(BinaryNinja::Architecture::GetByName("psp-allegrex") != nullptr);
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: ps2psp_platform_test <bundled-plugin-directory> [filter]\n";
    return 2;
  }
  BinaryNinja::SetBundledPluginDirectory(argv[1]);
  if (!BinaryNinja::InitPlugins(false) || !CorePluginInit()) {
    std::cerr << "failed to initialize Binary Ninja or PS2/PSP Platform\n";
    return 1;
  }
  std::string filter = (argc >= 3) ? argv[2] : "";
  const int rc = ps2psp::test::run_all(filter);
  BNShutdown();
  return rc;
}
