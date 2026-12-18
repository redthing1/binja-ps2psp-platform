#pragma once

#include <string>
#include <vector>

#include "binaryninjaapi.h"
#include "mips/mips_context.hpp"
#include "mips/mips_types.hpp"

namespace ps2psp::mips {

class MipsArchitecture final : public BinaryNinja::ArchitectureWithFunctionContext<MipsFnCtx> {
 public:
  explicit MipsArchitecture(MipsProfile profile);

  MipsProfile profile() const { return m_profile; }

  // BN 6.0 header omission workaround: expose FunctionLifterContext overload directly.
  MipsFnCtx* GetFunctionArchContext(const BinaryNinja::FunctionLifterContext& flc) const {
    return static_cast<MipsFnCtx*>(flc.GetFunctionArchContextRaw());
  }

  void FreeFunctionArchContext(MipsFnCtx* ctx) override { delete ctx; }

  BNEndianness GetEndianness() const override { return LittleEndian; }
  size_t GetAddressSize() const override { return 4; }
  size_t GetDefaultIntegerSize() const override { return 4; }
  size_t GetInstructionAlignment() const override { return 4; }
  size_t GetMaxInstructionLength() const override { return 4; }

  uint32_t GetStackPointerRegister() override { return REG_SP; }
  uint32_t GetLinkRegister() override { return REG_RA; }
  std::vector<uint32_t> GetGlobalRegisters() override;
  std::vector<uint32_t> GetSystemRegisters() override;

  std::vector<uint32_t> GetFullWidthRegisters() override;
  std::vector<uint32_t> GetAllRegisters() override;
  BNRegisterInfo GetRegisterInfo(uint32_t reg) override;
  std::string GetRegisterName(uint32_t reg) override;

  std::vector<uint32_t> GetAllFlags() override;
  std::string GetFlagName(uint32_t flag) override;
  BNFlagRole GetFlagRole(uint32_t flag, uint32_t semClass = 0) override;

  std::vector<uint32_t> GetAllIntrinsics() override;
  std::string GetIntrinsicName(uint32_t id) override;
  BNIntrinsicClass GetIntrinsicClass(uint32_t id) override;
  std::vector<BinaryNinja::NameAndType> GetIntrinsicInputs(uint32_t id) override;
  std::vector<BinaryNinja::Confidence<BinaryNinja::Ref<BinaryNinja::Type>>> GetIntrinsicOutputs(uint32_t id) override;

  bool GetInstructionInfo(const uint8_t* data, uint64_t addr, size_t maxLen,
                          BinaryNinja::InstructionInfo& result) override;
  bool GetInstructionText(const uint8_t* data, uint64_t addr, size_t& len,
                          std::vector<BinaryNinja::InstructionTextToken>& result) override;
  bool GetInstructionTextWithContext(const uint8_t* data, uint64_t addr, size_t& len, MipsFnCtx* context,
                                     std::vector<BinaryNinja::InstructionTextToken>& result) override;
  bool GetInstructionLowLevelIL(const uint8_t* data, uint64_t addr, size_t& len,
                                BinaryNinja::LowLevelILFunction& il) override;

  void AnalyzeBasicBlocks(BinaryNinja::Function* function, BinaryNinja::BasicBlockAnalysisContext& context) override;
  bool LiftFunction(BinaryNinja::LowLevelILFunction* function, BinaryNinja::FunctionLifterContext& context) override;

  bool ConvertToNop(uint8_t* data, uint64_t addr, size_t len) override;
  bool IsNeverBranchPatchAvailable(const uint8_t* data, uint64_t addr, size_t len) override;
  bool IsAlwaysBranchPatchAvailable(const uint8_t* data, uint64_t addr, size_t len) override;
  bool IsInvertBranchPatchAvailable(const uint8_t* data, uint64_t addr, size_t len) override;
  bool IsSkipAndReturnZeroPatchAvailable(const uint8_t* data, uint64_t addr, size_t len) override;
  bool IsSkipAndReturnValuePatchAvailable(const uint8_t* data, uint64_t addr, size_t len) override;
  bool AlwaysBranch(uint8_t* data, uint64_t addr, size_t len) override;
  bool InvertBranch(uint8_t* data, uint64_t addr, size_t len) override;
  bool SkipAndReturnValue(uint8_t* data, uint64_t addr, size_t len, uint64_t value) override;

 private:
  MipsProfile m_profile;
};

}  // namespace ps2psp::mips
