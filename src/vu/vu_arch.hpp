#pragma once

#include <string>
#include <vector>

#include "binaryninjaapi.h"
#include "vu/vu_types.hpp"

namespace ps2psp::vu {

class VuArchitecture : public BinaryNinja::ArchitectureWithFunctionContext<VuFnCtx> {
 public:
  VuArchitecture();

  BNEndianness GetEndianness() const override { return LittleEndian; }
  size_t GetAddressSize() const override { return 4; }
  size_t GetDefaultIntegerSize() const override { return 4; }
  size_t GetInstructionAlignment() const override { return 8; }
  size_t GetMaxInstructionLength() const override { return 8; }
  size_t GetOpcodeDisplayLength() const override { return 8; }

  uint32_t GetStackPointerRegister() override { return VU_REG_SP; }
  uint32_t GetLinkRegister() override { return vi_reg(15); }
  std::vector<uint32_t> GetGlobalRegisters() override { return {VU_REG_DATA_BASE}; }
  std::vector<uint32_t> GetSystemRegisters() override;
  std::vector<uint32_t> GetFullWidthRegisters() override;
  std::vector<uint32_t> GetAllRegisters() override;
  BNRegisterInfo GetRegisterInfo(uint32_t reg) override;
  std::string GetRegisterName(uint32_t reg) override;

  std::vector<uint32_t> GetAllIntrinsics() override;
  std::string GetIntrinsicName(uint32_t intrinsic) override;
  BNIntrinsicClass GetIntrinsicClass(uint32_t intrinsic) override;
  std::vector<BinaryNinja::NameAndType> GetIntrinsicInputs(uint32_t intrinsic) override;
  std::vector<BinaryNinja::Confidence<BinaryNinja::Ref<BinaryNinja::Type>>> GetIntrinsicOutputs(
      uint32_t intrinsic) override;

  bool GetInstructionInfo(const uint8_t* data, uint64_t addr, size_t maxLen,
                          BinaryNinja::InstructionInfo& result) override;
  bool GetInstructionText(const uint8_t* data, uint64_t addr, size_t& len,
                          std::vector<BinaryNinja::InstructionTextToken>& result) override;
  bool GetInstructionTextWithContext(const uint8_t* data, uint64_t addr, size_t& len, VuFnCtx* context,
                                     std::vector<BinaryNinja::InstructionTextToken>& result) override;
  bool GetInstructionLowLevelIL(const uint8_t* data, uint64_t addr, size_t& len,
                                BinaryNinja::LowLevelILFunction& il) override;

  void AnalyzeBasicBlocks(BinaryNinja::Function* function, BinaryNinja::BasicBlockAnalysisContext& context) override;
  bool LiftFunction(BinaryNinja::LowLevelILFunction* function, BinaryNinja::FunctionLifterContext& context) override;

  void FreeFunctionArchContext(VuFnCtx* ctx) override { delete ctx; }

  // BN 6.0 SDK workaround: ArchitectureWithFunctionContext omits the FunctionLifterContext overload.
  VuFnCtx* GetFunctionArchContext(const BinaryNinja::FunctionLifterContext& flc) const {
    return static_cast<VuFnCtx*>(flc.GetFunctionArchContextRaw());
  }
};

}  // namespace ps2psp::vu
