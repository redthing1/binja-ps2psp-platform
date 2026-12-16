#include "platform/psp.hpp"

#include <string>
#include <unordered_map>

#include "data/psp_nids.hpp"
#include "platform/clang_target.hpp"

using namespace BinaryNinja;

namespace ps2psp::platform {

namespace {

class PspPlatform final : public Platform {
 public:
  explicit PspPlatform(Architecture* arch) : Platform(arch, "psp-allegrex") {}

  void AdjustTypeParserInput(Ref<TypeParser> parser, std::vector<std::string>& arguments,
                             std::vector<std::pair<std::string, std::string>>&) override {
    adjust_clang_target(std::move(parser), arguments, "mipsel-unknown-elf");
  }
};

void register_psp_typelib(Architecture* arch, Ref<Platform> plat, Ref<CallingConvention> cc) {
  Ref<TypeLibrary> tl = new TypeLibrary(arch, "psp-sdk");
  tl->AddPlatform(plat);

  auto u8 = Type::IntegerType(1, false);
  auto i8 = Type::IntegerType(1, true);
  auto u16 = Type::IntegerType(2, false);
  auto i16 = Type::IntegerType(2, true);
  auto u32 = Type::IntegerType(4, false);
  auto i32 = Type::IntegerType(4, true);
  auto u64 = Type::IntegerType(8, false);
  auto i64 = Type::IntegerType(8, true);
  auto f32 = Type::FloatType(4);
  auto ch = Type::IntegerType(1, true);
  auto pvoid = Type::PointerType(4, Type::VoidType());

  std::unordered_map<std::string, Ref<Type>> types;
  auto reg_type = [&](const char* name, Ref<Type> t) {
    tl->AddNamedType(QualifiedName(name), t);
    types[name] = t;
  };

  // Core PSP scalar typedefs (SceResult & PspGeCmd match HLIL ConstantRenderers in Phase 6!)
  reg_type("SceUID", i32);
  reg_type("SceSize", u32);
  reg_type("SceSSize", i32);
  reg_type("SceOff", i64);
  reg_type("SceResult", i32);
  reg_type("SceMode", i32);
  reg_type("SceUChar", u8);
  reg_type("SceChar8", i8);
  reg_type("SceUChar8", u8);
  reg_type("SceShort16", i16);
  reg_type("SceUShort16", u16);
  reg_type("SceInt32", i32);
  reg_type("SceUInt32", u32);
  reg_type("SceInt64", i64);
  reg_type("SceUInt64", u64);
  reg_type("SceFloat", f32);
  reg_type("SceFloat32", f32);
  reg_type("PspGeCmd", u32);

  // ScePspFVector4 & ScePspFMatrix4
  reg_type("ScePspFVector4", Type::ArrayType(f32, 4));
  reg_type("ScePspFMatrix4", Type::ArrayType(Type::ArrayType(f32, 4), 4));

  // SceModuleInfo (52 bytes)
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(u16, "modAttribute", 0x00);
    sb.AddMemberAtOffset(Type::ArrayType(u8, 2), "modVersion", 0x02);
    sb.AddMemberAtOffset(Type::ArrayType(ch, 28), "modName", 0x04);
    sb.AddMemberAtOffset(u32, "gp_value", 0x20);
    sb.AddMemberAtOffset(u32, "ent_top", 0x24);
    sb.AddMemberAtOffset(u32, "ent_end", 0x28);
    sb.AddMemberAtOffset(u32, "stub_top", 0x2C);
    sb.AddMemberAtOffset(u32, "stub_end", 0x30);
    sb.SetWidth(0x34);
    reg_type("SceModuleInfo", Type::StructureType(sb.Finalize()));
  }

  // SceKernelThreadInfo
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(Type::NamedType(QualifiedName("SceSize"), types["SceSize"]), "size", 0x00);
    sb.AddMemberAtOffset(Type::ArrayType(ch, 32), "name", 0x04);
    sb.AddMemberAtOffset(u32, "attr", 0x24);
    sb.AddMemberAtOffset(i32, "status", 0x28);
    sb.AddMemberAtOffset(pvoid, "entry", 0x2C);
    sb.AddMemberAtOffset(pvoid, "stack", 0x30);
    sb.AddMemberAtOffset(i32, "stackSize", 0x34);
    sb.AddMemberAtOffset(pvoid, "gpReg", 0x38);
    sb.AddMemberAtOffset(i32, "initPriority", 0x3C);
    sb.AddMemberAtOffset(i32, "currentPriority", 0x40);
    sb.AddMemberAtOffset(i32, "waitType", 0x44);
    sb.AddMemberAtOffset(Type::NamedType(QualifiedName("SceUID"), types["SceUID"]), "waitId", 0x48);
    sb.AddMemberAtOffset(i32, "wakeupCount", 0x4C);
    sb.AddMemberAtOffset(i32, "exitStatus", 0x50);
    sb.AddMemberAtOffset(u64, "runClocks", 0x54);
    sb.AddMemberAtOffset(u32, "intrPreemptCount", 0x5C);
    sb.AddMemberAtOffset(u32, "threadPreemptCount", 0x60);
    sb.AddMemberAtOffset(u32, "releaseCount", 0x64);
    sb.SetWidth(0x68);
    reg_type("SceKernelThreadInfo", Type::StructureType(sb.Finalize()));
  }

  // SceKernelSemaInfo
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(Type::NamedType(QualifiedName("SceSize"), types["SceSize"]), "size", 0x00);
    sb.AddMemberAtOffset(Type::ArrayType(ch, 32), "name", 0x04);
    sb.AddMemberAtOffset(u32, "attr", 0x24);
    sb.AddMemberAtOffset(i32, "initCount", 0x28);
    sb.AddMemberAtOffset(i32, "currentCount", 0x2C);
    sb.AddMemberAtOffset(i32, "maxCount", 0x30);
    sb.AddMemberAtOffset(i32, "numWaitThreads", 0x34);
    sb.SetWidth(0x38);
    reg_type("SceKernelSemaInfo", Type::StructureType(sb.Finalize()));
  }

  // SceIoStat (0x58 bytes)
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(Type::NamedType(QualifiedName("SceMode"), types["SceMode"]), "st_mode", 0x00);
    sb.AddMemberAtOffset(u32, "st_attr", 0x04);
    sb.AddMemberAtOffset(Type::NamedType(QualifiedName("SceOff"), types["SceOff"]), "st_size", 0x08);
    sb.AddMemberAtOffset(Type::ArrayType(u16, 8), "st_ctime", 0x10);
    sb.AddMemberAtOffset(Type::ArrayType(u16, 8), "st_atime", 0x20);
    sb.AddMemberAtOffset(Type::ArrayType(u16, 8), "st_mtime", 0x30);
    sb.AddMemberAtOffset(Type::ArrayType(u32, 6), "st_private", 0x40);
    sb.SetWidth(0x58);
    reg_type("SceIoStat", Type::StructureType(sb.Finalize()));
  }

  // SceIoDirent
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(Type::NamedType(QualifiedName("SceIoStat"), types["SceIoStat"]), "d_stat", 0x00);
    sb.AddMemberAtOffset(Type::ArrayType(ch, 256), "d_name", 0x58);
    sb.AddMemberAtOffset(pvoid, "d_private", 0x158);
    sb.AddMemberAtOffset(i32, "dummy", 0x15C);
    sb.SetWidth(0x160);
    reg_type("SceIoDirent", Type::StructureType(sb.Finalize()));
  }

  // SceCtrlData
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(u32, "TimeStamp", 0x00);
    sb.AddMemberAtOffset(u32, "Buttons", 0x04);
    sb.AddMemberAtOffset(u8, "Lx", 0x08);
    sb.AddMemberAtOffset(u8, "Ly", 0x09);
    sb.AddMemberAtOffset(Type::ArrayType(u8, 6), "Rsrv", 0x0A);
    sb.SetWidth(0x10);
    reg_type("SceCtrlData", Type::StructureType(sb.Finalize()));
  }

  // SceGeContext (512 * 4 = 2048 bytes)
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(Type::ArrayType(u32, 512), "context", 0x00);
    sb.SetWidth(0x800);
    reg_type("SceGeContext", Type::StructureType(sb.Finalize()));
  }

  // Register all ~1,788 curated PSP SDK prototypes into psp-sdk TypeLibrary!
  for (const auto* e = data::psp_protos_begin(); e != data::psp_protos_end(); ++e) {
    Ref<Type> fty = parse_sdk_prototype(e->prototype, cc, types, e->noreturn, false, 0);
    if (fty) {
      tl->AddNamedObject(QualifiedName(e->name), fty);
    }
  }

  tl->Finalize();
  tl->Register();
}

}  // namespace

Ref<Platform> register_psp_platform(Architecture* allegrex_arch) {
  Ref<Platform> plat = new PspPlatform(allegrex_arch);
  auto eabi32 = allegrex_arch->GetCallingConventionByName("psp-eabi32");
  auto psp_sys = allegrex_arch->GetCallingConventionByName("psp-syscall");

  plat->RegisterDefaultCallingConvention(eabi32);
  plat->RegisterCdeclCallingConvention(eabi32);
  plat->RegisterCallingConvention(psp_sys);
  plat->SetSystemCallConvention(psp_sys);

  Platform::Register("psp-allegrex", plat);
  register_psp_typelib(allegrex_arch, plat, eabi32);
  return plat;
}

}  // namespace ps2psp::platform
