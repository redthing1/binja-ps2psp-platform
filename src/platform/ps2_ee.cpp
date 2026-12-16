#include "platform/ps2_ee.hpp"

#include <string>
#include <unordered_map>

#include "data/ps2_ee_syscalls.hpp"
#include "platform/clang_target.hpp"

using namespace BinaryNinja;

namespace ps2psp::platform {

namespace {

class Ps2EePlatform final : public Platform {
 public:
  explicit Ps2EePlatform(Architecture* arch) : Platform(arch, "ps2-ee") {}

  void AdjustTypeParserInput(Ref<TypeParser> parser, std::vector<std::string>& arguments,
                             std::vector<std::pair<std::string, std::string>>&) override {
    adjust_clang_target(std::move(parser), arguments, "mipsel-unknown-elf");
  }
};

void register_ps2_ee_typelib(Architecture* arch, Ref<Platform> plat, Ref<CallingConvention> sys_cc) {
  Ref<TypeLibrary> tl = new TypeLibrary(arch, "SYSCALLS");
  tl->AddPlatform(plat);

  auto u8 = Type::IntegerType(1, false);
  auto u16 = Type::IntegerType(2, false);
  auto u32 = Type::IntegerType(4, false);
  auto i32 = Type::IntegerType(4, true);
  auto u64 = Type::IntegerType(8, false);
  auto f32 = Type::FloatType(4);
  auto pvoid = Type::PointerType(4, Type::VoidType());

  std::unordered_map<std::string, Ref<Type>> types;
  auto reg_type = [&](const char* name, Ref<Type> t) {
    tl->AddNamedType(QualifiedName(name), t);
    types[name] = t;
  };

  // Core EE typedefs & vector/quadword types
  reg_type("u_long128", Type::IntegerType(16, false));
  reg_type("sceVu0FVECTOR", Type::ArrayType(f32, 4));
  reg_type("sceVu0FMATRIX", Type::ArrayType(Type::ArrayType(f32, 4), 4));
  reg_type("Ps2VifCode", Type::IntegerType(4, false));

  // Ps2DmaTag (16-byte DMA chain tag)
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(u16, "qwc", 0x00);
    sb.AddMemberAtOffset(u8, "pad", 0x02);
    sb.AddMemberAtOffset(u8, "id_flags", 0x03);
    sb.AddMemberAtOffset(u32, "addr", 0x04);
    sb.AddMemberAtOffset(u32, "vif0", 0x08);
    sb.AddMemberAtOffset(u32, "vif1", 0x0C);
    sb.SetWidth(0x10);
    reg_type("Ps2DmaTag", Type::StructureType(sb.Finalize()));
  }

  // Ps2GifTag (16-byte GS GIF packet tag)
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(u64, "tag_lo", 0x00);
    sb.AddMemberAtOffset(u64, "regs", 0x08);
    sb.SetWidth(0x10);
    reg_type("Ps2GifTag", Type::StructureType(sb.Finalize()));
  }

  // ee_thread_t (ps2sdk kernel.h)
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(i32, "status", 0x00);
    sb.AddMemberAtOffset(pvoid, "func", 0x04);
    sb.AddMemberAtOffset(pvoid, "stack", 0x08);
    sb.AddMemberAtOffset(i32, "stack_size", 0x0C);
    sb.AddMemberAtOffset(pvoid, "gp_reg", 0x10);
    sb.AddMemberAtOffset(i32, "initial_priority", 0x14);
    sb.AddMemberAtOffset(i32, "current_priority", 0x18);
    sb.AddMemberAtOffset(u32, "attr", 0x1C);
    sb.AddMemberAtOffset(u32, "option", 0x20);
    sb.SetWidth(0x24);
    reg_type("ee_thread_t", Type::StructureType(sb.Finalize()));
  }

  // ee_thread_status_t
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(i32, "status", 0x00);
    sb.AddMemberAtOffset(pvoid, "func", 0x04);
    sb.AddMemberAtOffset(pvoid, "stack", 0x08);
    sb.AddMemberAtOffset(i32, "stack_size", 0x0C);
    sb.AddMemberAtOffset(pvoid, "gp_reg", 0x10);
    sb.AddMemberAtOffset(i32, "initial_priority", 0x14);
    sb.AddMemberAtOffset(i32, "current_priority", 0x18);
    sb.AddMemberAtOffset(u32, "attr", 0x1C);
    sb.AddMemberAtOffset(u32, "option", 0x20);
    sb.AddMemberAtOffset(u32, "waitType", 0x24);
    sb.AddMemberAtOffset(u32, "waitId", 0x28);
    sb.AddMemberAtOffset(u32, "wakeupCount", 0x2C);
    sb.SetWidth(0x30);
    reg_type("ee_thread_status_t", Type::StructureType(sb.Finalize()));
  }

  // ee_sema_t
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(i32, "count", 0x00);
    sb.AddMemberAtOffset(i32, "max_count", 0x04);
    sb.AddMemberAtOffset(i32, "init_count", 0x08);
    sb.AddMemberAtOffset(i32, "wait_threads", 0x0C);
    sb.AddMemberAtOffset(u32, "attr", 0x10);
    sb.AddMemberAtOffset(u32, "option", 0x14);
    sb.SetWidth(0x18);
    reg_type("ee_sema_t", Type::StructureType(sb.Finalize()));
  }

  // SifDmaTransfer_t
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(pvoid, "src", 0x00);
    sb.AddMemberAtOffset(pvoid, "dest", 0x04);
    sb.AddMemberAtOffset(i32, "size", 0x08);
    sb.AddMemberAtOffset(i32, "attr", 0x0C);
    sb.SetWidth(0x10);
    reg_type("SifDmaTransfer_t", Type::StructureType(sb.Finalize()));
  }

  // SifCmdHeader_t
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(u32, "psize_dsize", 0x00);
    sb.AddMemberAtOffset(pvoid, "dest", 0x04);
    sb.AddMemberAtOffset(i32, "cid", 0x08);
    sb.AddMemberAtOffset(u32, "opt", 0x0C);
    sb.SetWidth(0x10);
    reg_type("SifCmdHeader_t", Type::StructureType(sb.Finalize()));
  }

  // SifRpcHeader_t / SifRpcClientData_t / SifRpcServerData_t
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(pvoid, "pkt_addr", 0x00);
    sb.AddMemberAtOffset(u32, "rpc_id", 0x04);
    sb.AddMemberAtOffset(i32, "sema_id", 0x08);
    sb.AddMemberAtOffset(u32, "mode", 0x0C);
    sb.SetWidth(0x10);
    reg_type("SifRpcHeader_t", Type::StructureType(sb.Finalize()));
  }
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(Type::NamedType(QualifiedName("SifRpcHeader_t"), types["SifRpcHeader_t"]), "hdr", 0x00);
    sb.AddMemberAtOffset(u32, "command", 0x10);
    sb.AddMemberAtOffset(pvoid, "buff", 0x14);
    sb.AddMemberAtOffset(pvoid, "cbuff", 0x18);
    sb.AddMemberAtOffset(pvoid, "end_function", 0x1C);
    sb.AddMemberAtOffset(pvoid, "end_param", 0x20);
    sb.AddMemberAtOffset(pvoid, "server", 0x24);
    sb.SetWidth(0x28);
    reg_type("SifRpcClientData_t", Type::StructureType(sb.Finalize()));
  }
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(i32, "sid", 0x00);
    sb.AddMemberAtOffset(pvoid, "func", 0x04);
    sb.AddMemberAtOffset(pvoid, "buff", 0x08);
    sb.AddMemberAtOffset(i32, "size", 0x0C);
    sb.AddMemberAtOffset(pvoid, "cfunc", 0x10);
    sb.AddMemberAtOffset(pvoid, "cbuff", 0x14);
    sb.AddMemberAtOffset(i32, "size2", 0x18);
    sb.AddMemberAtOffset(pvoid, "client", 0x1C);
    sb.AddMemberAtOffset(pvoid, "pkt_addr", 0x20);
    sb.AddMemberAtOffset(i32, "rpc_number", 0x24);
    sb.AddMemberAtOffset(pvoid, "receive", 0x28);
    sb.AddMemberAtOffset(i32, "rsize", 0x2C);
    sb.AddMemberAtOffset(i32, "rmode", 0x30);
    sb.AddMemberAtOffset(i32, "rid", 0x34);
    sb.AddMemberAtOffset(pvoid, "link", 0x38);
    sb.AddMemberAtOffset(pvoid, "next", 0x3C);
    sb.AddMemberAtOffset(pvoid, "base", 0x40);
    sb.SetWidth(0x44);
    reg_type("SifRpcServerData_t", Type::StructureType(sb.Finalize()));
  }

  // Register ALL 151 signed PS2 EE BIOS syscalls (positive + negative ISR stored as uint32_t(int32_t(-n)))!
  for (const auto* e = data::ps2_ee_syscalls_begin(); e != data::ps2_ee_syscalls_end(); ++e) {
    const uint32_t id = static_cast<uint32_t>(e->num);
    Ref<Type> fty = parse_sdk_prototype(e->prototype, sys_cc, types, e->noreturn, true, id);
    if (fty) {
      tl->AddNamedObject(QualifiedName(e->name), fty);
    }
  }

  tl->Finalize();
  tl->Register();
}

}  // namespace

Ref<Platform> register_ps2_ee_platform(Architecture* r5900_arch) {
  Ref<Platform> plat = new Ps2EePlatform(r5900_arch);
  auto eabi64 = r5900_arch->GetCallingConventionByName("ps2-eabi64");
  auto n32 = r5900_arch->GetCallingConventionByName("ps2-n32");
  auto ee_sys = r5900_arch->GetCallingConventionByName("ps2-ee-syscall");

  plat->RegisterDefaultCallingConvention(eabi64);
  plat->RegisterCdeclCallingConvention(eabi64);
  plat->RegisterCallingConvention(n32);
  plat->RegisterCallingConvention(ee_sys);
  plat->SetSystemCallConvention(ee_sys);

  Platform::Register("ps2-ee", plat);
  register_ps2_ee_typelib(r5900_arch, plat, ee_sys);
  return plat;
}

}  // namespace ps2psp::platform
