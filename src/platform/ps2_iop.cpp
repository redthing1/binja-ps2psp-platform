#include "platform/ps2_iop.hpp"

#include <string>
#include <unordered_map>

#include "data/ps2_iop_ordinals.hpp"
#include "platform/platform_common.hpp"

using namespace BinaryNinja;

namespace ps2psp::platform {

namespace {

void register_ps2_iop_typelib(Architecture* arch, Ref<Platform> plat, Ref<CallingConvention> cc) {
  Ref<TypeLibrary> tl = new TypeLibrary(arch, "ps2-iop-sdk");
  tl->AddPlatform(plat);

  auto u16 = Type::IntegerType(2, false);
  auto u32 = Type::IntegerType(4, false);
  auto i32 = Type::IntegerType(4, true);
  auto ch = Type::IntegerType(1, true);
  auto pvoid = Type::PointerType(4, Type::VoidType());

  std::unordered_map<std::string, Ref<Type>> types;
  auto reg_type = [&](const char* name, Ref<Type> t) {
    tl->AddNamedType(QualifiedName(name), t);
    types[name] = t;
  };

  // IopModHeader (.iopmod section / PT_SCE_IOPMOD)
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(u32, "mod_id", 0x00);
    sb.AddMemberAtOffset(u32, "entry", 0x04);
    sb.AddMemberAtOffset(u32, "gp", 0x08);
    sb.AddMemberAtOffset(u32, "text_size", 0x0C);
    sb.AddMemberAtOffset(u32, "data_size", 0x10);
    sb.AddMemberAtOffset(u32, "bss_size", 0x14);
    sb.AddMemberAtOffset(u16, "version", 0x18);
    sb.AddMemberAtOffset(Type::ArrayType(ch, 32), "modname", 0x1A);
    sb.SetWidth(0x3A);
    reg_type("IopModHeader", Type::StructureType(sb.Finalize()));
  }

  // iop_sys_clock_t
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(u32, "lo", 0x00);
    sb.AddMemberAtOffset(u32, "hi", 0x04);
    sb.SetWidth(0x08);
    reg_type("iop_sys_clock_t", Type::StructureType(sb.Finalize()));
  }

  // iop_thread_t
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(u32, "attr", 0x00);
    sb.AddMemberAtOffset(u32, "option", 0x04);
    sb.AddMemberAtOffset(pvoid, "thread", 0x08);
    sb.AddMemberAtOffset(u32, "stacksize", 0x0C);
    sb.AddMemberAtOffset(u32, "priority", 0x10);
    sb.SetWidth(0x14);
    reg_type("iop_thread_t", Type::StructureType(sb.Finalize()));
  }

  // iop_thread_info_t (0x44 bytes per ps2sdk thbase.h)
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(u32, "attr", 0x00);
    sb.AddMemberAtOffset(u32, "option", 0x04);
    sb.AddMemberAtOffset(i32, "status", 0x08);
    sb.AddMemberAtOffset(pvoid, "entry", 0x0C);
    sb.AddMemberAtOffset(pvoid, "stack", 0x10);
    sb.AddMemberAtOffset(i32, "stackSize", 0x14);
    sb.AddMemberAtOffset(pvoid, "gpReg", 0x18);
    sb.AddMemberAtOffset(i32, "initPriority", 0x1C);
    sb.AddMemberAtOffset(i32, "currentPriority", 0x20);
    sb.AddMemberAtOffset(i32, "waitType", 0x24);
    sb.AddMemberAtOffset(i32, "waitId", 0x28);
    sb.AddMemberAtOffset(i32, "wakeupCount", 0x2C);
    sb.AddMemberAtOffset(pvoid, "regContext", 0x30);
    sb.AddMemberAtOffset(Type::ArrayType(u32, 4), "reserved", 0x34);
    sb.SetWidth(0x44);
    reg_type("iop_thread_info_t", Type::StructureType(sb.Finalize()));
  }

  // iop_sema_t / iop_sema_info_t (0x20 bytes per ps2sdk thsemap.h)
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(u32, "attr", 0x00);
    sb.AddMemberAtOffset(u32, "option", 0x04);
    sb.AddMemberAtOffset(i32, "initial", 0x08);
    sb.AddMemberAtOffset(i32, "max", 0x0C);
    sb.SetWidth(0x10);
    reg_type("iop_sema_t", Type::StructureType(sb.Finalize()));
  }
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(u32, "attr", 0x00);
    sb.AddMemberAtOffset(u32, "option", 0x04);
    sb.AddMemberAtOffset(i32, "initial", 0x08);
    sb.AddMemberAtOffset(i32, "max", 0x0C);
    sb.AddMemberAtOffset(i32, "current", 0x10);
    sb.AddMemberAtOffset(i32, "numWaitThreads", 0x14);
    sb.AddMemberAtOffset(Type::ArrayType(i32, 2), "reserved", 0x18);
    sb.SetWidth(0x20);
    reg_type("iop_sema_info_t", Type::StructureType(sb.Finalize()));
  }

  // iop_event_t / iop_event_info_t (0x1C bytes per ps2sdk thevent.h)
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(u32, "attr", 0x00);
    sb.AddMemberAtOffset(u32, "option", 0x04);
    sb.AddMemberAtOffset(u32, "bits", 0x08);
    sb.SetWidth(0x0C);
    reg_type("iop_event_t", Type::StructureType(sb.Finalize()));
  }
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(u32, "attr", 0x00);
    sb.AddMemberAtOffset(u32, "option", 0x04);
    sb.AddMemberAtOffset(u32, "initBits", 0x08);
    sb.AddMemberAtOffset(u32, "currBits", 0x0C);
    sb.AddMemberAtOffset(i32, "numThreads", 0x10);
    sb.AddMemberAtOffset(i32, "reserved1", 0x14);
    sb.AddMemberAtOffset(i32, "reserved2", 0x18);
    sb.SetWidth(0x1C);
    reg_type("iop_event_info_t", Type::StructureType(sb.Finalize()));
  }

  // iop_mbx_t / iop_mbx_status_t (0x1C bytes per ps2sdk thmsgbx.h)
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(u32, "attr", 0x00);
    sb.AddMemberAtOffset(u32, "option", 0x04);
    sb.SetWidth(0x08);
    reg_type("iop_mbx_t", Type::StructureType(sb.Finalize()));
  }
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(u32, "attr", 0x00);
    sb.AddMemberAtOffset(u32, "option", 0x04);
    sb.AddMemberAtOffset(i32, "numWaitThreads", 0x08);
    sb.AddMemberAtOffset(i32, "numMessage", 0x0C);
    sb.AddMemberAtOffset(pvoid, "topPacket", 0x10);
    sb.AddMemberAtOffset(Type::ArrayType(i32, 2), "reserved", 0x14);
    sb.SetWidth(0x1C);
    reg_type("iop_mbx_status_t", Type::StructureType(sb.Finalize()));
  }

  // iop_library_t (IRX 0x41C00000 export / 0x41E00000 import table header)
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(u32, "magic", 0x00);
    sb.AddMemberAtOffset(pvoid, "prev", 0x04);
    sb.AddMemberAtOffset(u16, "version", 0x08);
    sb.AddMemberAtOffset(u16, "flags", 0x0A);
    sb.AddMemberAtOffset(Type::ArrayType(ch, 8), "name", 0x0C);
    sb.SetWidth(0x14);
    reg_type("iop_library_t", Type::StructureType(sb.Finalize()));
  }

  register_ps2_sif_types(tl, types);
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(i32, "thread_id", 0x00);
    sb.AddMemberAtOffset(i32, "active", 0x04);
    sb.AddMemberAtOffset(pvoid, "link", 0x08);
    sb.AddMemberAtOffset(pvoid, "start", 0x0C);
    sb.AddMemberAtOffset(pvoid, "end", 0x10);
    sb.AddMemberAtOffset(pvoid, "next", 0x14);
    sb.SetWidth(0x18);
    reg_type("SifRpcDataQueue_t", Type::StructureType(sb.Finalize()));
  }

  // Register typed IOP SDK functions in ps2-iop-sdk TypeLibrary.
  for (const auto* e = data::ps2_iop_ordinals_begin(); e != data::ps2_iop_ordinals_end(); ++e) {
    if (!e->prototype || !e->prototype[0]) continue;
    Ref<Type> fty = parse_sdk_prototype(e->prototype, cc, types, e->noreturn, false, 0);
    if (fty) {
      tl->AddNamedObject(QualifiedName(e->name), fty);
    }
  }

  tl->Finalize();
  tl->Register();
}

}  // namespace

Ref<Platform> register_ps2_iop_platform(Architecture* iop_arch) {
  Ref<Platform> plat = new MipsElPlatform(iop_arch, "ps2-iop");
  auto o32 = iop_arch->GetCallingConventionByName("ps2-iop-o32");
  plat->RegisterDefaultCallingConvention(o32);
  plat->RegisterCdeclCallingConvention(o32);

  Platform::Register("ps2-iop", plat);
  register_ps2_iop_typelib(iop_arch, plat, o32);
  return plat;
}

}  // namespace ps2psp::platform
