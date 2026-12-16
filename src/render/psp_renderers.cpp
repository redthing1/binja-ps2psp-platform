#include "render/psp_renderers.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "binaryninjaapi.h"
#include "highlevelilinstruction.h"
#include "loader/elf_common.hpp"

using namespace BinaryNinja;

namespace ps2psp::render {

namespace {

bool type_has_name(Type* type, const char* expected) {
  if (!type) return false;
  if (auto rn = type->GetRegisteredName()) {
    if (rn->GetName().GetString() == expected) return true;
  }
  if (type->GetClass() == NamedTypeReferenceClass) {
    if (auto ntr = type->GetNamedTypeReference()) {
      if (ntr->GetName().GetString() == expected) return true;
    }
  }
  return false;
}

Ref<Type> resolve_callee_func_type(const HighLevelILInstruction& call_expr) {
  if (!call_expr.function) return nullptr;
  HighLevelILInstruction dest;
  if (call_expr.operation == HLIL_CALL) {
    dest = call_expr.GetDestExpr<HLIL_CALL>();
  } else if (call_expr.operation == HLIL_CALL_SSA) {
    dest = call_expr.GetDestExpr<HLIL_CALL_SSA>();
  } else if (call_expr.operation == HLIL_TAILCALL) {
    dest = call_expr.GetDestExpr<HLIL_TAILCALL>();
  } else {
    return nullptr;
  }

  // First check direct constant call target -> Function::GetType() (preserves typedefs like SceResult!).
  if (dest.operation == HLIL_CONST_PTR || dest.operation == HLIL_IMPORT) {
    const uint64_t addr = dest.GetConstant();
    if (auto fn = call_expr.function->GetFunction()) {
      if (auto view = fn->GetView()) {
        if (auto plat = fn->GetPlatform()) {
          if (auto callee = view->GetAnalysisFunction(plat, addr)) {
            if (auto fty = callee->GetType()) return fty;
          }
        }
        auto funcs = view->GetAnalysisFunctionsForAddress(addr);
        if (!funcs.empty() && funcs[0]) {
          if (auto fty = funcs[0]->GetType()) return fty;
        }
      }
    }
  }

  // Fallback to expression type on dest (function or pointer-to-function).
  if (auto dt = dest.GetType().GetValue()) {
    if (dt->GetClass() == FunctionTypeClass) return dt;
    if (dt->GetClass() == PointerTypeClass) {
      if (auto ct = dt->GetChildType().GetValue(); ct && ct->GetClass() == FunctionTypeClass) return ct;
    }
  }
  return nullptr;
}

bool expr_has_type_name(const HighLevelILInstruction& expr, const char* expected, int depth = 0);

bool ssa_var_has_type_name(HighLevelILFunction* ssa, Function* fn, const SSAVariable& sv, const char* expected,
                           int depth) {
  if (!ssa || !fn || depth > 4) return false;
  if (auto vt = fn->GetVariableType(sv.var).GetValue(); vt && type_has_name(vt, expected)) return true;
  const size_t def_idx = ssa->GetSSAVarDefinition(sv);
  if (def_idx >= ssa->GetExprCount()) return false;
  const auto def = ssa->GetExpr(def_idx);
  switch (def.operation) {
    case HLIL_VAR_INIT_SSA:
      return expr_has_type_name(def.GetSourceExpr<HLIL_VAR_INIT_SSA>(), expected, depth + 1);
    case HLIL_ASSIGN:
      return expr_has_type_name(def.GetSourceExpr<HLIL_ASSIGN>(), expected, depth + 1);
    case HLIL_ASSIGN_MEM_SSA:
      return expr_has_type_name(def.GetSourceExpr<HLIL_ASSIGN_MEM_SSA>(), expected, depth + 1);
    case HLIL_ASSIGN_UNPACK:
      return expr_has_type_name(def.GetSourceExpr<HLIL_ASSIGN_UNPACK>(), expected, depth + 1);
    case HLIL_ASSIGN_UNPACK_MEM_SSA:
      return expr_has_type_name(def.GetSourceExpr<HLIL_ASSIGN_UNPACK_MEM_SSA>(), expected, depth + 1);
    case HLIL_VAR_PHI: {
      for (const auto& src_sv : def.GetSourceSSAVariables<HLIL_VAR_PHI>()) {
        if (src_sv == sv) continue;
        if (ssa_var_has_type_name(ssa, fn, src_sv, expected, depth + 1)) return true;
      }
      return false;
    }
    default:
      return false;
  }
}

bool expr_has_type_name(const HighLevelILInstruction& expr, const char* expected, int depth) {
  if (depth > 4 || !expr.function) return false;
  if (auto t = expr.GetType().GetValue(); t && type_has_name(t, expected)) return true;

  switch (expr.operation) {
    case HLIL_SX:
    case HLIL_ZX:
    case HLIL_LOW_PART:
      return expr_has_type_name(expr.GetSourceExpr(), expected, depth + 1);

    case HLIL_CALL:
    case HLIL_CALL_SSA:
    case HLIL_TAILCALL: {
      if (auto fty = resolve_callee_func_type(expr)) {
        if (auto rt = fty->GetChildType().GetValue(); rt && type_has_name(rt, expected)) return true;
      }
      return false;
    }

    case HLIL_VAR:
    case HLIL_VAR_SSA: {
      auto fn = expr.function->GetFunction();
      if (!fn) return false;
      const Variable var = (expr.operation == HLIL_VAR) ? expr.GetVariable<HLIL_VAR>()
                                                        : expr.GetSSAVariable<HLIL_VAR_SSA>().var;
      if (auto vt = fn->GetVariableType(var).GetValue(); vt && type_has_name(vt, expected)) return true;

      // BN's HLIL type propagator unwraps scalar typedefs (`typedef int32_t SceResult`) on local vars.
      // Follow SSA definitions (and PHIs) to recover the producer call/variable typedef!
      Ref<HighLevelILFunction> ssa = expr.function->GetSSAForm();
      if (!ssa) return false;
      SSAVariable sv;
      if (expr.operation == HLIL_VAR_SSA) {
        sv = expr.GetSSAVariable<HLIL_VAR_SSA>();
      } else {
        const size_t ssa_idx = expr.function->GetSSAExprIndex(expr.exprIndex);
        if (ssa_idx >= ssa->GetExprCount()) return false;
        const auto ssa_e = ssa->GetExpr(ssa_idx);
        if (ssa_e.operation != HLIL_VAR_SSA) return false;
        sv = ssa_e.GetSSAVariable<HLIL_VAR_SSA>();
      }
      return ssa_var_has_type_name(ssa, fn, sv, expected, depth + 1);
    }

    default:
      return false;
  }
}

bool unwrap_cast_parents(const HighLevelILInstruction& instr, HighLevelILInstruction& out_child,
                         HighLevelILInstruction& out_parent) {
  if (!instr.function || !instr.HasParent()) return false;
  HighLevelILInstruction cur = instr;
  HighLevelILInstruction parent = cur.GetParent();
  for (int hop = 0; hop < 3 && parent.exprIndex != cur.exprIndex &&
                    (parent.operation == HLIL_SX || parent.operation == HLIL_ZX || parent.operation == HLIL_LOW_PART);
       ++hop) {
    if (!parent.HasParent()) return false;
    cur = parent;
    parent = cur.GetParent();
  }
  if (parent.exprIndex == cur.exprIndex) return false;
  out_child = cur;
  out_parent = parent;
  return true;
}

bool is_ordered_comparison_parent(const HighLevelILInstruction& instr) {
  HighLevelILInstruction cur, parent;
  if (!unwrap_cast_parents(instr, cur, parent)) return false;
  switch (parent.operation) {
    case HLIL_CMP_SLT:
    case HLIL_CMP_SGE:
    case HLIL_CMP_SLE:
    case HLIL_CMP_SGT:
    case HLIL_CMP_ULT:
    case HLIL_CMP_UGE:
    case HLIL_CMP_ULE:
    case HLIL_CMP_UGT:
      return true;
    default:
      return false;
  }
}

bool is_unambiguous_error_parent(const HighLevelILInstruction& instr) {
  HighLevelILInstruction cur, parent;
  if (!unwrap_cast_parents(instr, cur, parent)) return false;
  switch (parent.operation) {
    case HLIL_RET:
    case HLIL_CMP_E:
    case HLIL_CMP_NE:
    case HLIL_CASE:
      return true;
    default:
      return false;
  }
}

bool parent_context_matches(const HighLevelILInstruction& instr, const char* expected) {
  HighLevelILInstruction cur, parent;
  if (!unwrap_cast_parents(instr, cur, parent)) return false;

  switch (parent.operation) {
    case HLIL_CMP_E:
    case HLIL_CMP_NE:
    case HLIL_CMP_SLT:
    case HLIL_CMP_SGE:
    case HLIL_CMP_SLE:
    case HLIL_CMP_SGT:
    case HLIL_CMP_ULT:
    case HLIL_CMP_UGE:
    case HLIL_CMP_ULE:
    case HLIL_CMP_UGT: {
      const auto left = parent.GetLeftExpr();
      const auto right = parent.GetRightExpr();
      if (left.exprIndex == cur.exprIndex) return expr_has_type_name(right, expected);
      if (right.exprIndex == cur.exprIndex) return expr_has_type_name(left, expected);
      return false;
    }
    case HLIL_ASSIGN: {
      const auto dest = parent.GetDestExpr<HLIL_ASSIGN>();
      return dest.exprIndex != cur.exprIndex && expr_has_type_name(dest, expected);
    }
    case HLIL_ASSIGN_MEM_SSA: {
      const auto dest = parent.GetDestExpr<HLIL_ASSIGN_MEM_SSA>();
      return dest.exprIndex != cur.exprIndex && expr_has_type_name(dest, expected);
    }
    case HLIL_VAR_INIT: {
      const auto var = parent.GetDestVariable<HLIL_VAR_INIT>();
      auto fn = instr.function->GetFunction();
      if (!fn) return false;
      auto vt = fn->GetVariableType(var).GetValue();
      return vt && type_has_name(vt, expected);
    }
    case HLIL_VAR_INIT_SSA: {
      const auto sv = parent.GetDestSSAVariable<HLIL_VAR_INIT_SSA>();
      auto fn = instr.function->GetFunction();
      if (!fn) return false;
      auto vt = fn->GetVariableType(sv.var).GetValue();
      return vt && type_has_name(vt, expected);
    }
    case HLIL_RET: {
      auto fn = instr.function->GetFunction();
      if (!fn) return false;
      auto rt = fn->GetReturnType().GetValue();
      return rt && type_has_name(rt, expected);
    }
    case HLIL_CASE: {
      if (!parent.HasParent()) return false;
      const auto sw = parent.GetParent();
      if (sw.operation != HLIL_SWITCH) return false;
      return expr_has_type_name(sw.GetConditionExpr<HLIL_SWITCH>(), expected);
    }
    case HLIL_CALL:
    case HLIL_CALL_SSA:
    case HLIL_TAILCALL: {
      auto fty = resolve_callee_func_type(parent);
      if (!fty) return false;
      const auto params = fty->GetParameters();
      const auto args = parent.GetParameterExprs();
      size_t idx = 0;
      for (const auto& arg : args) {
        if (arg.exprIndex == cur.exprIndex) {
          if (idx < params.size()) {
            auto pt = params[idx].type.GetValue();
            return pt && type_has_name(pt, expected);
          }
          return false;
        }
        ++idx;
      }
      return false;
    }
    default:
      return false;
  }
}

bool is_psp_hlil_func(HighLevelILFunction* func) {
  if (!func) return false;
  auto fn = func->GetFunction();
  if (!fn) return false;
  auto plat = fn->GetPlatform();
  return plat && plat->GetName() == "psp-allegrex";
}

struct SceErrorEntry {
  uint32_t code;
  const char* name;
};

// Sorted ascending by code for O(log N) binary search.
// Covers SCE_ERROR_*, SCE_ERROR_ERRNO_*, and SCE_KERNEL_ERROR_* from uOFW + PSPSDK.
static constexpr SceErrorEntry kSceErrors[] = {
    {0x00000000u, "SCE_ERROR_OK"},
    {0x80000001u, "SCE_ERROR_NOT_INITIALIZED"},
    {0x80000003u, "SCE_ERROR_NOT_IMPLEMENTED"},
    {0x80000004u, "SCE_ERROR_NOT_SUPPORTED"},
    {0x80000020u, "SCE_ERROR_ALREADY"},
    {0x80000021u, "SCE_ERROR_BUSY"},
    {0x80000022u, "SCE_ERROR_OUT_OF_MEMORY"},
    {0x80000023u, "SCE_ERROR_PRIV_REQUIRED"},
    {0x80000025u, "SCE_ERROR_NOT_FOUND"},
    {0x80000030u, "SCE_ERROR_ILLEGAL_CONTEXT"},
    {0x80000031u, "SCE_ERROR_CPUDI"},
    {0x80000041u, "SCE_ERROR_SEMAPHORE"},
    {0x80000100u, "SCE_ERROR_INVALID_ID"},
    {0x80000101u, "SCE_ERROR_INVALID_NAME"},
    {0x80000102u, "SCE_ERROR_INVALID_INDEX"},
    {0x80000103u, "SCE_ERROR_INVALID_POINTER"},
    {0x80000104u, "SCE_ERROR_INVALID_SIZE"},
    {0x80000105u, "SCE_ERROR_INVALID_FLAG"},
    {0x80000106u, "SCE_ERROR_INVALID_COMMAND"},
    {0x80000107u, "SCE_ERROR_INVALID_MODE"},
    {0x80000108u, "SCE_ERROR_INVALID_FORMAT"},
    {0x800001FEu, "SCE_ERROR_INVALID_VALUE"},
    {0x800001FFu, "SCE_ERROR_INVALID_ARGUMENT"},
    {0x80000202u, "SCE_ERROR_NOENT"},
    {0x80000209u, "SCE_ERROR_BAD_FILE"},
    {0x8000020Du, "SCE_ERROR_ACCESS_ERROR"},
    {0x80000211u, "SCE_ERROR_EXIST"},
    {0x80000216u, "SCE_ERROR_INVAL"},
    {0x80000218u, "SCE_ERROR_MFILE"},
    {0x8000021Cu, "SCE_ERROR_NOSPC"},
    {0x800002FFu, "SCE_ERROR_DFUNC"},
    // ERRNO facility (0x001)
    {0x80010001u, "SCE_ERROR_ERRNO_EPERM"},
    {0x80010002u, "SCE_ERROR_ERRNO_ENOENT"},
    {0x80010003u, "SCE_ERROR_ERRNO_ESRCH"},
    {0x80010005u, "SCE_ERROR_ERRNO_EIO"},
    {0x80010007u, "SCE_ERROR_ERRNO_E2BIG"},
    {0x80010009u, "SCE_ERROR_ERRNO_EBADF"},
    {0x8001000Bu, "SCE_ERROR_ERRNO_EAGAIN"},
    {0x8001000Cu, "SCE_ERROR_ERRNO_ENOMEM"},
    {0x8001000Du, "SCE_ERROR_ERRNO_EACCES"},
    {0x8001000Eu, "SCE_ERROR_ERRNO_EFAULT"},
    {0x80010010u, "SCE_ERROR_ERRNO_EBUSY"},
    {0x80010011u, "SCE_ERROR_ERRNO_EEXIST"},
    {0x80010012u, "SCE_ERROR_ERRNO_EXDEV"},
    {0x80010013u, "SCE_ERROR_ERRNO_ENODEV"},
    {0x80010014u, "SCE_ERROR_ERRNO_ENOTDIR"},
    {0x80010015u, "SCE_ERROR_ERRNO_EISDIR"},
    {0x80010016u, "SCE_ERROR_ERRNO_EINVAL"},
    {0x80010018u, "SCE_ERROR_ERRNO_EMFILE"},
    {0x8001001Bu, "SCE_ERROR_ERRNO_EFBIG"},
    {0x8001001Cu, "SCE_ERROR_ERRNO_ENOSPC"},
    {0x8001001Eu, "SCE_ERROR_ERRNO_EROFS"},
    {0x80010020u, "SCE_ERROR_ERRNO_EPIPE"},
    {0x80010047u, "SCE_ERROR_ERRNO_EPROTO"},
    {0x8001005Au, "SCE_ERROR_ERRNO_ENOTEMPTY"},
    {0x8001005Bu, "SCE_ERROR_ERRNO_ENAMETOOLONG"},
    {0x8001005Cu, "SCE_ERROR_ERRNO_ELOOP"},
    {0x80010068u, "SCE_ERROR_ERRNO_ECONNRESET"},
    {0x80010069u, "SCE_ERROR_ERRNO_ENOBUFS"},
    {0x8001006Eu, "SCE_ERROR_ERRNO_ESHUTDOWN"},
    {0x80010070u, "SCE_ERROR_ERRNO_EADDRINUSE"},
    {0x80010071u, "SCE_ERROR_ERRNO_ECONNABORTED"},
    {0x80010074u, "SCE_ERROR_ERRNO_ETIMEDOUT"},
    {0x80010077u, "SCE_ERROR_ERRNO_EINPROGRESS"},
    {0x80010078u, "SCE_ERROR_ERRNO_EALREADY"},
    {0x8001007Bu, "SCE_ERROR_ERRNO_EPROTONOSUPPORT"},
    {0x8001007Cu, "SCE_ERROR_ERRNO_ESOCKTNOSUPPORT"},
    {0x8001007Du, "SCE_ERROR_ERRNO_EADDRNOTAVAIL"},
    {0x8001007Fu, "SCE_ERROR_ERRNO_EISCONN"},
    {0x80010080u, "SCE_ERROR_ERRNO_ENOTCONN"},
    {0x80010084u, "SCE_ERROR_ERRNO_EDQUOT"},
    {0x80010086u, "SCE_ERROR_ERRNO_ENOTSUP"},
    {0x80010087u, "SCE_ERROR_ERRNO_ENOMEDIUM"},
    {0x8001B001u, "SCE_ERROR_ERRNO_ADDR_OUT_OF_MAIN_MEM"},
    {0x8001B002u, "SCE_ERROR_ERRNO_INVALID_UNIT_NUM"},
    {0x8001B003u, "SCE_ERROR_ERRNO_INVALID_FILE_SIZE"},
    {0x8001B004u, "SCE_ERROR_ERRNO_INVALID_FLAG"},
    {0x8001B005u, "SCE_ERROR_ERRNO_NO_CACHE"},
    {0x8001B006u, "SCE_ERROR_ERRNO_WRONG_MEDIUM_TYPE"},
    // KERNEL facility (0x002)
    {0x80020001u, "SCE_KERNEL_ERROR_ERROR"},
    {0x80020002u, "SCE_KERNEL_ERROR_NOTIMP"},
    {0x80020032u, "SCE_KERNEL_ERROR_ILLEGAL_EXPCODE"},
    {0x80020033u, "SCE_KERNEL_ERROR_EXPHANDLER_NOUSE"},
    {0x80020034u, "SCE_KERNEL_ERROR_EXPHANDLER_USED"},
    {0x80020035u, "SCE_KERNEL_ERROR_SYSCALLTABLE_NOUSED"},
    {0x80020036u, "SCE_KERNEL_ERROR_SYSCALLTABLE_USED"},
    {0x80020037u, "SCE_KERNEL_ERROR_ILLEGAL_SYSCALLTABLE"},
    {0x80020038u, "SCE_KERNEL_ERROR_ILLEGAL_PRIMARY_SYSCALL_NUMBER"},
    {0x80020039u, "SCE_KERNEL_ERROR_PRIMARY_SYSCALL_NUMBER_INUSE"},
    {0x8002003Au, "SCE_KERNEL_ERROR_INVALID_NMI"},
    {0x80020064u, "SCE_KERNEL_ERROR_ILLEGAL_CONTEXT"},
    {0x80020065u, "SCE_KERNEL_ERROR_ILLEGAL_INTRCODE"},
    {0x80020066u, "SCE_KERNEL_ERROR_CPUDI"},
    {0x80020067u, "SCE_KERNEL_ERROR_FOUND_HANDLER"},
    {0x80020068u, "SCE_KERNEL_ERROR_NOTFOUND_HANDLER"},
    {0x80020069u, "SCE_KERNEL_ERROR_ILLEGAL_INTRLEVEL"},
    {0x8002006Au, "SCE_KERNEL_ERROR_ILLEGAL_ADDRESS"},
    {0x8002006Bu, "SCE_KERNEL_ERROR_ILLEGAL_INTRPARAM"},
    {0x8002006Cu, "SCE_KERNEL_ERROR_ILLEGAL_STACK_ADDRESS"},
    {0x8002006Du, "SCE_KERNEL_ERROR_ALREADY_STACK_SET"},
    {0x80020096u, "SCE_KERNEL_ERROR_NO_TIMER"},
    {0x80020097u, "SCE_KERNEL_ERROR_ILLEGAL_TIMERID"},
    {0x80020098u, "SCE_KERNEL_ERROR_ILLEGAL_SOURCE"},
    {0x80020099u, "SCE_KERNEL_ERROR_ILLEGAL_PRESCALE"},
    {0x8002009Au, "SCE_KERNEL_ERROR_TIMER_BUSY"},
    {0x8002009Bu, "SCE_KERNEL_ERROR_TIMER_NOT_SETUP"},
    {0x8002009Cu, "SCE_KERNEL_ERROR_TIMER_NOT_INUSE"},
    {0x800200A0u, "SCE_KERNEL_ERROR_UNIT_USED"},
    {0x800200A1u, "SCE_KERNEL_ERROR_UNIT_NOUSE"},
    {0x800200A2u, "SCE_KERNEL_ERROR_NO_ROMDIR"},
    {0x800200C8u, "SCE_KERNEL_ERROR_IDTYPE_EXIST"},
    {0x800200C9u, "SCE_KERNEL_ERROR_IDTYPE_NOT_EXIST"},
    {0x800200CAu, "SCE_KERNEL_ERROR_IDTYPE_NOT_EMPTY"},
    {0x800200CBu, "SCE_KERNEL_ERROR_UNKNOWN_UID"},
    {0x800200CCu, "SCE_KERNEL_ERROR_UNMATCH_UID_TYPE"},
    {0x800200CDu, "SCE_KERNEL_ERROR_ID_NOT_EXIST"},
    {0x800200CEu, "SCE_KERNEL_ERROR_NOT_FOUND_UIDFUNC"},
    {0x800200CFu, "SCE_KERNEL_ERROR_UID_ALREADY_HOLDER"},
    {0x800200D0u, "SCE_KERNEL_ERROR_UID_NOT_HOLDER"},
    {0x800200D1u, "SCE_KERNEL_ERROR_ILLEGAL_PERM"},
    {0x800200D2u, "SCE_KERNEL_ERROR_ILLEGAL_ARGUMENT"},
    {0x800200D3u, "SCE_KERNEL_ERROR_ILLEGAL_ADDR"},
    {0x800200D4u, "SCE_KERNEL_ERROR_OUT_OF_RANGE"},
    {0x800200D5u, "SCE_KERNEL_ERROR_MEM_RANGE_OVERLAP"},
    {0x800200D6u, "SCE_KERNEL_ERROR_ILLEGAL_PARTITION"},
    {0x800200D7u, "SCE_KERNEL_ERROR_PARTITION_INUSE"},
    {0x800200D8u, "SCE_KERNEL_ERROR_ILLEGAL_MEMBLOCKTYPE"},
    {0x800200D9u, "SCE_KERNEL_ERROR_MEMBLOCK_ALLOC_FAILED"},
    {0x800200DAu, "SCE_KERNEL_ERROR_MEMBLOCK_RESIZE_LOCKED"},
    {0x800200DBu, "SCE_KERNEL_ERROR_MEMBLOCK_RESIZE_FAILED"},
    {0x800200DCu, "SCE_KERNEL_ERROR_HEAPBLOCK_ALLOC_FAILED"},
    {0x800200DDu, "SCE_KERNEL_ERROR_HEAP_ALLOC_FAILED"},
    {0x800200DEu, "SCE_KERNEL_ERROR_ILLEGAL_CHUNK_ID"},
    {0x800200DFu, "SCE_KERNEL_ERROR_NOCHUNK"},
    {0x800200E0u, "SCE_KERNEL_ERROR_NO_FREECHUNK"},
    {0x800200E1u, "SCE_KERNEL_ERROR_MEMBLOCK_FRAGMENTED"},
    {0x800200E2u, "SCE_KERNEL_ERROR_MEMBLOCK_CANNOT_JOINT"},
    {0x800200E3u, "SCE_KERNEL_ERROR_MEMBLOCK_CANNOT_SEPARATE"},
    {0x800200E4u, "SCE_KERNEL_ERROR_ILLEGAL_ALIGNMENT_SIZE"},
    {0x800200E5u, "SCE_KERNEL_ERROR_ILLEGAL_DEVKIT_VER"},
    {0x8002012Cu, "SCE_KERNEL_ERROR_LINKERR"},
    {0x8002012Du, "SCE_KERNEL_ERROR_ILLEGAL_OBJECT"},
    {0x8002012Eu, "SCE_KERNEL_ERROR_UNKNOWN_MODULE"},
    {0x8002012Fu, "SCE_KERNEL_ERROR_NOFILE"},
    {0x80020130u, "SCE_KERNEL_ERROR_FILEERR"},
    {0x80020131u, "SCE_KERNEL_ERROR_MEMINUSE"},
    {0x80020132u, "SCE_KERNEL_ERROR_PARTITION_MISMATCH"},
    {0x80020133u, "SCE_KERNEL_ERROR_ALREADY_STARTED"},
    {0x80020134u, "SCE_KERNEL_ERROR_NOT_STARTED"},
    {0x80020135u, "SCE_KERNEL_ERROR_ALREADY_STOPPED"},
    {0x80020136u, "SCE_KERNEL_ERROR_CAN_NOT_STOP"},
    {0x80020137u, "SCE_KERNEL_ERROR_NOT_STOPPED"},
    {0x80020138u, "SCE_KERNEL_ERROR_NOT_REMOVABLE"},
    {0x80020139u, "SCE_KERNEL_ERROR_EXCLUSIVE_LOAD"},
    {0x8002013Au, "SCE_KERNEL_ERROR_LIBRARY_NOT_YET_LINKED"},
    {0x8002013Bu, "SCE_KERNEL_ERROR_LIBRARY_FOUND"},
    {0x8002013Cu, "SCE_KERNEL_ERROR_LIBRARY_NOTFOUND"},
    {0x8002013Du, "SCE_KERNEL_ERROR_ILLEGAL_LIBRARY"},
    {0x8002013Eu, "SCE_KERNEL_ERROR_LIBRARY_INUSE"},
    {0x8002013Fu, "SCE_KERNEL_ERROR_ALREADY_STOPPING"},
    {0x80020140u, "SCE_KERNEL_ERROR_ILLEGAL_OFFSET"},
    {0x80020141u, "SCE_KERNEL_ERROR_ILLEGAL_POSITION"},
    {0x80020142u, "SCE_KERNEL_ERROR_ILLEGAL_ACCESS"},
    {0x80020143u, "SCE_KERNEL_ERROR_MODULE_MGR_BUSY"},
    {0x80020144u, "SCE_KERNEL_ERROR_ILLEGAL_FLAG"},
    {0x80020145u, "SCE_KERNEL_ERROR_CANNOT_GET_MODULELIST"},
    {0x80020146u, "SCE_KERNEL_ERROR_PROHIBIT_LOADMODULE_DEVICE"},
    {0x80020147u, "SCE_KERNEL_ERROR_PROHIBIT_LOADEXEC_DEVICE"},
    {0x80020148u, "SCE_KERNEL_ERROR_UNSUPPORTED_PRX_TYPE"},
    {0x80020149u, "SCE_KERNEL_ERROR_ILLEGAL_PERM_CALL"},
    {0x8002014Au, "SCE_KERNEL_ERROR_CANNOT_GET_MODULE_INFORMATION"},
    {0x8002014Bu, "SCE_KERNEL_ERROR_ILLEGAL_LOADEXEC_BUFFER"},
    {0x8002014Cu, "SCE_KERNEL_ERROR_ILLEGAL_LOADEXEC_FILENAME"},
    {0x8002014Du, "SCE_KERNEL_ERROR_NO_EXIT_CALLBACK"},
    {0x8002014Eu, "SCE_KERNEL_ERROR_MEDIA_CHANGED"},
    {0x8002014Fu, "SCE_KERNEL_ERROR_CANNOT_USE_BETA_VER_MODULE"},
    {0x80020190u, "SCE_KERNEL_ERROR_NO_MEMORY"},
    {0x80020191u, "SCE_KERNEL_ERROR_ILLEGAL_ATTR"},
    {0x80020192u, "SCE_KERNEL_ERROR_ILLEGAL_ENTRY"},
    {0x80020193u, "SCE_KERNEL_ERROR_ILLEGAL_PRIORITY"},
    {0x80020194u, "SCE_KERNEL_ERROR_ILLEGAL_STACK_SIZE"},
    {0x80020195u, "SCE_KERNEL_ERROR_ILLEGAL_MODE"},
    {0x80020196u, "SCE_KERNEL_ERROR_ILLEGAL_MASK"},
    {0x80020197u, "SCE_KERNEL_ERROR_ILLEGAL_THID"},
    {0x80020198u, "SCE_KERNEL_ERROR_UNKNOWN_THID"},
    {0x80020199u, "SCE_KERNEL_ERROR_UNKNOWN_SEMID"},
    {0x8002019Au, "SCE_KERNEL_ERROR_UNKNOWN_EVFID"},
    {0x8002019Bu, "SCE_KERNEL_ERROR_UNKNOWN_MBXID"},
    {0x8002019Cu, "SCE_KERNEL_ERROR_UNKNOWN_VPLID"},
    {0x8002019Du, "SCE_KERNEL_ERROR_UNKNOWN_FPLID"},
    {0x8002019Eu, "SCE_KERNEL_ERROR_UNKNOWN_MPPID"},
    {0x8002019Fu, "SCE_KERNEL_ERROR_UNKNOWN_ALMID"},
    {0x800201A0u, "SCE_KERNEL_ERROR_UNKNOWN_TEID"},
    {0x800201A1u, "SCE_KERNEL_ERROR_UNKNOWN_CBID"},
    {0x800201A2u, "SCE_KERNEL_ERROR_DORMANT"},
    {0x800201A3u, "SCE_KERNEL_ERROR_SUSPEND"},
    {0x800201A4u, "SCE_KERNEL_ERROR_NOT_DORMANT"},
    {0x800201A5u, "SCE_KERNEL_ERROR_NOT_SUSPEND"},
    {0x800201A6u, "SCE_KERNEL_ERROR_NOT_WAIT"},
    {0x800201A7u, "SCE_KERNEL_ERROR_CAN_NOT_WAIT"},
    {0x800201A8u, "SCE_KERNEL_ERROR_WAIT_TIMEOUT"},
    {0x800201A9u, "SCE_KERNEL_ERROR_WAIT_CANCEL"},
    {0x800201AAu, "SCE_KERNEL_ERROR_RELEASE_WAIT"},
    {0x800201ABu, "SCE_KERNEL_ERROR_NOTIFY_CALLBACK"},
    {0x800201ACu, "SCE_KERNEL_ERROR_THREAD_TERMINATED"},
    {0x800201ADu, "SCE_KERNEL_ERROR_SEMA_ZERO"},
    {0x800201AEu, "SCE_KERNEL_ERROR_SEMA_OVF"},
    {0x800201AFu, "SCE_KERNEL_ERROR_EVF_COND"},
    {0x800201B0u, "SCE_KERNEL_ERROR_EVF_MULTI"},
    {0x800201B1u, "SCE_KERNEL_ERROR_EVF_ILPAT"},
    {0x800201B2u, "SCE_KERNEL_ERROR_MBOX_NOMSG"},
    {0x800201B3u, "SCE_KERNEL_ERROR_MPP_FULL"},
    {0x800201B4u, "SCE_KERNEL_ERROR_MPP_EMPTY"},
    {0x800201B5u, "SCE_KERNEL_ERROR_WAIT_DELETE"},
    {0x800201B6u, "SCE_KERNEL_ERROR_ILLEGAL_MEMBLOCK"},
    {0x800201B7u, "SCE_KERNEL_ERROR_ILLEGAL_MEMSIZE"},
    {0x800201B8u, "SCE_KERNEL_ERROR_ILLEGAL_SPADADDR"},
    {0x800201B9u, "SCE_KERNEL_ERROR_SPAD_INUSE"},
    {0x800201BAu, "SCE_KERNEL_ERROR_SPAD_NOT_INUSE"},
    {0x800201BBu, "SCE_KERNEL_ERROR_ILLEGAL_TYPE"},
    {0x800201BCu, "SCE_KERNEL_ERROR_ILLEGAL_SIZE"},
    {0x800201BDu, "SCE_KERNEL_ERROR_ILLEGAL_COUNT"},
    {0x800201BEu, "SCE_KERNEL_ERROR_UNKNOWN_VTID"},
    {0x800201BFu, "SCE_KERNEL_ERROR_ILLEGAL_VTID"},
    {0x800201C0u, "SCE_KERNEL_ERROR_ILLEGAL_KTLSID"},
    {0x800201C1u, "SCE_KERNEL_ERROR_KTLS_FULL"},
    {0x800201C2u, "SCE_KERNEL_ERROR_KTLS_BUSY"},
    {0x800201C3u, "SCE_KERNEL_ERROR_MUTEX_NOT_FOUND"},
    {0x800201C4u, "SCE_KERNEL_ERROR_MUTEX_LOCKED"},
    {0x800201C5u, "SCE_KERNEL_ERROR_MUTEX_UNLOCKED"},
    {0x800201C6u, "SCE_KERNEL_ERROR_MUTEX_LOCK_OVERFLOW"},
    {0x800201C7u, "SCE_KERNEL_ERROR_MUTEX_UNLOCK_UNDERFLOW"},
    {0x800201C8u, "SCE_KERNEL_ERROR_MUTEX_RECURSIVE_NOT_ALLOWED"},
    {0x800201C9u, "SCE_KERNEL_ERROR_MBOX_DUPLICATE_MSG"},
    {0x800201CAu, "SCE_KERNEL_ERROR_LWMUTEX_NOT_FOUND"},
    {0x800201CBu, "SCE_KERNEL_ERROR_LWMUTEX_LOCKED"},
    {0x800201CCu, "SCE_KERNEL_ERROR_LWMUTEX_UNLOCKED"},
    {0x800201CDu, "SCE_KERNEL_ERROR_LWMUTEX_LOCK_OVERFLOW"},
    {0x800201CEu, "SCE_KERNEL_ERROR_LWMUTEX_UNLOCK_UNDERFLOW"},
    {0x800201CFu, "SCE_KERNEL_ERROR_LWMUTEX_RECURSIVE_NOT_ALLOWED"},
    {0x800201D0u, "SCE_KERNEL_ERROR_UNKNOWN_TLSPLID"},
    {0x800201D1u, "SCE_KERNEL_ERROR_UTLS_FULL"},
    {0x800201D2u, "SCE_KERNEL_ERROR_UTLS_BUSY"},
    {0x80020258u, "SCE_KERNEL_ERROR_PM_INVALID_PRIORITY"},
    {0x80020259u, "SCE_KERNEL_ERROR_PM_INVALID_DEVNAME"},
    {0x8002025Au, "SCE_KERNEL_ERROR_PM_UNKNOWN_DEVNAME"},
    {0x8002025Bu, "SCE_KERNEL_ERROR_PM_PMINFO_REGISTERED"},
    {0x8002025Cu, "SCE_KERNEL_ERROR_PM_PMINFO_UNREGISTERED"},
    {0x8002025Du, "SCE_KERNEL_ERROR_PM_INVALID_MAJOR_STATE"},
    {0x8002025Eu, "SCE_KERNEL_ERROR_PM_INVALID_REQUEST"},
    {0x8002025Fu, "SCE_KERNEL_ERROR_PM_UNKNOWN_REQUEST"},
    {0x80020260u, "SCE_KERNEL_ERROR_PM_INVALID_UNIT"},
    {0x80020261u, "SCE_KERNEL_ERROR_PM_CANNOT_CANCEL"},
    {0x80020262u, "SCE_KERNEL_ERROR_PM_INVALID_PMINFO"},
    {0x80020263u, "SCE_KERNEL_ERROR_PM_INVALID_ARGUMENT"},
    {0x80020264u, "SCE_KERNEL_ERROR_PM_ALREADY_TARGET_PWRSTATE"},
    {0x80020265u, "SCE_KERNEL_ERROR_PM_CHANGE_PWRSTATE_FAILED"},
    {0x80020266u, "SCE_KERNEL_ERROR_PM_CANNOT_CHANGE_DEVPWR_STATE"},
    {0x80020267u, "SCE_KERNEL_ERROR_PM_NO_SUPPORT_DEVPWR_STATE"},
    {0x800202BCu, "SCE_KERNEL_ERROR_DMAC_REQUEST_FAILED"},
    {0x800202BDu, "SCE_KERNEL_ERROR_DMAC_REQUEST_DENIED"},
    {0x800202BEu, "SCE_KERNEL_ERROR_DMAC_OP_QUEUED"},
    {0x800202BFu, "SCE_KERNEL_ERROR_DMAC_OP_NOT_QUEUED"},
    {0x800202C0u, "SCE_KERNEL_ERROR_DMAC_OP_RUNNING"},
    {0x800202C1u, "SCE_KERNEL_ERROR_DMAC_OP_NOT_ASSIGNED"},
    {0x800202C2u, "SCE_KERNEL_ERROR_DMAC_OP_TIMEOUT"},
    {0x800202C3u, "SCE_KERNEL_ERROR_DMAC_OP_FREED"},
    {0x800202C4u, "SCE_KERNEL_ERROR_DMAC_OP_USED"},
    {0x800202C5u, "SCE_KERNEL_ERROR_DMAC_OP_EMPTY"},
    {0x800202C6u, "SCE_KERNEL_ERROR_DMAC_OP_ABORTED"},
    {0x800202C7u, "SCE_KERNEL_ERROR_DMAC_OP_ERROR"},
    {0x800202C8u, "SCE_KERNEL_ERROR_DMAC_CHANNEL_RESERVED"},
    {0x800202C9u, "SCE_KERNEL_ERROR_DMAC_CHANNEL_EXCLUDED"},
    {0x800202CAu, "SCE_KERNEL_ERROR_DMAC_PRIVILEGE_ADDRESS"},
    {0x800202CBu, "SCE_KERNEL_ERROR_DMAC_NO_ENOUGHSPACE"},
    {0x800202CCu, "SCE_KERNEL_ERROR_DMAC_CHANNEL_NOT_ASSIGNED"},
    {0x800202CDu, "SCE_KERNEL_ERROR_DMAC_CHILD_OPERATION"},
    {0x800202CEu, "SCE_KERNEL_ERROR_DMAC_TOO_MUCH_SIZE"},
    {0x800202CFu, "SCE_KERNEL_ERROR_DMAC_INVALID_ARGUMENT"},
    {0x80020320u, "SCE_KERNEL_ERROR_MFILE"},
    {0x80020321u, "SCE_KERNEL_ERROR_NODEV"},
    {0x80020322u, "SCE_KERNEL_ERROR_XDEV"},
    {0x80020323u, "SCE_KERNEL_ERROR_BADF"},
    {0x80020324u, "SCE_KERNEL_ERROR_INVAL"},
    {0x80020325u, "SCE_KERNEL_ERROR_UNSUP"},
    {0x80020326u, "SCE_KERNEL_ERROR_ALIAS_USED"},
    {0x80020327u, "SCE_KERNEL_ERROR_CANNOT_MOUNT"},
    {0x80020328u, "SCE_KERNEL_ERROR_DRIVER_DELETED"},
    {0x80020329u, "SCE_KERNEL_ERROR_ASYNC_BUSY"},
    {0x8002032Au, "SCE_KERNEL_ERROR_NOASYNC"},
    {0x8002032Bu, "SCE_KERNEL_ERROR_REGDEV"},
    {0x8002032Cu, "SCE_KERNEL_ERROR_NOCWD"},
    {0x8002032Du, "SCE_KERNEL_ERROR_NAMETOOLONG"},
    {0x80020384u, "SCE_KERNEL_ERROR_STDIO_NOT_OPENED"},
    {0x800203E8u, "SCE_KERNEL_ERROR_NXIO"},
    {0x800203E9u, "SCE_KERNEL_ERROR_IO"},
    {0x800203EAu, "SCE_KERNEL_ERROR_NOMEM"},
    {0x800203EBu, "SCE_KERNEL_ERROR_DECI2P_TOOSMALL_BUFFER"},
    {0x8002044Cu, "SCE_KERNEL_ERROR_CACHE_ALIGNMENT"},
};

const char* lookup_sce_error_name(uint32_t code) {
  auto it = std::lower_bound(std::begin(kSceErrors), std::end(kSceErrors), code,
                             [](const SceErrorEntry& e, uint32_t v) { return e.code < v; });
  if (it != std::end(kSceErrors) && it->code == code) return it->name;
  return nullptr;
}

const char* sce_facility_name(uint32_t fac) {
  switch (fac) {
    case 0x000: return "NULL";
    case 0x001: return "ERRNO";
    case 0x002: return "KERNEL";
    case 0x008: return "REGISTRY";
    case 0x010: return "VSH";
    case 0x011: return "UTILITY";
    case 0x012: return "SYSFILE";
    case 0x013: return "MSAPP";
    case 0x021: return "UMD";
    case 0x022: return "MEMSTICK";
    case 0x023: return "FLASH";
    case 0x024: return "USB";
    case 0x025: return "SYSCON";
    case 0x026: return "AUDIO";
    case 0x027: return "LFLASH";
    case 0x028: return "LFATFS";
    case 0x029: return "SIRCS";
    case 0x02A: return "IRDA";
    case 0x02B: return "POWER";
    case 0x02C: return "AUDIOROUTING";
    case 0x02D: return "MEDIASYNC";
    case 0x03F: return "PERIPH";
    case 0x041: return "NETWORK";
    case 0x042: return "SAS";
    case 0x043: return "HTTP";
    case 0x044: return "WAVE";
    case 0x045: return "SND";
    case 0x046: return "FONT";
    case 0x047: return "P3DA";
    case 0x050: return "MAGICGATE";
    case 0x051: return "CPHIO";
    case 0x052: return "OPENPSID";
    case 0x053: return "DNAS";
    case 0x054: return "MTP";
    case 0x055: return "NP";
    case 0x056: return "GAMEUPDATE";
    case 0x057: return "FMAC";
    case 0x058: return "FACE";
    case 0x05F: return "LIBRARY";
    case 0x061: return "MPEG";
    case 0x062: return "AVC";
    case 0x063: return "ATRAC";
    case 0x064: return "ASF";
    case 0x065: return "JPEG";
    case 0x066: return "AVI";
    case 0x067: return "MP3";
    case 0x068: return "G729";
    case 0x069: return "AAC";
    case 0x07F: return "CODEC";
    default: return nullptr;
  }
}

const char* ge_cmd_name(uint8_t cmd) {
  switch (cmd) {
    case 0x00: return "NOP";
    case 0x01: return "VADDR";
    case 0x02: return "IADDR";
    case 0x04: return "PRIM";
    case 0x05: return "BEZIER";
    case 0x06: return "SPLINE";
    case 0x07: return "BBOX";
    case 0x08: return "JUMP";
    case 0x09: return "BJUMP";
    case 0x0A: return "CALL";
    case 0x0B: return "RET";
    case 0x0C: return "END";
    case 0x0E: return "SIGNAL";
    case 0x0F: return "FINISH";
    case 0x10: return "BASE";
    case 0x12: return "VTYPE";
    case 0x13: return "OFFSET_ADDR";
    case 0x14: return "ORIGIN";
    case 0x15: return "REGION1";
    case 0x16: return "REGION2";
    case 0x17: return "LIGHTING_ENABLE";
    case 0x18: return "LIGHT_ENABLE0";
    case 0x19: return "LIGHT_ENABLE1";
    case 0x1A: return "LIGHT_ENABLE2";
    case 0x1B: return "LIGHT_ENABLE3";
    case 0x1C: return "DEPTH_CLIP_ENABLE";
    case 0x1D: return "CULL_FACE_ENABLE";
    case 0x1E: return "TEXTURE_ENABLE";
    case 0x1F: return "FOG_ENABLE";
    case 0x20: return "DITHER_ENABLE";
    case 0x21: return "ALPHA_BLEND_ENABLE";
    case 0x22: return "ALPHA_TEST_ENABLE";
    case 0x23: return "Z_TEST_ENABLE";
    case 0x24: return "STENCIL_TEST_ENABLE";
    case 0x25: return "ANTI_ALIAS_ENABLE";
    case 0x26: return "PATCH_CULL_ENABLE";
    case 0x27: return "COLOR_TEST_ENABLE";
    case 0x28: return "LOGIC_OP_ENABLE";
    case 0x2A: return "BONE_MATRIX_NUM";
    case 0x2B: return "BONE_MATRIX_DATA";
    case 0x2C: return "MORPH_WEIGHT0";
    case 0x2D: return "MORPH_WEIGHT1";
    case 0x2E: return "MORPH_WEIGHT2";
    case 0x2F: return "MORPH_WEIGHT3";
    case 0x30: return "MORPH_WEIGHT4";
    case 0x31: return "MORPH_WEIGHT5";
    case 0x32: return "MORPH_WEIGHT6";
    case 0x33: return "MORPH_WEIGHT7";
    case 0x36: return "PATCH_DIVISION";
    case 0x37: return "PATCH_PRIMITIVE";
    case 0x38: return "PATCH_FACING";
    case 0x3A: return "WORLD_MATRIX_NUM";
    case 0x3B: return "WORLD_MATRIX_DATA";
    case 0x3C: return "VIEW_MATRIX_NUM";
    case 0x3D: return "VIEW_MATRIX_DATA";
    case 0x3E: return "PROJ_MATRIX_NUM";
    case 0x3F: return "PROJ_MATRIX_DATA";
    case 0x40: return "TGEN_MATRIX_NUM";
    case 0x41: return "TGEN_MATRIX_DATA";
    case 0x42: return "VIEWPORT_X_SCALE";
    case 0x43: return "VIEWPORT_Y_SCALE";
    case 0x44: return "VIEWPORT_Z_SCALE";
    case 0x45: return "VIEWPORT_X_CENTER";
    case 0x46: return "VIEWPORT_Y_CENTER";
    case 0x47: return "VIEWPORT_Z_CENTER";
    case 0x48: return "TEX_SCALE_U";
    case 0x49: return "TEX_SCALE_V";
    case 0x4A: return "TEX_OFFSET_U";
    case 0x4B: return "TEX_OFFSET_V";
    case 0x4C: return "OFFSET_X";
    case 0x4D: return "OFFSET_Y";
    case 0x50: return "SHADE_MODE";
    case 0x51: return "NORMAL_REVERSE";
    case 0x53: return "MATERIAL_COLOR";
    case 0x54: return "MATERIAL_EMISSIVE";
    case 0x55: return "AMBIENT_COLOR";
    case 0x56: return "MATERIAL_DIFFUSE";
    case 0x57: return "MATERIAL_SPECULAR";
    case 0x58: return "AMBIENT_ALPHA";
    case 0x5B: return "MATERIAL_SPECULAR_COEF";
    case 0x5C: return "AMBIENT_LIGHT_COLOR";
    case 0x5D: return "AMBIENT_LIGHT_ALPHA";
    case 0x5E: return "LIGHT_MODE";
    case 0x5F: return "LIGHT_TYPE0";
    case 0x60: return "LIGHT_TYPE1";
    case 0x61: return "LIGHT_TYPE2";
    case 0x62: return "LIGHT_TYPE3";
    case 0x9B: return "CULL";
    case 0x9C: return "FRAME_BUF_PTR";
    case 0x9D: return "FRAME_BUF_WIDTH";
    case 0x9E: return "Z_BUF_PTR";
    case 0x9F: return "Z_BUF_WIDTH";
    case 0xA0: return "TEX_ADDR0";
    case 0xA1: return "TEX_ADDR1";
    case 0xA2: return "TEX_ADDR2";
    case 0xA3: return "TEX_ADDR3";
    case 0xA4: return "TEX_ADDR4";
    case 0xA5: return "TEX_ADDR5";
    case 0xA6: return "TEX_ADDR6";
    case 0xA7: return "TEX_ADDR7";
    case 0xA8: return "TEX_BUF_WIDTH0";
    case 0xA9: return "TEX_BUF_WIDTH1";
    case 0xAA: return "TEX_BUF_WIDTH2";
    case 0xAB: return "TEX_BUF_WIDTH3";
    case 0xAC: return "TEX_BUF_WIDTH4";
    case 0xAD: return "TEX_BUF_WIDTH5";
    case 0xAE: return "TEX_BUF_WIDTH6";
    case 0xAF: return "TEX_BUF_WIDTH7";
    case 0xB0: return "CLUT_BUF_PTR";
    case 0xB1: return "CLUT_BUF_WIDTH";
    case 0xB2: return "TRANSFER_SRC";
    case 0xB3: return "TRANSFER_SRC_W";
    case 0xB4: return "TRANSFER_DST";
    case 0xB5: return "TRANSFER_DST_W";
    case 0xB8: return "TEX_SIZE0";
    case 0xB9: return "TEX_SIZE1";
    case 0xBA: return "TEX_SIZE2";
    case 0xBB: return "TEX_SIZE3";
    case 0xBC: return "TEX_SIZE4";
    case 0xBD: return "TEX_SIZE5";
    case 0xBE: return "TEX_SIZE6";
    case 0xBF: return "TEX_SIZE7";
    case 0xC0: return "TEX_MAP_MODE";
    case 0xC1: return "TEX_SHADE_MAPPING";
    case 0xC2: return "TEX_MODE";
    case 0xC3: return "TEX_FORMAT";
    case 0xC4: return "CLUT_LOAD";
    case 0xC5: return "CLUT_FORMAT";
    case 0xC6: return "TEX_FILTER";
    case 0xC7: return "TEX_WRAP";
    case 0xC8: return "TEX_LEVEL";
    case 0xC9: return "TEX_FUNC";
    case 0xCA: return "TEX_ENV_COLOR";
    case 0xCB: return "TEX_FLUSH";
    case 0xCC: return "TEX_SYNC";
    case 0xCD: return "FOG1";
    case 0xCE: return "FOG2";
    case 0xCF: return "FOG_COLOR";
    case 0xD0: return "TEX_LOD_SLOPE";
    case 0xD2: return "FRAMEBUF_PIX_FORMAT";
    case 0xD3: return "CLEAR_MODE";
    case 0xD4: return "SCISSOR1";
    case 0xD5: return "SCISSOR2";
    case 0xD6: return "MIN_Z";
    case 0xD7: return "MAX_Z";
    case 0xD8: return "COLOR_TEST";
    case 0xD9: return "COLOR_REF";
    case 0xDA: return "COLOR_TESTMASK";
    case 0xDB: return "ALPHA_TEST";
    case 0xDC: return "STENCIL_TEST";
    case 0xDD: return "STENCIL_OP";
    case 0xDE: return "Z_TEST";
    case 0xDF: return "BLEND_MODE";
    case 0xE0: return "BLEND_FIXED_A";
    case 0xE1: return "BLEND_FIXED_B";
    case 0xE2: return "DITH0";
    case 0xE3: return "DITH1";
    case 0xE4: return "DITH2";
    case 0xE5: return "DITH3";
    case 0xE6: return "LOGIC_OP";
    case 0xE7: return "Z_MASK";
    case 0xE8: return "MASK_COLOR";
    case 0xE9: return "MASK_ALPHA";
    case 0xEA: return "TRANSFER_START";
    case 0xEB: return "TRANSFER_SRC_OFFSET";
    case 0xEC: return "TRANSFER_DST_OFFSET";
    case 0xED: return "TRANSFER_FORMAT";
    case 0xEE: return "TRANSFER_SIZE";
    default: return nullptr;
  }
}

class SceResultRenderer final : public ConstantRenderer {
 public:
  SceResultRenderer() : ConstantRenderer("ps2psp.psp.sce_result") {}

  bool IsValidForType(HighLevelILFunction* func, Type* type) override {
    if (!is_psp_hlil_func(func) || !type) return false;
    if (type_has_name(type, "SceResult")) return true;
    return type->GetClass() == IntegerTypeClass && type->GetWidth() == 4;
  }

  bool RenderConstant(const HighLevelILInstruction& instr, Type* type, int64_t val,
                      HighLevelILTokenEmitter& tokens, DisassemblySettings*,
                      BNOperatorPrecedence) override {
    if (!is_psp_hlil_func(instr.function)) return false;
    const uint32_t u = static_cast<uint32_t>(val);
    const bool explicit_type = type_has_name(type, "SceResult");
    const bool ctx_match = explicit_type || parent_context_matches(instr, "SceResult");

    if (u == 0) {
      // Never render ordered sign checks (`res < 0`, `res >= 0`) as `res < SCE_ERROR_OK`.
      if (!ctx_match || is_ordered_comparison_parent(instr)) return false;
      tokens.Append(CodeSymbolToken, "SCE_ERROR_OK");
      return true;
    }

    if (const char* exact = lookup_sce_error_name(u)) {
      if (ctx_match || is_unambiguous_error_parent(instr)) {
        tokens.Append(CodeSymbolToken, exact);
        return true;
      }
      return false;
    }

    if (!ctx_match) return false;

    // Only format structured SCE errors when bit 31 (Error) is set, reserved bits [29:28] == 0,
    // and value is not the bare sign bit 0x80000000.
    if ((u & 0xB0000000u) != 0x80000000u || u == 0x80000000u) return false;

    const uint32_t fac = (u >> 16) & 0x0FFFu;
    const uint32_t code = u & 0xFFFFu;
    const char* fac_s = sce_facility_name(fac);

    char hex_code[16];
    std::snprintf(hex_code, sizeof(hex_code), "0x%04x", code);

    tokens.Append(CodeSymbolToken, "SCE_ERROR");
    tokens.AppendOpenParen();
    if (fac_s) {
      tokens.Append(TypeNameToken, fac_s);
    } else {
      char fbuf[16];
      std::snprintf(fbuf, sizeof(fbuf), "0x%03x", fac);
      tokens.Append(IntegerToken, fbuf, fac);
    }
    tokens.Append(TextToken, ", ");
    tokens.Append(IntegerToken, hex_code, code);
    tokens.AppendCloseParen();
    return true;
  }
};

class PspGeCmdRenderer final : public ConstantRenderer {
 public:
  PspGeCmdRenderer() : ConstantRenderer("ps2psp.psp.ge_cmd") {}

  bool IsValidForType(HighLevelILFunction* func, Type* type) override {
    if (!is_psp_hlil_func(func) || !type) return false;
    if (type_has_name(type, "PspGeCmd")) return true;
    return type->GetClass() == IntegerTypeClass && type->GetWidth() == 4;
  }

  bool RenderConstant(const HighLevelILInstruction& instr, Type* type, int64_t val,
                      HighLevelILTokenEmitter& tokens, DisassemblySettings*,
                      BNOperatorPrecedence) override {
    if (!is_psp_hlil_func(instr.function)) return false;
    if (!type_has_name(type, "PspGeCmd") && !parent_context_matches(instr, "PspGeCmd")) {
      return false;
    }

    const uint32_t u = static_cast<uint32_t>(val);
    const uint8_t cmd = static_cast<uint8_t>((u >> 24) & 0xFFu);
    const uint32_t arg = u & 0x00FFFFFFu;
    const char* cname = ge_cmd_name(cmd);

    tokens.Append(CodeSymbolToken, "GE_CMD");
    tokens.AppendOpenParen();
    if (cname) {
      tokens.Append(TypeNameToken, cname);
    } else {
      char cbuf[16];
      std::snprintf(cbuf, sizeof(cbuf), "0x%02x", cmd);
      tokens.Append(IntegerToken, cbuf, cmd);
    }
    if (arg != 0 || (cmd != 0x00 && cmd != 0x0B && cmd != 0x0C && cmd != 0x0F && cmd != 0xCB && cmd != 0xCC)) {
      char abuf[16];
      std::snprintf(abuf, sizeof(abuf), "0x%x", arg);
      tokens.Append(TextToken, ", ");
      tokens.Append(IntegerToken, abuf, arg);
    }
    tokens.AppendCloseParen();
    return true;
  }
};

class SceModuleInfoDataRenderer final : public DataRenderer {
 public:
  bool IsValidForData(BinaryView*, uint64_t, Type* type,
                      std::vector<std::pair<Type*, size_t>>& context) override {
    return DataRenderer::IsStructOfTypeName(type, "SceModuleInfo", context);
  }

  std::vector<DisassemblyTextLine> GetLinesForData(
      BinaryView* data, uint64_t addr, Type*, const std::vector<InstructionTextToken>& prefix,
      size_t, std::vector<std::pair<Type*, size_t>>&, const std::string&) override {
    uint8_t b[52];
    if (!data || data->Read(b, addr, sizeof(b)) < sizeof(b)) return {};

    const uint16_t attr = loader::rd_u16_le(b + 0);
    const uint8_t v_min = b[2];
    const uint8_t v_maj = b[3];
    const void* nul = std::memchr(b + 4, '\0', 28);
    const std::string name(reinterpret_cast<const char*>(b + 4),
                           nul ? static_cast<size_t>(static_cast<const uint8_t*>(nul) - (b + 4)) : 28u);
    const uint32_t gp = loader::rd_u32_le(b + 0x20);
    const uint32_t ent_top = loader::rd_u32_le(b + 0x24);
    const uint32_t ent_end = loader::rd_u32_le(b + 0x28);
    const uint32_t stub_top = loader::rd_u32_le(b + 0x2C);
    const uint32_t stub_end = loader::rd_u32_le(b + 0x30);

    char tail[160];
    std::snprintf(tail, sizeof(tail), " v%u.%u [%s] gp=0x%08x ent=0x%08x..0x%08x stub=0x%08x..0x%08x",
                  v_maj, v_min, (attr & 0x1000u) ? "kernel" : "user", gp, ent_top, ent_end, stub_top, stub_end);

    DisassemblyTextLine line;
    line.addr = addr;
    line.tokens = prefix;
    line.tokens.emplace_back(TypeNameToken, "SceModuleInfo");
    line.tokens.emplace_back(TextToken, " ");
    line.tokens.emplace_back(StringToken, "\"" + name + "\"");
    line.tokens.emplace_back(TextToken, tail);
    return {line};
  }
};

}  // namespace

void register_psp_renderers() {
  ConstantRenderer::Register(new SceResultRenderer());
  ConstantRenderer::Register(new PspGeCmdRenderer());
  DataRendererContainer::RegisterTypeSpecificDataRenderer(new SceModuleInfoDataRenderer());
}

}  // namespace ps2psp::render
