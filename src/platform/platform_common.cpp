#include "platform/platform_common.hpp"

#include <cctype>
#include <string_view>

using namespace BinaryNinja;

namespace ps2psp::platform {

namespace {

std::string trim(std::string_view sv) {
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
  return std::string(sv);
}

std::vector<std::string> split_args(std::string_view s) {
  std::vector<std::string> out;
  int depth = 0;
  size_t start = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '(')
      ++depth;
    else if (s[i] == ')')
      --depth;
    else if (s[i] == ',' && depth == 0) {
      out.push_back(trim(s.substr(start, i - start)));
      start = i + 1;
    }
  }
  if (start < s.size()) {
    std::string last = trim(s.substr(start));
    if (!last.empty()) out.push_back(std::move(last));
  }
  return out;
}

bool is_c_type_keyword(std::string_view tok) {
  return tok == "void" || tok == "char" || tok == "short" || tok == "int" || tok == "long" || tok == "float" ||
         tok == "double" || tok == "signed" || tok == "unsigned" || tok == "const" || tok == "volatile" ||
         tok == "struct" || tok == "union" || tok == "enum" || tok == "int8_t" || tok == "uint8_t" ||
         tok == "int16_t" || tok == "uint16_t" || tok == "int32_t" || tok == "uint32_t" || tok == "int64_t" ||
         tok == "uint64_t";
}

// Parse a C type expression (and optional trailing parameter name when `extract_name` is true).
std::pair<Ref<Type>, std::string> parse_c_type(std::string_view raw,
                                               const std::unordered_map<std::string, Ref<Type>>& named_types,
                                               bool extract_name) {
  std::string s = trim(raw);
  if (s.empty()) return {Type::IntegerType(4, true), ""};

  // Function pointer parameter, e.g. `int32_t (*handler)(int32_t)` -> void* with extracted name
  if (auto pos = s.find("(*"); pos != std::string::npos) {
    std::string pname;
    if (extract_name) {
      auto end = s.find(')', pos + 2);
      if (end != std::string::npos) pname = trim(std::string_view(s).substr(pos + 2, end - (pos + 2)));
    }
    return {Type::PointerType(4, Type::VoidType()), pname};
  }

  // Tokenize into words, `*` stars, and `[...]` array suffixes (which decay to pointers in C params)
  size_t array_depth = 0;
  std::vector<std::string> toks;
  for (size_t i = 0; i < s.size();) {
    if (std::isspace(static_cast<unsigned char>(s[i]))) {
      ++i;
      continue;
    }
    if (s[i] == '[') {
      size_t end = s.find(']', i + 1);
      ++array_depth;
      i = (end == std::string::npos) ? s.size() : (end + 1);
      continue;
    }
    if (s[i] == '*') {
      toks.emplace_back("*");
      ++i;
      continue;
    }
    if (std::isalnum(static_cast<unsigned char>(s[i])) || s[i] == '_') {
      size_t j = i;
      while (j < s.size() && (std::isalnum(static_cast<unsigned char>(s[j])) || s[j] == '_')) ++j;
      toks.emplace_back(s.substr(i, j - i));
      i = j;
      continue;
    }
    ++i;
  }

  std::string pname;
  if (extract_name && toks.size() >= 2 && toks.back() != "*") {
    const std::string& last = toks.back();
    if (!is_c_type_keyword(last) && named_types.find(last) == named_types.end()) {
      pname = last;
      toks.pop_back();
    }
  }

  size_t ptr_depth = array_depth;
  bool is_const = false;
  bool is_unsigned = false;
  bool is_signed = false;
  bool is_short = false;
  int long_count = 0;
  std::vector<std::string> base_toks;
  for (const auto& tk : toks) {
    if (tk == "*") {
      ++ptr_depth;
    } else if (tk == "const") {
      if (ptr_depth == array_depth) is_const = true;
    } else if (tk == "volatile" || tk == "struct" || tk == "union" || tk == "enum") {
      continue;
    } else if (tk == "unsigned") {
      is_unsigned = true;
    } else if (tk == "signed") {
      is_signed = true;
    } else if (tk == "short") {
      is_short = true;
    } else if (tk == "long") {
      ++long_count;
    } else {
      base_toks.push_back(tk);
    }
  }

  Ref<Type> base;
  if (base_toks.size() == 1) {
    const std::string& b = base_toks[0];
    if (auto it = named_types.find(b); it != named_types.end()) {
      base = Type::NamedType(QualifiedName(b), it->second);
    } else if (b == "void") {
      base = Type::VoidType();
    } else if (b == "char") {
      base = Type::IntegerType(1, !is_unsigned);
    } else if (b == "int") {
      if (is_short)
        base = Type::IntegerType(2, !is_unsigned);
      else if (long_count >= 2)
        base = Type::IntegerType(8, !is_unsigned);
      else
        base = Type::IntegerType(4, !is_unsigned);
    } else if (b == "float") {
      base = Type::FloatType(4);
    } else if (b == "double") {
      base = Type::FloatType(8);
    } else if (b == "int8_t") {
      base = Type::IntegerType(1, true);
    } else if (b == "uint8_t") {
      base = Type::IntegerType(1, false);
    } else if (b == "int16_t") {
      base = Type::IntegerType(2, true);
    } else if (b == "uint16_t") {
      base = Type::IntegerType(2, false);
    } else if (b == "int32_t") {
      base = Type::IntegerType(4, true);
    } else if (b == "uint32_t") {
      base = Type::IntegerType(4, false);
    } else if (b == "int64_t") {
      base = Type::IntegerType(8, true);
    } else if (b == "uint64_t") {
      base = Type::IntegerType(8, false);
    } else {
      base = Type::IntegerType(4, !is_unsigned);
    }
  } else if (base_toks.empty()) {
    if (is_short)
      base = Type::IntegerType(2, !is_unsigned);
    else if (long_count >= 2)
      base = Type::IntegerType(8, !is_unsigned);
    else if (long_count == 1 || is_unsigned || is_signed)
      base = Type::IntegerType(4, !is_unsigned);
    else
      base = Type::IntegerType(4, true);
  } else {
    base = Type::IntegerType(4, !is_unsigned);
  }

  // Apply `const` to the pointee (e.g. `const char *`), NOT to the pointer itself!
  if (is_const) {
    base = TypeBuilder(base).SetConst(true).Finalize();
  }
  for (size_t i = 0; i < ptr_depth; ++i) {
    base = Type::PointerType(4, base);
  }
  return {base, pname};
}

}  // namespace

void adjust_clang_target(Ref<TypeParser> parser, std::vector<std::string>& arguments, const std::string& triple) {
  if (!parser || parser->GetName() != "ClangTypeParser") return;
  bool replaced = false;
  for (size_t i = 0; i < arguments.size(); ++i) {
    if (arguments[i].rfind("--target=", 0) == 0) {
      arguments[i] = "--target=" + triple;
      replaced = true;
    } else if (arguments[i] == "-target" && i + 1 < arguments.size()) {
      arguments[i + 1] = triple;
      replaced = true;
    }
  }
  if (!replaced) {
    arguments.push_back("--target=" + triple);
  }
}

Ref<Type> parse_sdk_prototype(const char* proto, Ref<CallingConvention> cc,
                              const std::unordered_map<std::string, Ref<Type>>& named_types, bool noreturn,
                              bool is_syscall, uint32_t syscall_id) {
  if (!proto || !proto[0]) return nullptr;
  const std::string_view sv(proto);
  const size_t lp = sv.find('(');
  const size_t rp = sv.rfind(')');
  if (lp == std::string_view::npos || rp == std::string_view::npos || rp < lp) return nullptr;

  // Find function name right before '('
  std::string_view prefix = sv.substr(0, lp);
  while (!prefix.empty() && std::isspace(static_cast<unsigned char>(prefix.back()))) prefix.remove_suffix(1);
  size_t name_start = prefix.size();
  while (name_start > 0 &&
         (std::isalnum(static_cast<unsigned char>(prefix[name_start - 1])) || prefix[name_start - 1] == '_')) {
    --name_start;
  }
  std::string_view ret_sv = prefix.substr(0, name_start);
  auto [ret_ty, unused_name] = parse_c_type(ret_sv, named_types, false);

  std::string_view args_sv = sv.substr(lp + 1, rp - lp - 1);
  auto raw_args = split_args(args_sv);

  std::vector<FunctionParameter> params;
  bool varargs = false;
  if (!(raw_args.size() == 1 && raw_args[0] == "void")) {
    for (size_t i = 0; i < raw_args.size(); ++i) {
      if (raw_args[i] == "...") {
        varargs = true;
        break;
      }
      auto [pty, pname] = parse_c_type(raw_args[i], named_types, true);
      if (pname.empty()) pname = "arg" + std::to_string(i + 1);
      params.emplace_back(pname, std::move(pty));
    }
  }

  TypeBuilder tb = TypeBuilder::FunctionType(std::move(ret_ty), cc, params, varargs);
  tb.SetPure(Confidence<bool>(false, BN_FULL_CONFIDENCE));
  if (noreturn) tb.SetFunctionCanReturn(false);
  if (is_syscall) tb.SetSystemCall(true, syscall_id);
  return tb.Finalize();
}

void register_ps2_sif_types(TypeLibrary* tl, std::unordered_map<std::string, Ref<Type>>& types) {
  auto u32 = Type::IntegerType(4, false);
  auto i32 = Type::IntegerType(4, true);
  auto pvoid = Type::PointerType(4, Type::VoidType());
  auto reg_type = [&](const char* name, Ref<Type> t) {
    tl->AddNamedType(QualifiedName(name), t);
    types[name] = t;
  };

  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(pvoid, "src", 0x00);
    sb.AddMemberAtOffset(pvoid, "dest", 0x04);
    sb.AddMemberAtOffset(i32, "size", 0x08);
    sb.AddMemberAtOffset(i32, "attr", 0x0C);
    sb.SetWidth(0x10);
    reg_type("SifDmaTransfer_t", Type::StructureType(sb.Finalize()));
  }
  {
    StructureBuilder sb;
    sb.AddMemberAtOffset(u32, "psize_dsize", 0x00);
    sb.AddMemberAtOffset(pvoid, "dest", 0x04);
    sb.AddMemberAtOffset(i32, "cid", 0x08);
    sb.AddMemberAtOffset(u32, "opt", 0x0C);
    sb.SetWidth(0x10);
    reg_type("SifCmdHeader_t", Type::StructureType(sb.Finalize()));
  }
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
}

}  // namespace ps2psp::platform
