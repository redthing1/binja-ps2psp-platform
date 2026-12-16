#!/usr/bin/env python3
"""Generate src/data/ps2_iop_ordinals_data.inc from ps2sdk IOP & common headers + exports.tab.

Usage:
    python3 tools/gen_iop_ordinals.py <path/to/ps2sdk> src/data/ps2_iop_ordinals_data.inc
"""
from __future__ import annotations

import pathlib
import re
import sys

SKIP_EXPORT_NAMES = {
    "_start", "_retonly", "_retzero", "_dummy", "dummy", "dummyentry",
    "NULL", "0", "_init", "_exit",
}

NORETURN_IOP_FUNCS = {
    "ExitThread",
    "ExitDeleteThread",
}

# Clean normalized types so parse_sdk_prototype parses every prototype cleanly.
TYPE_REPLACEMENTS = [
    (r"\b__attribute__\s*\(\([^)]*\)\)", ""),
    (r"\bextern\b", ""),
    (r"\bstatic\b", ""),
    (r"\binline\b", ""),
    (r"\b__inline__\b", ""),
    (r"\bu64\b", "uint64_t"),
    (r"\bs64\b", "int64_t"),
    (r"\bu32\b", "uint32_t"),
    (r"\bs32\b", "int32_t"),
    (r"\bu16\b", "uint16_t"),
    (r"\bs16\b", "int16_t"),
    (r"\bu8\b", "uint8_t"),
    (r"\bs8\b", "int8_t"),
    (r"\bsize_t\b", "uint32_t"),
    (r"\bssize_t\b", "int32_t"),
    (r"\bSifRpcFunc_t\b", "void *"),
    (r"\bSifRpcEndFunc_t\b", "void *"),
]

# Known safe types in ps2-iop-sdk TypeLibrary.
SAFE_IDENT_TYPES = {
    "void", "char", "short", "int", "long", "unsigned", "signed", "const", "volatile",
    "int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t", "int64_t", "uint64_t",
    "iop_thread_t", "iop_thread_info_t", "iop_sema_t", "iop_sema_info_t",
    "iop_event_t", "iop_event_info_t", "iop_mbx_t", "iop_mbx_status_t",
    "iop_sys_clock_t", "iop_library_t", "SifDmaTransfer_t", "SifCmdHeader_t",
    "SifRpcHeader_t", "SifRpcClientData_t", "SifRpcServerData_t", "SifRpcDataQueue_t",
}


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def sanitize_proto(raw_ret: str, name: str, raw_args: str) -> str:
    decl = f"{raw_ret} {name}({raw_args})"
    for pat, rep in TYPE_REPLACEMENTS:
        decl = re.sub(pat, rep, decl)
    decl = re.sub(r"\s+", " ", decl).strip()
    if "..." in decl and not decl.endswith(", ...)"):
        return ""
    m = re.match(r"^(.+?[\s\*])" + re.escape(name) + r"\s*\((.*)\)$", decl)
    if not m:
        return ""
    ret_s = m.group(1).strip()
    args_s = m.group(2).strip()

    def norm_type(ts: str, is_param: bool) -> str | None:
        ts = ts.strip()
        if not ts:
            return None
        if ts == "...":
            return "..."
        if ts == "void":
            return "void"
        if "(*" in ts:
            return "void *"
        extra_ptrs = 0
        if is_param:
            # Strip array dimensions (`int heights[32]` or `char *argv[]`) -> extra pointer depth!
            arr_matches = re.findall(r"\[\s*[0-9A-Za-z_]*\s*\]", ts)
            extra_ptrs = len(arr_matches)
            ts_clean = re.sub(r"\[\s*[0-9A-Za-z_]*\s*\]", "", ts).strip()
            # Strip trailing parameter name if not a type keyword/name
            pm = re.match(r"^(.*[\s\*])([A-Za-z_][A-Za-z0-9_]*)$", ts_clean)
            if pm:
                tail = pm.group(2)
                if tail not in SAFE_IDENT_TYPES:
                    ts_clean = pm.group(1).strip()
            ts = ts_clean
            if extra_ptrs > 0:
                ts = ts + (" *" if not ts.endswith("*") else "") + ("*" * (extra_ptrs - 1))
        ptr_count = ts.count("*")
        base = re.sub(r"\b(const|volatile|struct|union|enum)\b", "", ts)
        base = base.replace("*", " ").strip()
        tokens = base.split()
        if not tokens:
            return ("void " + "*" * ptr_count) if ptr_count > 0 else None
        if all(t in SAFE_IDENT_TYPES for t in tokens):
            ts = re.sub(r"\bstruct\s+", "", ts)
            return re.sub(r"\s+", " ", ts).strip()
        if ptr_count > 0:
            const_prefix = "const " if re.search(r"\bconst\b", ts) else ""
            return f"{const_prefix}void {'*' * ptr_count}"
        return None

    nret = norm_type(ret_s, False)
    if not nret:
        return ""
    if not args_s or args_s == "void":
        return f"{nret} {name}(void)"

    out_args: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in args_s:
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            out_args.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if cur:
        out_args.append("".join(cur))

    norm_args: list[str] = []
    for a in out_args:
        na = norm_type(a, True)
        if not na:
            return ""
        norm_args.append(na)
    return f"{nret} {name}({', '.join(norm_args)})"


def extract_protos_from_text(text: str) -> dict[str, str]:
    clean = strip_comments(text)
    protos: dict[str, str] = {}
    # Match both `int foo(...)` AND pointer-return `void *memcpy(...)` / `char *strcpy(...)`!
    pat = re.compile(
        r"(?:^|\n)\s*([A-Za-z_][A-Za-z0-9_\s]*?(?:\s+|\s*\*+\s*))([A-Za-z_][A-Za-z0-9_]*)\s*\(([^;{}]*)\)\s*;",
        re.M,
    )
    for m in pat.finditer(clean):
        ret, name, args = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
        if ret.startswith("#") or name in {"if", "while", "for", "switch", "return", "DECLARE_IMPORT"}:
            continue
        p = sanitize_proto(ret, name, args)
        if p:
            protos[name] = p
    return protos


def parse_exports_tab(clean: str, entries: dict[tuple[str, int], tuple[str, str]], all_protos: dict[str, str]) -> None:
    """Line-oriented exports.tab parser with #if/#elif/#else/#endif ordinal-alignment tracking."""
    active_libs: list[str] = []
    in_table = False
    ord_idx = 0
    # Stack of [saved_ord, max_ord] for #if / #elif / #else / #endif inside a table
    pp_stack: list[list[int]] = []

    for line in clean.splitlines():
        s = line.strip()
        if not s:
            continue

        if re.match(r"^#\s*if", s):
            if in_table:
                pp_stack.append([ord_idx, ord_idx])
            continue
        if re.match(r"^#\s*(?:elif|else)\b", s):
            if in_table and pp_stack:
                pp_stack[-1][1] = max(pp_stack[-1][1], ord_idx)
                ord_idx = pp_stack[-1][0]
            continue
        if re.match(r"^#\s*endif\b", s):
            if in_table and pp_stack:
                saved, max_o = pp_stack.pop()
                ord_idx = max(max_o, ord_idx)
            continue

        tm = re.search(r"DECLARE_EXPORT_TABLE\s*\(\s*([A-Za-z0-9_]+)\s*,", s)
        if tm:
            lib = tm.group(1)[:8]
            if not in_table:
                in_table = True
                active_libs = [lib]
                ord_idx = 0
                pp_stack.clear()
            elif ord_idx == 0 and lib not in active_libs:
                # Alternate library name inside #if/#elif/#else before the shared table body (e.g. rmman2/rmmanx)
                active_libs.append(lib)
            continue

        if "END_EXPORT_TABLE" in s:
            in_table = False
            active_libs.clear()
            ord_idx = 0
            pp_stack.clear()
            continue

        if not in_table:
            continue

        for em in re.finditer(r"DECLARE_EXPORT\s*\(\s*([A-Za-z0-9_]+)\s*\)", s):
            fname = em.group(1)
            if fname not in SKIP_EXPORT_NAMES and not fname.startswith("_dummy"):
                for lib in active_libs:
                    if (lib, ord_idx) not in entries:
                        entries[(lib, ord_idx)] = (fname, all_protos.get(fname, ""))
            ord_idx += 1


def c_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def main() -> int:
    if len(sys.argv) != 3:
        sys.stderr.write("usage: gen_iop_ordinals.py <ps2sdk_dir> <out.inc>\n")
        return 2
    ps2sdk = pathlib.Path(sys.argv[1])
    out_path = pathlib.Path(sys.argv[2])
    iop_dir = ps2sdk / "iop"
    common_inc = ps2sdk / "common" / "include"

    # (lib8, ordinal) -> (name, proto)
    entries: dict[tuple[str, int], tuple[str, str]] = {}
    all_protos: dict[str, str] = {}

    # 1. Collect prototypes from BOTH common/include and iop headers!
    if common_inc.exists():
        for hdr in sorted(common_inc.rglob("*.h")):
            text = hdr.read_text(encoding="utf-8", errors="replace")
            all_protos.update(extract_protos_from_text(text))

    # 2. Parse all IOP headers for prototypes and EVERY DECLARE_IMPORT_TABLE..END_IMPORT_TABLE block!
    tbl_pat = re.compile(
        r"DECLARE_IMPORT_TABLE\s*\(\s*([A-Za-z0-9_]+)\s*,[^)]*\)(.*?)END_IMPORT_TABLE",
        re.S,
    )
    imp_pat = re.compile(r"DECLARE_IMPORT\s*\(\s*(0x[0-9A-Fa-f]+|\d+)\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)")

    for hdr in sorted(iop_dir.rglob("*.h")):
        text = hdr.read_text(encoding="utf-8", errors="replace")
        all_protos.update(extract_protos_from_text(text))
        clean = strip_comments(text)
        for tm in tbl_pat.finditer(clean):
            lib = tm.group(1)[:8]
            body = tm.group(2)
            for im in imp_pat.finditer(body):
                ordinal = int(im.group(1), 0)
                fname = im.group(2)
                if fname in SKIP_EXPORT_NAMES or fname.startswith("_dummy"):
                    continue
                entries[(lib, ordinal)] = (fname, all_protos.get(fname, ""))

    # 3. Parse all exports.tab files for additional libraries & ordinals.
    for tab in sorted(iop_dir.rglob("exports.tab")):
        clean = strip_comments(tab.read_text(encoding="utf-8", errors="replace"))
        parse_exports_tab(clean, entries, all_protos)

    # Refresh prototypes from global map
    final_list = []
    for (lib, ordinal), (fname, proto) in sorted(entries.items()):
        p = proto or all_protos.get(fname, "")
        nr = fname in NORETURN_IOP_FUNCS
        final_list.append((lib, ordinal, fname, p, nr))

    lines = [
        "// Auto-generated by tools/gen_iop_ordinals.py from ps2sdk IOP & common headers and exports.tab.",
        f"// Total PS2 IOP (lib8, ordinal) entries: {len(final_list)}",
        "static const Ps2IopOrdinalEntry kPs2IopOrdinals[] = {",
    ]
    proto_count = 0
    for lib, ordinal, fname, p, nr in final_list:
        if p:
            proto_count += 1
        nr_s = "true" if nr else "false"
        lines.append(f'    {{"{c_escape(lib)}", {ordinal}, "{c_escape(fname)}", "{c_escape(p)}", {nr_s}}},')
    lines.append("};")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(final_list)} PS2 IOP ordinals ({proto_count} typed prototypes) to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
