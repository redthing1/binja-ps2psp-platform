#!/usr/bin/env python3
"""Generate src/data/ps2_iop_ordinals_data.inc from ps2sdk IOP headers & exports.tab.

Usage:
    python3 tools/gen_iop_ordinals.py <path/to/ps2sdk> src/data/ps2_iop_ordinals_data.inc
"""
from __future__ import annotations

import pathlib
import re
import sys

SKIP_EXPORT_NAMES = {"_start", "_retonly", "_dummy", "dummy", "NULL", "0", "_init", "_exit"}

# Clean normalized types so ClangTypeParser parses every prototype cleanly.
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
]

# Known safe types in ps2-iop-sdk TypeLibrary.
SAFE_IDENT_TYPES = {
    "void", "char", "short", "int", "long", "unsigned", "signed", "const", "volatile",
    "int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t", "int64_t", "uint64_t",
    "iop_thread_t", "iop_thread_info_t", "iop_sema_t", "iop_sema_info_t",
    "iop_event_t", "iop_event_info_t", "iop_mbx_t", "iop_mbx_status_t",
    "iop_sys_clock_t", "iop_library_t", "SifDmaTransfer_t", "SifCmdHeader_t",
    "SifRpcClientData_t", "SifRpcServerData_t", "SifRpcDataQueue_t",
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
    # Check if all identifiers in type positions are known safe primitives or pointers;
    # if unknown SDK structs appear by value, skip to clean fallback signature.
    if "..." in decl and not decl.endswith(", ...)"):
        return ""
    # Replace unknown `struct Foo *` or `Foo_t *` pointers with `void *` so ClangTypeParser never fails.
    m = re.match(r"^(.+?)\s+" + re.escape(name) + r"\s*\((.*)\)$", decl)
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
        # Function pointer parameter -> void *
        if "(*" in ts:
            return "void *"
        # Strip array suffix
        is_ptr = "*" in ts or "[" in ts
        # Extract base tokens (drop parameter name if present)
        if is_param:
            # Remove trailing parameter identifier if not just a type
            ts_clean = re.sub(r"\[\s*[0-9A-Za-z_]*\s*\]", "*", ts)
            # If ends with identifier after space or *, strip param name
            pm = re.match(r"^(.*[\s\*])([A-Za-z_][A-Za-z0-9_]*)$", ts_clean)
            if pm:
                tail = pm.group(2)
                if tail not in SAFE_IDENT_TYPES:
                    ts_clean = pm.group(1).strip()
            ts = ts_clean
            is_ptr = "*" in ts
        base = re.sub(r"\b(const|volatile|struct|union|enum)\b", "", ts)
        base = base.replace("*", " ").strip()
        tokens = base.split()
        if not tokens:
            return "void *" if is_ptr else None
        if all(t in SAFE_IDENT_TYPES for t in tokens):
            # Keep const char * and known struct pointers clean!
            if "struct" in ts:
                ts = re.sub(r"\bstruct\s+", "", ts)
            return re.sub(r"\s+", " ", ts).strip()
        if is_ptr:
            const_prefix = "const " if re.search(r"\bconst\b", ts) else ""
            return f"{const_prefix}void *"
        return None

    nret = norm_type(ret_s, False)
    if not nret:
        return ""
    if not args_s or args_s == "void":
        return f"{nret} {name}(void)"
    out_args: list[str] = []
    # Split args carefully (skip nested parens)
    depth = 0
    cur = []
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
    pat = re.compile(r"(?:^|\n)\s*([A-Za-z_][A-Za-z0-9_\s\*]+?)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^;{}]*)\)\s*;", re.M)
    for m in pat.finditer(clean):
        ret, name, args = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
        if ret.startswith("#") or name in {"if", "while", "for", "switch", "return", "DECLARE_IMPORT"}:
            continue
        p = sanitize_proto(ret, name, args)
        if p:
            protos[name] = p
    return protos


def c_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def main() -> int:
    if len(sys.argv) != 3:
        sys.stderr.write("usage: gen_iop_ordinals.py <ps2sdk_dir> <out.inc>\n")
        return 2
    ps2sdk = pathlib.Path(sys.argv[1])
    out_path = pathlib.Path(sys.argv[2])
    iop_dir = ps2sdk / "iop"

    # (lib8, ordinal) -> (name, proto)
    entries: dict[tuple[str, int], tuple[str, str]] = {}
    all_protos: dict[str, str] = {}

    # 1. Parse all IOP headers for prototypes and DECLARE_IMPORT tables.
    for hdr in sorted(iop_dir.rglob("*.h")):
        text = hdr.read_text(encoding="utf-8", errors="replace")
        all_protos.update(extract_protos_from_text(text))
        clean = strip_comments(text)
        # Find DECLARE_IMPORT_TABLE(lib, maj, min)
        tbl_m = re.search(r"DECLARE_IMPORT_TABLE\s*\(\s*([A-Za-z0-9_]+)\s*,", clean)
        if not tbl_m:
            continue
        lib = tbl_m.group(1)[:8]
        for im in re.finditer(r"DECLARE_IMPORT\s*\(\s*(0x[0-9A-Fa-f]+|\d+)\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)", clean):
            ordinal = int(im.group(1), 0)
            fname = im.group(2)
            if fname in SKIP_EXPORT_NAMES:
                continue
            entries[(lib, ordinal)] = (fname, all_protos.get(fname, ""))

    # 2. Parse all exports.tab files for additional libraries & ordinals.
    for tab in sorted(iop_dir.rglob("exports.tab")):
        clean = strip_comments(tab.read_text(encoding="utf-8", errors="replace"))
        # Handle multiple export tables in one file
        parts = re.split(r"DECLARE_EXPORT_TABLE\s*\(", clean)
        for part in parts[1:]:
            lm = re.match(r"\s*([A-Za-z0-9_]+)\s*,", part)
            if not lm:
                continue
            lib = lm.group(1)[:8]
            body = part.split("END_EXPORT_TABLE")[0]
            ord_idx = 0
            for em in re.finditer(r"DECLARE_EXPORT\s*\(\s*([A-Za-z0-9_]+)\s*\)", body):
                fname = em.group(1)
                if fname not in SKIP_EXPORT_NAMES and not fname.startswith("_dummy") and (lib, ord_idx) not in entries:
                    entries[(lib, ord_idx)] = (fname, all_protos.get(fname, ""))
                ord_idx += 1

    # Refresh prototypes from global map
    final_list = []
    for (lib, ordinal), (fname, proto) in sorted(entries.items()):
        p = proto or all_protos.get(fname, "")
        final_list.append((lib, ordinal, fname, p))

    lines = [
        "// Auto-generated by tools/gen_iop_ordinals.py from ps2sdk IOP headers and exports.tab.",
        f"// Total PS2 IOP (lib8, ordinal) entries: {len(final_list)}",
        "static const Ps2IopOrdinalEntry kPs2IopOrdinals[] = {",
    ]
    proto_count = 0
    for lib, ordinal, fname, p in final_list:
        if p:
            proto_count += 1
        lines.append(f'    {{"{c_escape(lib)}", {ordinal}, "{c_escape(fname)}", "{c_escape(p)}"}},')
    lines.append("};")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(final_list)} PS2 IOP ordinals ({proto_count} typed prototypes) to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
