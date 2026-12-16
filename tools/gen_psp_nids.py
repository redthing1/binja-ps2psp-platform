#!/usr/bin/env python3
"""Generate src/data/psp_nids_data.inc from PSPLibDoc XMLs, pspsdk .S/.h, and uofw headers.

Usage:
    python3 tools/gen_psp_nids.py <psplibdoc_dir> <pspsdk_dir> <uofw_dir> src/data/psp_nids_data.inc
"""
from __future__ import annotations

import pathlib
import re
import struct
import sys
import xml.etree.ElementTree as ET
import zlib

SYSLIB_NIDS: list[tuple[str, int, str]] = [
    ("syslib", 0xD632ACDB, "module_start"),
    ("syslib", 0xCEE8593C, "module_stop"),
    ("syslib", 0xD3744BE0, "module_bootstart"),
    ("syslib", 0x2F064FA6, "module_reboot_before"),
    ("syslib", 0xADF12745, "module_reboot_phase"),
    ("syslib", 0xF01D73A7, "module_info"),
    ("syslib", 0x11B97506, "module_sdk_version"),
    ("syslib", 0x0F7C276C, "module_start_thread_parameter"),
    ("syslib", 0xCF0CC697, "module_stop_thread_parameter"),
    ("syslib", 0xF4F4299D, "module_reboot_before_thread_parameter"),
]

NORETURN_FUNCS = {
    "sceKernelExitThread",
    "sceKernelExitDeleteThread",
    "sceKernelExitGame",
    "sceKernelExitVSHVSH",
    "sceKernelExitVSHKernel",
    "sceKernelSelfStopUnloadModule",
    "_sceKernelExitThread",
}

CORE_LIBS = {
    "ThreadManForUser", "ThreadManForKernel",
    "IoFileMgrForUser", "IoFileMgrForKernel",
    "SysMemUserForUser", "SysMemForKernel",
    "LoadExecForUser", "LoadExecForKernel",
    "ModuleMgrForUser", "ModuleMgrForKernel",
    "LoadCoreForKernel", "UtilsForUser", "UtilsForKernel",
    "InterruptManager", "InterruptManagerForKernel",
    "StdioForUser", "StdioForKernel",
    "Kernel_Library", "SysclibForKernel",
    "sceSuspendForUser", "sceDisplay", "sceDisplay_driver",
    "sceGe_user", "sceGe_driver", "sceCtrl", "sceCtrl_driver",
    "sceAudio", "sceAudio_driver", "sceUtility", "scePower", "scePower_driver",
    "sceRtc", "sceUmdUser", "sceSasCore", "sceAtrac3plus", "sceMpeg", "sceMp3",
    "sceLibFont", "scePsmf", "scePsmfPlayer", "sceNet", "sceNetInet",
    "sceNetApctl", "sceNetAdhoc", "sceNetAdhocctl", "sceNetResolver",
    "sceHttp", "sceSsl", "sceWlanDrv", "sceImpose", "sceHprm", "sceDmac",
    "sceVaudio", "sceOpenPSID", "sceChnnlsv", "sceDeflt", "sceGzip",
}

SAFE_TYPES = {
    "void", "char", "short", "int", "long", "float", "double",
    "unsigned", "signed", "const", "volatile",
    "int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t", "int64_t", "uint64_t",
    "SceUID", "SceSize", "SceSSize", "SceOff", "SceResult", "SceMode",
    "SceUChar", "SceChar8", "SceUChar8", "SceShort16", "SceUShort16",
    "SceInt32", "SceUInt32", "SceInt64", "SceUInt64", "SceFloat", "SceFloat32",
    "SceModuleInfo", "SceKernelThreadInfo", "SceKernelSemaInfo",
    "SceIoStat", "SceIoDirent", "SceCtrlData", "SceGeContext",
    "ScePspFVector4", "ScePspFMatrix4", "PspGeCmd",
}

TYPE_MAP = [
    (r"\b__attribute__\s*\(\([^)]*\)\)", ""),
    (r"\bextern\b", ""),
    (r"\bstatic\b", ""),
    (r"\binline\b", ""),
    (r"\bu64\b", "uint64_t"),
    (r"\bs64\b", "int64_t"),
    (r"\bu32\b", "uint32_t"),
    (r"\bs32\b", "int32_t"),
    (r"\bu16\b", "uint16_t"),
    (r"\bs16\b", "int16_t"),
    (r"\bu8\b", "uint8_t"),
    (r"\bs8\b", "int8_t"),
    (r"\bSceInt\b", "int32_t"),
    (r"\bSceUInt\b", "uint32_t"),
    (r"\bSceBool\b", "int32_t"),
    (r"\bSceVoid\b", "void"),
    (r"\bScePVoid\b", "void *"),
    (r"\bSceUIntPtr\b", "uint32_t"),
    (r"\bSceIntPtr\b", "int32_t"),
    (r"\bSceIores\b", "SceResult"),
    (r"\bSceKernelThreadEntry\b", "void *"),
    (r"\bSceKernelCallbackFunction\b", "void *"),
    (r"\bSceKernelAlarmHandler\b", "void *"),
    (r"\bSceKernelVTimerHandler\b", "void *"),
    (r"\bPspGeCallback\b", "void *"),
    (r"\bsize_t\b", "SceSize"),
    (r"\bssize_t\b", "SceSSize"),
]

# Functions returning SceResult (negative SCE error code on failure) when declared as `int` or `SceInt32`.
RESULT_RETURN_PREFIXES = (
    "sceKernel", "sceIo", "sceDisplay", "sceGe", "sceCtrl", "sceAudio",
    "sceUtility", "scePower", "sceRtc", "sceUmd", "sceSas", "sceAtrac",
    "sceMpeg", "sceFont", "scePsmf", "sceNet", "sceHttp", "sceSsl",
    "sceWlan", "sceImpose", "sceHprm", "sceDmac", "sceVaudio",
)
UID_RETURN_EXACT = {
    "sceKernelCreateThread", "sceKernelGetThreadId", "sceKernelCreateSema",
    "sceKernelCreateEventFlag", "sceKernelCreateMbx", "sceKernelCreateMsgPipe",
    "sceKernelCreateVpl", "sceKernelCreateFpl", "sceKernelCreateCallback",
    "sceKernelAllocPartitionMemory", "sceKernelLoadModule", "sceKernelLoadModule2",
    "sceKernelLoadModuleMs", "sceKernelLoadModuleByID", "sceKernelLoadModuleBufferUsbWlan",
    "sceIoOpen", "sceIoOpenAsync", "sceIoDopen", "sceKernelRegisterSubIntrHandler",
    "sceKernelSetAlarm", "sceKernelSetSysClockAlarm", "sceKernelCreateVTimer",
}


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def is_placeholder_name(name: str, lib: str, nid: int) -> bool:
    if not name:
        return True
    hex_nid = f"{nid:08X}"
    if name.upper().endswith("_" + hex_nid):
        return True
    if name.startswith("sceKernel_unknown") or name.startswith("UNKNOWN_"):
        return True
    return False


def parse_psplibdoc(psplibdoc_dir: pathlib.Path) -> dict[tuple[str, int], str]:
    nids: dict[tuple[str, int], str] = {}
    for xml_path in sorted(psplibdoc_dir.rglob("*.xml")):
        try:
            tree = ET.parse(xml_path)
        except ET.ParseError:
            continue
        root = tree.getroot()
        for lib_el in root.iter("LIBRARY"):
            lname = (lib_el.findtext("NAME") or "").strip()
            if not lname:
                continue
            for fn_el in lib_el.iter("FUNCTION"):
                nid_s = (fn_el.findtext("NID") or "").strip()
                fname = (fn_el.findtext("NAME") or "").strip()
                if not nid_s or not fname:
                    continue
                try:
                    nid = int(nid_s, 16)
                except ValueError:
                    continue
                key = (lname, nid)
                if key not in nids or is_placeholder_name(nids[key], lname, nid):
                    nids[key] = fname
            for var_el in lib_el.iter("VARIABLE"):
                nid_s = (var_el.findtext("NID") or "").strip()
                vname = (var_el.findtext("NAME") or "").strip()
                if not nid_s or not vname:
                    continue
                try:
                    nid = int(nid_s, 16)
                except ValueError:
                    continue
                nids.setdefault((lname, nid), vname)
    return nids


def parse_pspsdk_stubs(pspsdk_dir: pathlib.Path, nids: dict[tuple[str, int], str]) -> None:
    pat = re.compile(
        r'(?:IMPORT_FUNC|IMPORT_FUNC_WITH_ALIAS)\s+"([^"]+)"\s*,\s*(0x[0-9A-Fa-f]+)\s*,\s*([A-Za-z0-9_]+)'
    )
    for s_path in sorted((pspsdk_dir / "src").rglob("*.S")):
        text = s_path.read_text(encoding="utf-8", errors="replace")
        for m in pat.finditer(text):
            lib = m.group(1).strip()
            nid = int(m.group(2), 16)
            fname = m.group(3).strip()
            key = (lib, nid)
            if key not in nids or is_placeholder_name(nids[key], lib, nid):
                nids[key] = fname


def sanitize_psp_proto(raw_ret: str, name: str, raw_args: str) -> str:
    decl = f"{raw_ret} {name}({raw_args})"
    for pat, rep in TYPE_MAP:
        decl = re.sub(pat, rep, decl)
    decl = re.sub(r"\s+", " ", decl).strip()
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
        if "(*" in ts:
            return "void *"
        if is_param:
            ts_clean = re.sub(r"\[\s*[0-9A-Za-z_]*\s*\]", "*", ts)
            pm = re.match(r"^(.*[\s\*])([A-Za-z_][A-Za-z0-9_]*)$", ts_clean)
            if pm and pm.group(2) not in SAFE_TYPES:
                ts_clean = pm.group(1).strip()
            ts = ts_clean
        is_ptr = "*" in ts
        base = re.sub(r"\b(const|volatile|struct|union|enum)\b", "", ts)
        base = base.replace("*", " ").strip()
        tokens = base.split()
        if not tokens:
            return "void *" if is_ptr else None
        if all(t in SAFE_TYPES for t in tokens):
            ts = re.sub(r"\bstruct\s+", "", ts)
            return re.sub(r"\s+", " ", ts).strip()
        if is_ptr:
            const_prefix = "const " if re.search(r"\bconst\b", ts) else ""
            return f"{const_prefix}void *"
        # Unknown enum/typedef scalar passed by value -> int32_t (PSP ABI passes all <=32b enums/handles in 1 GPR)
        if len(tokens) == 1 and re.match(r"^(Sce|Psp|PSP|SCE)", tokens[0]):
            return "int32_t"
        return None

    nret = norm_type(ret_s, False)
    if not nret:
        return ""
    # Upgrade `int` / `int32_t` / `SceInt32` returns on standard SCE error-returning APIs to SceResult
    # so BN automatically triggers our SceResult HLIL ConstantRenderer!
    if name in UID_RETURN_EXACT:
        nret = "SceUID"
    elif nret in {"int", "int32_t", "SceInt32"} and name.startswith(RESULT_RETURN_PREFIXES):
        if not any(k in name for k in ("GetSize", "GetTotal", "GetMax", "GetCount", "GetNum", "Is", "Read", "Write")):
            nret = "SceResult"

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


def collect_prototypes(roots: list[pathlib.Path], known_names: set[str]) -> dict[str, str]:
    protos: dict[str, str] = {}
    pat = re.compile(r"(?:^|\n)\s*([A-Za-z_][A-Za-z0-9_\s\*]+?)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^;{}]*)\)\s*;", re.M)
    for root in roots:
        if not root.exists():
            continue
        for hdr in sorted(root.rglob("*.h")):
            clean = strip_comments(hdr.read_text(encoding="utf-8", errors="replace"))
            for m in pat.finditer(clean):
                ret, name, args = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
                if name not in known_names or name in protos:
                    continue
                if ret.startswith("#"):
                    continue
                p = sanitize_psp_proto(ret, name, args)
                if p:
                    protos[name] = p
    return protos


def c_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def main() -> int:
    if len(sys.argv) != 5:
        sys.stderr.write("usage: gen_psp_nids.py <psplibdoc> <pspsdk> <uofw> <out.inc>\n")
        return 2
    psplibdoc_dir = pathlib.Path(sys.argv[1])
    pspsdk_dir = pathlib.Path(sys.argv[2])
    uofw_dir = pathlib.Path(sys.argv[3])
    out_path = pathlib.Path(sys.argv[4])

    nids = parse_psplibdoc(psplibdoc_dir)
    parse_pspsdk_stubs(pspsdk_dir, nids)
    for lib, nid, name in SYSLIB_NIDS:
        nids[(lib, nid)] = name

    # Group by library name and serialize compact binary blob for zlib compression:
    # Format:
    #   u32 num_libs
    #   repeat num_libs:
    #     u8 lib_len, bytes lib_name, u16 num_entries
    #     repeat num_entries (sorted by nid ascending):
    #       u32 nid, u8 name_len, bytes name
    by_lib: dict[str, list[tuple[int, str]]] = {}
    core_func_names: set[str] = set()
    all_func_names: set[str] = set()
    for (lib, nid), name in nids.items():
        if is_placeholder_name(name, lib, nid):
            continue
        by_lib.setdefault(lib, []).append((nid, name))
        all_func_names.add(name)
        if lib in CORE_LIBS:
            core_func_names.add(name)

    blob = bytearray()
    libs_sorted = sorted(by_lib.items(), key=lambda kv: kv[0])
    blob += struct.pack("<I", len(libs_sorted))
    total_nids = 0
    for lib, items in libs_sorted:
        lib_b = lib.encode("utf-8")[:255]
        items_sorted = sorted(items, key=lambda kv: kv[0])
        blob += struct.pack("<BH", len(lib_b), len(items_sorted))
        blob += lib_b
        for nid, name in items_sorted:
            name_b = name.encode("utf-8")[:255]
            blob += struct.pack("<IB", nid, len(name_b))
            blob += name_b
            total_nids += 1

    compressed = zlib.compress(bytes(blob), 9)

    # Collect clean prototypes from pspsdk and uofw (preferring pspsdk first, then uofw).
    protos = collect_prototypes([pspsdk_dir / "src", uofw_dir / "include"], all_func_names)

    # Ensure critical syslib & noreturn prototypes are always present.
    protos.setdefault("module_start", "SceResult module_start(SceSize args, void *argp)")
    protos.setdefault("module_stop", "SceResult module_stop(SceSize args, void *argp)")
    protos.setdefault("module_bootstart", "SceResult module_bootstart(SceSize args, void *argp)")
    protos.setdefault("module_reboot_before", "SceResult module_reboot_before(SceSize args, void *argp)")
    protos["sceKernelExitThread"] = "void sceKernelExitThread(int32_t status)"
    protos["sceKernelExitDeleteThread"] = "void sceKernelExitDeleteThread(int32_t status)"
    protos["sceKernelExitGame"] = "void sceKernelExitGame(void)"
    protos["sceKernelSelfStopUnloadModule"] = (
        "void sceKernelSelfStopUnloadModule(int32_t unknown, SceSize argsize, void *argp)"
    )

    lines = [
        "// Auto-generated by tools/gen_psp_nids.py from PSPLibDoc, pspsdk, and uofw.",
        f"// Libraries: {len(libs_sorted)}, Named NIDs: {total_nids}, Prototypes: {len(protos)}",
        f"// Uncompressed NID table: {len(blob)} bytes, zlib compressed: {len(compressed)} bytes",
        f"static constexpr uint32_t kPspNidBlobUncompressedSize = {len(blob)}u;",
        "static const uint8_t kPspNidBlobCompressed[] = {",
    ]
    for i in range(0, len(compressed), 16):
        chunk = ", ".join(f"0x{b:02x}" for b in compressed[i : i + 16])
        lines.append(f"    {chunk},")
    lines.append("};")
    lines.append("")
    lines.append("static const PspProtoEntry kPspProtos[] = {")
    for name in sorted(protos):
        nr = "true" if name in NORETURN_FUNCS else "false"
        lines.append(f'    {{"{c_escape(name)}", "{c_escape(protos[name])}", {nr}}},')
    lines.append("};")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"Wrote {total_nids} PSP NIDs across {len(libs_sorted)} libs "
        f"({len(compressed)} bytes zlib) + {len(protos)} prototypes to {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
