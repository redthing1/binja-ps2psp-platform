#!/usr/bin/env python3
"""Generate src/data/ps2_ee_syscalls_data.inc from ps2sdk EE kernel headers.

Usage:
    python3 tools/gen_ps2_syscalls.py <path/to/ps2sdk> src/data/ps2_ee_syscalls_data.inc
"""
from __future__ import annotations

import pathlib
import re
import sys

NORETURN_SYSCALLS = {
    "KExit",
    "Exit",
    "_LoadExecPS2",
    "LoadExecPS2",
    "_ExecPS2",
    "ExecPS2",
    "ExitThread",
    "ExitDeleteThread",
    "ExecOSD",
}

# Fallback PCSX2/BIOS ROM slots not always listed with prototypes in kernel.h
EXTRA_SLOTS: dict[int, tuple[str, str]] = {
    0x00: ("RFU000_FullReset", "void RFU000_FullReset(void)"),
    0x03: ("RFU003", "void RFU003(void)"),
    0x65: ("RFU101", "int RFU101(void)"),
    0x78: ("SetGsHParam", "void SetGsHParam(void *p)"),
    0x79: ("SetGsVParam", "void SetGsVParam(void *p)"),
    0x7A: ("GetGsHParam", "void *GetGsHParam(void)"),
    0x7B: ("GetGsVParam", "void *GetGsVParam(void)"),
}

# Curated clean C prototypes for the core PS2 EE BIOS syscalls (supplementing header parsing).
CURATED_PROTOS: dict[str, str] = {
    "ResetEE": "void ResetEE(uint32_t init_bitfield)",
    "SetGsCrt": "void SetGsCrt(int16_t interlace, int16_t pal_ntsc, int16_t field)",
    "KExit": "void KExit(int32_t status)",
    "Exit": "void Exit(int32_t status)",
    "_LoadExecPS2": "void _LoadExecPS2(const char *filename, int32_t argc, char **argv)",
    "LoadExecPS2": "void LoadExecPS2(const char *filename, int32_t argc, char **argv)",
    "_ExecPS2": "void _ExecPS2(void *entry, void *gp, int32_t argc, char **argv)",
    "ExecPS2": "void ExecPS2(void *entry, void *gp, int32_t argc, char **argv)",
    "ExecOSD": "void ExecOSD(int32_t argc, char **argv)",
    "AddIntcHandler": "int32_t AddIntcHandler(int32_t cause, int32_t (*handler)(int32_t), int32_t next)",
    "AddIntcHandler2": "int32_t AddIntcHandler2(int32_t cause, int32_t (*handler)(int32_t, void *, void *), int32_t next, void *arg)",
    "RemoveIntcHandler": "int32_t RemoveIntcHandler(int32_t cause, int32_t handler_id)",
    "AddDmacHandler": "int32_t AddDmacHandler(int32_t channel, int32_t (*handler)(int32_t), int32_t next)",
    "AddDmacHandler2": "int32_t AddDmacHandler2(int32_t channel, int32_t (*handler)(int32_t, void *, void *), int32_t next, void *arg)",
    "RemoveDmacHandler": "int32_t RemoveDmacHandler(int32_t channel, int32_t handler_id)",
    "_EnableIntc": "int32_t _EnableIntc(int32_t cause)",
    "_DisableIntc": "int32_t _DisableIntc(int32_t cause)",
    "_EnableDmac": "int32_t _EnableDmac(int32_t channel)",
    "_DisableDmac": "int32_t _DisableDmac(int32_t channel)",
    "SetAlarm": "int32_t SetAlarm(uint16_t time, void (*callback)(int32_t, uint16_t, void *), void *common)",
    "ReleaseAlarm": "int32_t ReleaseAlarm(int32_t alarm_id)",
    "_iEnableIntc": "int32_t _iEnableIntc(int32_t cause)",
    "_iDisableIntc": "int32_t _iDisableIntc(int32_t cause)",
    "_iEnableDmac": "int32_t _iEnableDmac(int32_t channel)",
    "_iDisableDmac": "int32_t _iDisableDmac(int32_t channel)",
    "iSetAlarm": "int32_t iSetAlarm(uint16_t time, void (*callback)(int32_t, uint16_t, void *), void *common)",
    "iReleaseAlarm": "int32_t iReleaseAlarm(int32_t alarm_id)",
    "CreateThread": "int32_t CreateThread(ee_thread_t *thread)",
    "DeleteThread": "int32_t DeleteThread(int32_t thread_id)",
    "StartThread": "int32_t StartThread(int32_t thread_id, void *args)",
    "ExitThread": "void ExitThread(void)",
    "ExitDeleteThread": "void ExitDeleteThread(void)",
    "TerminateThread": "int32_t TerminateThread(int32_t thread_id)",
    "iTerminateThread": "int32_t iTerminateThread(int32_t thread_id)",
    "ChangeThreadPriority": "int32_t ChangeThreadPriority(int32_t thread_id, int32_t priority)",
    "iChangeThreadPriority": "int32_t iChangeThreadPriority(int32_t thread_id, int32_t priority)",
    "RotateThreadReadyQueue": "int32_t RotateThreadReadyQueue(int32_t priority)",
    "iRotateThreadReadyQueue": "int32_t iRotateThreadReadyQueue(int32_t priority)",
    "ReleaseWaitThread": "int32_t ReleaseWaitThread(int32_t thread_id)",
    "iReleaseWaitThread": "int32_t iReleaseWaitThread(int32_t thread_id)",
    "GetThreadId": "int32_t GetThreadId(void)",
    "ReferThreadStatus": "int32_t ReferThreadStatus(int32_t thread_id, ee_thread_status_t *info)",
    "iReferThreadStatus": "int32_t iReferThreadStatus(int32_t thread_id, ee_thread_status_t *info)",
    "SleepThread": "int32_t SleepThread(void)",
    "WakeupThread": "int32_t WakeupThread(int32_t thread_id)",
    "iWakeupThread": "int32_t iWakeupThread(int32_t thread_id)",
    "CancelWakeupThread": "int32_t CancelWakeupThread(int32_t thread_id)",
    "iCancelWakeupThread": "int32_t iCancelWakeupThread(int32_t thread_id)",
    "SuspendThread": "int32_t SuspendThread(int32_t thread_id)",
    "iSuspendThread": "int32_t iSuspendThread(int32_t thread_id)",
    "ResumeThread": "int32_t ResumeThread(int32_t thread_id)",
    "iResumeThread": "int32_t iResumeThread(int32_t thread_id)",
    "SetupThread": "void *SetupThread(void *gp, void *stack, int32_t stack_size, void *args, void *root_func)",
    "SetupHeap": "void SetupHeap(void *heap_start, int32_t heap_size)",
    "EndOfHeap": "void *EndOfHeap(void)",
    "CreateSema": "int32_t CreateSema(ee_sema_t *sema)",
    "DeleteSema": "int32_t DeleteSema(int32_t sema_id)",
    "SignalSema": "int32_t SignalSema(int32_t sema_id)",
    "iSignalSema": "int32_t iSignalSema(int32_t sema_id)",
    "WaitSema": "int32_t WaitSema(int32_t sema_id)",
    "PollSema": "int32_t PollSema(int32_t sema_id)",
    "iPollSema": "int32_t iPollSema(int32_t sema_id)",
    "ReferSemaStatus": "int32_t ReferSemaStatus(int32_t sema_id, ee_sema_t *sema)",
    "iReferSemaStatus": "int32_t iReferSemaStatus(int32_t sema_id, ee_sema_t *sema)",
    "SetOsdConfigParam": "void SetOsdConfigParam(void *addr)",
    "GetOsdConfigParam": "void GetOsdConfigParam(void *addr)",
    "GetGsHParam": "void *GetGsHParam(void)",
    "GetGsVParam": "void *GetGsVParam(void)",
    "SetGsHParam": "void SetGsHParam(void *p)",
    "SetGsVParam": "void SetGsVParam(void *p)",
    "FlushCache": "void FlushCache(int32_t mode)",
    "iFlushCache": "void iFlushCache(int32_t mode)",
    "GsGetIMR": "uint64_t GsGetIMR(void)",
    "iGsGetIMR": "uint64_t iGsGetIMR(void)",
    "GsPutIMR": "uint64_t GsPutIMR(uint64_t imr)",
    "iGsPutIMR": "uint64_t iGsPutIMR(uint64_t imr)",
    "SetVSyncFlag": "void SetVSyncFlag(volatile int32_t *ptr1, volatile uint64_t *ptr2)",
    "SetSyscall": "void SetSyscall(int32_t num, void *handler)",
    "SifDmaStat": "int32_t SifDmaStat(uint32_t id)",
    "iSifDmaStat": "int32_t iSifDmaStat(uint32_t id)",
    "SifSetDma": "uint32_t SifSetDma(SifDmaTransfer_t *sdd, int32_t len)",
    "iSifSetDma": "uint32_t iSifSetDma(SifDmaTransfer_t *sdd, int32_t len)",
    "SifSetDChain": "void SifSetDChain(void)",
    "iSifSetDChain": "void iSifSetDChain(void)",
    "SifSetReg": "int32_t SifSetReg(uint32_t reg_num, int32_t reg_val)",
    "SifGetReg": "int32_t SifGetReg(uint32_t reg_num)",
    "Deci2Call": "int32_t Deci2Call(int32_t func, uint32_t *param)",
    "MachineType": "int32_t MachineType(void)",
    "GetMemorySize": "int32_t GetMemorySize(void)",
    "EnableIntcHandler": "int32_t EnableIntcHandler(int32_t cause)",
    "DisableIntcHandler": "int32_t DisableIntcHandler(int32_t cause)",
    "EnableDmacHandler": "int32_t EnableDmacHandler(int32_t channel)",
    "DisableDmacHandler": "int32_t DisableDmacHandler(int32_t channel)",
    "SifStopDma": "void SifStopDma(void)",
}


def parse_syscallnr(path: pathlib.Path) -> list[tuple[int, str]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    raw_defs: dict[str, str] = {}
    ordered: list[tuple[str, str]] = []
    for m in re.finditer(r"^\s*#define\s+__NR_([A-Za-z0-9_]+)\s+([^\r\n/]+)", text, re.M):
        name = m.group(1)
        expr = m.group(2).strip()
        raw_defs[name] = expr
        ordered.append((name, expr))

    def eval_expr(expr: str, depth: int = 0) -> int | None:
        if depth > 8:
            return None
        expr = expr.strip()
        if expr.startswith("(") and expr.endswith(")"):
            expr = expr[1:-1].strip()
        neg = False
        if expr.startswith("-"):
            neg = True
            expr = expr[1:].strip()
        if expr.startswith("__NR_"):
            ref = raw_defs.get(expr[5:])
            if ref is None:
                return None
            v = eval_expr(ref, depth + 1)
            return -v if (v is not None and neg) else v
        try:
            v = int(expr, 0)
            return -v if neg else v
        except ValueError:
            return None

    # Deduplicate by signed number: keep first canonical name for each ID.
    by_num: dict[int, str] = {}
    for name, expr in ordered:
        num = eval_expr(expr)
        if num is None:
            continue
        if num not in by_num:
            by_num[num] = name
    for num, (name, _) in EXTRA_SLOTS.items():
        by_num.setdefault(num, name)
    return sorted(by_num.items(), key=lambda kv: kv[0])


def clean_proto(name: str) -> str:
    if name in CURATED_PROTOS:
        return CURATED_PROTOS[name]
    for prefix in ("_i", "isce", "sce", "i", "_"):
        if name.startswith(prefix):
            base = name[len(prefix):]
            if base in CURATED_PROTOS:
                return re.sub(r"\b" + re.escape(base) + r"\b", name, CURATED_PROTOS[base], count=1)
    for slot_name, slot_proto in EXTRA_SLOTS.values():
        if slot_name == name:
            return slot_proto
    return f"int32_t {name}(void)"


def c_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def main() -> int:
    if len(sys.argv) != 3:
        sys.stderr.write("usage: gen_ps2_syscalls.py <ps2sdk_dir> <out.inc>\n")
        return 2
    ps2sdk = pathlib.Path(sys.argv[1])
    out_path = pathlib.Path(sys.argv[2])
    nr_path = ps2sdk / "ee" / "kernel" / "include" / "syscallnr.h"
    entries = parse_syscallnr(nr_path)

    lines = [
        "// Auto-generated by tools/gen_ps2_syscalls.py from ps2sdk syscallnr.h.",
        f"// Total distinct signed PS2 EE syscalls: {len(entries)}",
        "static const Ps2EeSyscallEntry kPs2EeSyscalls[] = {",
    ]
    for num, name in entries:
        proto = clean_proto(name)
        noreturn = "true" if name in NORETURN_SYSCALLS else "false"
        lines.append(f'    {{{num}, "{c_escape(name)}", "{c_escape(proto)}", {noreturn}}},')
    lines.append("};")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(entries)} PS2 EE syscalls to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
