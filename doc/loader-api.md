# Loader metadata and PS2VU container

The plugin registers an `ELF` (`EM_MIPS`, little-endian) platform recognizer and finalizer for PS2 EE ELFs, IOP `.irx` modules, and decrypted PSP ELFs/PRXs, plus the `PS2 VU` `BinaryViewType` for standalone VU0/VU1 microcode containers.

## View metadata

Loaders and external tooling read and write view metadata under the `ps2psp.*` namespace:

| Key | Type | Meaning |
| --- | --- | --- |
| `ps2psp.gp` | `uint64` | Global pointer (`_gp` / `SceModuleInfo.gp_value` / `.iopmod.gp`), seeded into `$gp` by the calling conventions for constant pointer folding. |
| `ps2psp.entry` | `uint64` | Effective entry point virtual address (after PRX/IRX rebasing). |
| `ps2psp.ee_abi` | `string` | Active PS2 EE C ABI (`"ps2-eabi64"` or `"ps2-n32"`). |
| `ps2psp.vu_overlays` | `array<map>` | Inventoried VU0/VU1 microcode overlays from `.DVP.ovlytab` or VIF `MPG` packets (`name`, `lma`, `vma`, `file_offset`, `size`, `unit`). |
| `ps2psp.vu_unit` | `uint64` | Active VU unit (`0` for VU0, `1` for VU1). |
| `ps2psp.vu_data_base` | `uint64` | VU data memory base (`0x11004000` for VU0, `0x1100C000` for VU1), seeded into `vu_data_base` for data xref folding. |
| `ps2psp.iop_module_name` | `string` | Module name from `.iopmod` / `PT_SCE_IOPMOD`. |
| `ps2psp.iop_module_version` | `uint64` | Packed 16-bit IOP module version (`(major << 8) | minor`). |
| `ps2psp.modinfo_addr` | `uint64` | Mapped virtual address of `SceModuleInfo` in a PSP view. |
| `ps2psp.module_base` | `uint64` | Mapped load base virtual address of the first loaded PSP segment. |
| `ps2psp.is_prx` | `bool` | `true` when the loaded PSP image is a relocatable `ET_SCE_PRX` module. |
| `ps2psp.psp_module_name` | `string` | Module name from `SceModuleInfo.modName`. |

## `PS2VU` container format

Standalone VU0/VU1 microprograms can be wrapped in a 32-byte little-endian header recognized by the `PS2 VU` `BinaryViewType`:

| Offset | Size | Field | Description |
| --- | --- | --- | --- |
| `0x00` | 6 | `magic` | `"PS2VU\0"` |
| `0x06` | 2 | `version` | `1` |
| `0x08` | 4 | `unit` | `0` (`ps2-vu0`) or `1` (`ps2-vu1`) |
| `0x0C` | 4 | `flags` | Reserved (`0`) |
| `0x10` | 4 | `code_vma` | 8-byte aligned micro-memory byte load address |
| `0x14` | 4 | `code_size` | Microcode byte length (non-zero multiple of 8) |
| `0x18` | 4 | `data_size` | Optional initial VU data memory bytes immediately following microcode |
| `0x1C` | 4 | `reserved` | `0` |

Microcode bytes start at file offset `0x20`, followed immediately by `data_size` bytes mapped at `0x11004000` (VU0, 4 KiB) or `0x1100C000` (VU1, 16 KiB).
