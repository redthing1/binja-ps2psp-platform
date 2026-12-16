# PS2 / PSP Platform for Binary Ninja

Native architectures, ABIs, OS platforms, loaders, analysis workflows, and HLIL/data renderers for PlayStation 2 (EE R5900, IOP R3000A, VU0/VU1) and PlayStation Portable (Allegrex + VFPU). Self-contained with zero dependency on Binary Ninja's stock `arch_mips` plugin.

| Target | Architecture | Platform(s) | Support |
| --- | --- | --- | --- |
| PS2 EE | `ps2-r5900` | `ps2-ee` | 64/128-bit R5900, MMI SIMD, COP1 `facc`, VU0 COP2 macro, EABI64 / N32, signed BIOS syscalls (positive + negative ISR), `.rodata` splitting, `.vutext` guard, DVP/VIF VU overlay inventory, `Ps2VifCode`/`Ps2DmaTag`/`Ps2GifTag` rendering. |
| PS2 IOP | `ps2-iop` | `ps2-iop` | R3000A O32, IRX (`0xFF80`/`0xFF81`) relocations including chained `R_MIPSSCE_MHI16`, `0x41E00000`/`0x41C00000` import/export tables, embedded `ps2-iop-sdk` prototypes, `IopModHeader` rendering. |
| PS2 VU | `ps2-vu` | `ps2-vu0`, `ps2-vu1` | 64-bit Upper\|Lower VLIW packets, parallel read-before-write & WAW priority, `[E]`-bit delayed halt & multi-entry discovery, `VI_BACKUP` 1-cycle stale-read hazard tracking, `MAC`/`Status`/`CLIP` flags, folded VU data memory xrefs. |
| PSP | `psp-allegrex` | `psp-allegrex` | Allegrex MIPS32 + 128-register contextual VFPU prefix folding (`vpfxs`/`vpfxt`/`vpfxd`), PRX Type A (`0x700000A0`) & Type B (`0x700000A1`) relocations, `.lib.ent`/`.lib.stub` resolution against embedded 25,015-NID database + `psp-sdk` prototypes, `SceResult`/`PspGeCmd`/`SceModuleInfo` rendering. |

MIPS architectures live in [src/mips](src/mips), the VU VLIW architecture in [src/vu](src/vu), calling conventions in [src/abi](src/abi), platforms and TypeLibraries in [src/platform](src/platform), embedded OS/NID/MMIO databases in [src/data](src/data), native loaders and ELF recognizers in [src/loader](src/loader), module workflows in [src/analysis](src/analysis), and HLIL/data renderers in [src/render](src/render), with headless tests in [test](test).

## Build and install

Requires CMake 3.20+, Ninja, zlib, a C++20 compiler, and a Binary Ninja installation with its matching `binaryninja-api` checkout (tested with Binary Ninja 6.0.10905):

```sh
git clone https://github.com/Vector35/binaryninja-api.git ../binaryninja-api
git -C ../binaryninja-api checkout 775c3b5eed8598217b20e1087afe7aa092a9b4b1
git -C ../binaryninja-api submodule update --init vendor/fmt

cmake -G Ninja -B build-release -DCMAKE_BUILD_TYPE=Release \
  -DBN_API_PATH=../binaryninja-api -DBN_INSTALL_DIR=/path/to/binaryninja
cmake --build build-release --parallel
ctest --test-dir build-release --output-on-failure
cmake --install build-release
```

Set `BN_USER_PLUGINS_DIR` at configure time to choose an install directory, or `-DPS2PSP_SANITIZE=ON` for ASan/UBSan test builds.

## Loading and container helpers

Plain PS2 EE ELFs, IOP `.irx` modules, decrypted PSP ELFs/PRXs, and `PS2VU` containers open directly in Binary Ninja (`PS2 EE`, `PS2 IOP IRX`, `PSP`, `PS2 VU`, or automatically via the `ELF` platform recognizer and finalizer). Container extraction helpers (`IOPRP*.IMG` ROMDIR, `PS2VU` overlay packing, `~SCE` header stripping) live in [binja_gameroms_plugin](https://github.com/redthing1/binja_gameroms_plugin). View metadata and the `PS2VU` header format are documented in [doc/loader-api.md](doc/loader-api.md).

## References

- [binaryninja-api](https://github.com/Vector35/binaryninja-api)
- [PCSX2](https://github.com/PCSX2/pcsx2) and [ps2sdk](https://github.com/ps2dev/ps2sdk)
- [PPSSPP](https://github.com/hrydgard/ppsspp), [pspsdk](https://github.com/pspdev/pspsdk), [uOFW](https://github.com/uofw/uofw), and [psplibdoc](https://github.com/uofw/psplibdoc)
