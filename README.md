# PS2 / PSP Platform for Binary Ninja

Native PlayStation 2 (EE, IOP, VU0/VU1) and PSP (Allegrex + VFPU) support for Binary Ninja. Self-contained, with no dependency on the stock `arch_mips` plugin.

| Target | Platform(s) | Support |
| --- | --- | --- |
| PS2 EE | `ps2-ee` | R5900 (`ps2-r5900`), MMI SIMD, COP1/COP2 VU0 macro, EABI64/N32, BIOS syscalls, VU overlay inventory, VIF/DMA/GIF rendering. |
| PS2 IOP | `ps2-iop` | R3000A (`ps2-iop`) O32, IRX relocations, import/export table resolution, and `ps2-iop-sdk` prototypes. |
| PS2 VU | `ps2-vu0`, `ps2-vu1` | 64-bit VLIW (`ps2-vu`), parallel packet semantics, `[E]`-bit multi-entry discovery, and folded VU data xrefs. |
| PSP | `psp-allegrex` | Allegrex MIPS32 + VFPU prefix folding, PRX relocations, switch recovery, NID resolution, `psp-sdk` prototypes, and `SceResult`/GE rendering. |

Sources live under [src](src), with headless tests in [test](test).

## Build and install

Requires CMake 3.20+, Ninja, zlib, a C++20 compiler, and Binary Ninja with its matching `binaryninja-api` checkout (tested with 6.0.10905):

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

## Loading

PS2 EE ELFs, IOP `.irx` modules, and decrypted PSP ELFs/PRXs open directly via Binary Ninja's `ELF` view; standalone VU microcode opens via `PS2 VU`. ISO extraction and container helpers live in [binja_gameroms_plugin](https://github.com/redthing1/binja_gameroms_plugin), and view metadata / `PS2VU` details are in [doc/loader-api.md](doc/loader-api.md).

## References

- [binaryninja-api](https://github.com/Vector35/binaryninja-api)
- [PCSX2](https://github.com/PCSX2/pcsx2) and [ps2sdk](https://github.com/ps2dev/ps2sdk)
- [PPSSPP](https://github.com/hrydgard/ppsspp), [pspsdk](https://github.com/pspdev/pspsdk), [uOFW](https://github.com/uofw/uofw), and [psplibdoc](https://github.com/uofw/psplibdoc)
