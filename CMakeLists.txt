cmake_minimum_required(VERSION 3.20)
project(binja_ps2psp_platform VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

option(PS2PSP_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

find_path(BN_API_PATH NAMES binaryninjaapi.h HINTS "$ENV{BN_API_PATH}" REQUIRED)
find_package(ZLIB REQUIRED)

set(HEADLESS ON CACHE BOOL "Build without Binary Ninja UI support")
add_subdirectory("${BN_API_PATH}" "${CMAKE_BINARY_DIR}/api" EXCLUDE_FROM_ALL)
get_target_property(_bn_api_incs binaryninjaapi INTERFACE_INCLUDE_DIRECTORIES)
if(_bn_api_incs)
  set_target_properties(binaryninjaapi PROPERTIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_bn_api_incs}")
endif()

add_library(ps2psp_compile_opts INTERFACE)
if(MSVC)
  target_compile_options(ps2psp_compile_opts INTERFACE /W4 /WX)
else()
  target_compile_options(ps2psp_compile_opts INTERFACE -Wall -Wextra -Werror)
endif()

if(PS2PSP_SANITIZE)
  if(MSVC)
    target_compile_options(ps2psp_compile_opts INTERFACE /fsanitize=address)
  else()
    target_compile_options(ps2psp_compile_opts INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(ps2psp_compile_opts INTERFACE -fsanitize=address,undefined)
  endif()
  foreach(_asan_dep IN ITEMS binaryninjaapi binaryninjabase fmt)
    if(TARGET "${_asan_dep}")
      if(MSVC)
        target_compile_options("${_asan_dep}" PRIVATE /fsanitize=address)
      else()
        target_compile_options("${_asan_dep}" PRIVATE -fsanitize=address -fno-omit-frame-pointer)
      endif()
    endif()
  endforeach()
endif()

add_library(ps2psp_backend STATIC
  src/mips/mips_decode.cpp
  src/mips/mips_disasm.cpp
  src/mips/mips_lift.cpp
  src/mips/mips_r5900_cop.cpp
  src/mips/vfpu_decode.cpp
  src/mips/vfpu_prefix.cpp
  src/mips/vfpu_lift.cpp
  src/mips/mips_arch.cpp
  src/vu/vu_decode.cpp
  src/vu/vu_disasm.cpp
  src/vu/vu_lift.cpp
  src/vu/vu_arch.cpp
  src/data/ps2_ee_syscalls.cpp
  src/data/ps2_iop_ordinals.cpp
  src/data/psp_nids.cpp
  src/data/mmio_tables.cpp
  src/abi/ps2_cc.cpp
  src/abi/psp_cc.cpp
  src/platform/platform_common.cpp
  src/platform/ps2_ee.cpp
  src/platform/ps2_iop.cpp
  src/platform/ps2_vu.cpp
  src/platform/psp.cpp
  src/loader/elf_common.cpp
  src/loader/ps2_ee_view.cpp
  src/loader/ps2_iop_view.cpp
  src/loader/ps2_vu_view.cpp
  src/loader/psp_view.cpp
  src/loader/elf_recognizer.cpp
  src/analysis/mips_switches.cpp
  src/analysis/workflows.cpp
  src/render/hlil_type_match.cpp
  src/render/psp_renderers.cpp
  src/render/ps2_renderers.cpp
)
target_include_directories(ps2psp_backend PUBLIC src)
target_link_libraries(ps2psp_backend PUBLIC binaryninjaapi ZLIB::ZLIB PRIVATE ps2psp_compile_opts)
set_target_properties(ps2psp_backend PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)

add_library(binja_ps2psp_platform SHARED src/plugin.cpp)
target_link_libraries(binja_ps2psp_platform PRIVATE ps2psp_backend ps2psp_compile_opts)
set_target_properties(binja_ps2psp_platform PROPERTIES
  PREFIX ""
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)
bn_install_plugin(binja_ps2psp_platform)

include(CTest)
if(BUILD_TESTING)
  add_executable(ps2psp_platform_test
    test/test_main.cpp
    test/test_mips_decode_lift.cpp
    test/test_vu_vliw.cpp
    test/test_vfpu_context.cpp
    test/test_abi_syscalls.cpp
    test/test_loaders.cpp
    test/test_renderers.cpp
    test/test_persistence.cpp
    src/plugin.cpp
  )
  target_include_directories(ps2psp_platform_test PRIVATE test)
  target_link_libraries(ps2psp_platform_test PRIVATE ps2psp_backend ps2psp_compile_opts)
  set_target_properties(ps2psp_platform_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test"
  )
  get_filename_component(bn_runtime_dir "${CORE_LIBRARY}" DIRECTORY)
  add_test(NAME ps2psp_platform COMMAND ps2psp_platform_test "${bn_runtime_dir}/plugins")
endif()

find_program(CLANG_FORMAT NAMES clang-format clang-format-23 clang-format-22 clang-format-21)
if(CLANG_FORMAT)
  file(GLOB_RECURSE format_sources CONFIGURE_DEPENDS src/*.cpp src/*.hpp test/*.cpp test/*.hpp)
  add_custom_target(binja_ps2psp_platform-format
    COMMAND "${CLANG_FORMAT}" -i ${format_sources}
    VERBATIM
  )
endif()
