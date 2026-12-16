cmake_minimum_required(VERSION 3.22...3.31)

set(_ccl_version_file "${CMAKE_CURRENT_SOURCE_DIR}/VERSION")
if(NOT EXISTS "${_ccl_version_file}")
    message(FATAL_ERROR "Missing VERSION file at '${_ccl_version_file}'")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_ccl_version_file}")
file(READ "${_ccl_version_file}" CCL_VERSION)
string(STRIP "${CCL_VERSION}" CCL_VERSION)
if(NOT CCL_VERSION MATCHES "^(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)$" OR CCL_VERSION STREQUAL "0.0.0")
    message(FATAL_ERROR "VERSION file must contain a strict X.Y.Z release version (no leading zeros, not 0.0.0); got '${CCL_VERSION}'")
endif()
unset(_ccl_version_file)

project(ccl
    VERSION ${CCL_VERSION}
    DESCRIPTION "DESC Core Cosmology Library: cosmology routines with validated numerical accuracy"
    LANGUAGES C
)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    message(STATUS "No build type selected, default to Release")
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Release" "RelWithDebInfo" "Debug" "MinSizeRel")
endif()
message(STATUS "CMAKE_BUILD_TYPE: ${CMAKE_BUILD_TYPE}")

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake/Modules")
include(GNUInstallDirs)
include(CheckCCompilerFlag)
include(CheckLinkerFlag)
if(PROJECT_IS_TOP_LEVEL)
    include(CTest)
endif()

option(CCL_BUILD_PYTHON "Build the pyccl Python wrapper" OFF)
option(CCL_DOWNLOAD_DEPS "Download and build missing GSL or FFTW from source" OFF)
option(FORCE_OPENMP "Forcibly use OpenMP" OFF)

# Defines list of CCL src files
set(CCL_SRC
    src/ccl_background.c
    src/ccl_core.c
    src/ccl_error.c
    src/ccl_bbks.c
    src/ccl_f1d.c
    src/ccl_f2d.c
    src/ccl_f3d.c
    src/ccl_power.c
    src/ccl_eh.c
    src/ccl_musigma.c
    src/ccl_utils.c
    src/ccl_cls.c
    src/ccl_massfunc.c
    src/ccl_neutrinos.c
    src/ccl_correlation.c
    src/ccl_halofit.c
    src/ccl_tracers.c
    src/ccl_mass_conversion.c
    src/ccl_fftlog.c
)

# Defines list of CCL C test src files
# ! Add new tests of the C code to this list
set(TEST_SRC
    # test core code first
    benchmarks/ccl_test.c
    benchmarks/ccl_test_utils.c
    benchmarks/ccl_test_f2d.c
    benchmarks/ccl_test_f3d.c
    benchmarks/ccl_test_cls.c
)

# Extra distribution files installed to share/ccl
set(EXTRA_DIST README.md LICENSE LICENSE_COSMICEMU)

# Prefer packages and runtime libraries from an active conda environment.
# Under conda-build / rattler-build, CONDA_PREFIX can point to BUILD_PREFIX
# during cross-compilation; use the target host PREFIX instead.
set(_ccl_conda_prefix "")
if("$ENV{CONDA_BUILD}" STREQUAL "1")
    if(DEFINED ENV{PREFIX} AND NOT "$ENV{PREFIX}" STREQUAL "")
        set(_ccl_conda_prefix "$ENV{PREFIX}")
    endif()
elseif(DEFINED ENV{CONDA_PREFIX} AND NOT "$ENV{CONDA_PREFIX}" STREQUAL "")
    set(_ccl_conda_prefix "$ENV{CONDA_PREFIX}")
endif()
if(NOT "${_ccl_conda_prefix}" STREQUAL "")
    if(NOT "${_ccl_conda_prefix}" IN_LIST CMAKE_PREFIX_PATH)
        list(APPEND CMAKE_PREFIX_PATH "${_ccl_conda_prefix}")
    endif()
    if(NOT "${_ccl_conda_prefix}/lib" IN_LIST CMAKE_BUILD_RPATH)
        list(APPEND CMAKE_BUILD_RPATH "${_ccl_conda_prefix}/lib")
    endif()
endif()
unset(_ccl_conda_prefix)
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

# Find system dependencies or download and build them when CCL_DOWNLOAD_DEPS=ON
include(BuildFFTW)
include(BuildGSL)

if(CMAKE_C_COMPILER_ID STREQUAL "AppleClang" AND CMAKE_C_COMPILER_VERSION VERSION_LESS 13 AND NOT FORCE_OPENMP)
    # Apple Clang 12 (and below) have issues with OpenMP and CMake, so skip probing unless forced.
elseif(FORCE_OPENMP)
    find_package(OpenMP REQUIRED COMPONENTS C)
else()
    find_package(OpenMP COMPONENTS C)
endif()

#
# Main CCL library
#

check_c_compiler_flag(-fno-common CCL_HAS_FNO_COMMON)
check_c_compiler_flag(-fno-omit-frame-pointer CCL_HAS_FNO_OMIT_FP)
check_c_compiler_flag(-mno-omit-leaf-frame-pointer CCL_HAS_MNO_OMIT_LEAF_FP)
if(UNIX AND NOT APPLE)
    check_linker_flag(C "-Wl,--build-id=sha1" CCL_HAS_BUILD_ID)
endif()

add_library(ccl_compile_settings INTERFACE)
target_compile_options(ccl_compile_settings INTERFACE
    $<$<BOOL:${CCL_HAS_FNO_COMMON}>:-fno-common>
    $<$<CONFIG:Release,RelWithDebInfo>:-O3>
    $<$<CONFIG:RelWithDebInfo,Debug>:-g>
    $<$<AND:$<CONFIG:RelWithDebInfo,Debug>,$<BOOL:${CCL_HAS_FNO_OMIT_FP}>>:-fno-omit-frame-pointer>
    $<$<AND:$<CONFIG:RelWithDebInfo>,$<BOOL:${CCL_HAS_MNO_OMIT_LEAF_FP}>>:-mno-omit-leaf-frame-pointer>
    $<$<CONFIG:Debug>:-O0>
    $<$<CONFIG:Debug>:-U_FORTIFY_SOURCE>
)
target_compile_definitions(ccl_compile_settings INTERFACE
    $<$<CONFIG:Release,RelWithDebInfo>:NDEBUG>
)
if(UNIX AND NOT APPLE AND CCL_HAS_BUILD_ID)
    target_link_options(ccl_compile_settings INTERFACE
        $<$<CONFIG:RelWithDebInfo,Debug>:-Wl,--build-id=sha1>
    )
endif()

if(APPLE)
    find_program(CCL_DSYMUTIL dsymutil)
endif()

function(ccl_enable_macos_dsym target_name)
    if(APPLE AND CCL_DSYMUTIL)
        add_custom_command(TARGET ${target_name} POST_BUILD
            COMMAND "$<IF:$<CONFIG:Debug,RelWithDebInfo>,${CCL_DSYMUTIL},${CMAKE_COMMAND}>"
                    "$<IF:$<CONFIG:Debug,RelWithDebInfo>,$<TARGET_FILE:${target_name}>,-E>"
                    "$<$<NOT:$<CONFIG:Debug,RelWithDebInfo>>:true>"
            VERBATIM)
    endif()
endfunction()

add_library(objlib OBJECT ${CCL_SRC})
set_target_properties(objlib PROPERTIES
    C_STANDARD 99
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS ON
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(objlib PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(objlib
    PRIVATE
        ccl_compile_settings
    PUBLIC
        GSL::gsl
        FFTW::fftw3
        m
        $<$<BOOL:${OpenMP_C_FOUND}>:OpenMP::OpenMP_C>
)
if(TARGET GSL)
    add_dependencies(objlib GSL)
endif()
if(TARGET FFTW)
    add_dependencies(objlib FFTW)
endif()

add_library(ccl SHARED)
add_library(ccl::ccl ALIAS ccl)
target_link_libraries(ccl PUBLIC objlib PRIVATE ccl_compile_settings)
set_target_properties(ccl PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
)
ccl_enable_macos_dsym(ccl)

# C unit test suite
if(PROJECT_IS_TOP_LEVEL AND BUILD_TESTING)
    add_executable(check_ccl ${TEST_SRC})
    set_target_properties(check_ccl PROPERTIES
        C_STANDARD 99
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS ON
    )
    if(APPLE)
        # Prevent per-function/section splitting for the test target so the .ctest entries are kept
        target_compile_options(check_ccl PRIVATE -fno-function-sections)
    else()
        check_linker_flag(C "-Wl,--no-gc-sections" CCL_HAS_NO_GC_SECTIONS)
        if(CCL_HAS_NO_GC_SECTIONS)
            target_link_options(check_ccl PRIVATE "-Wl,--no-gc-sections")
        endif()
    endif()
    if(UNIX AND NOT APPLE)
        set_target_properties(check_ccl PROPERTIES ENABLE_EXPORTS ON)
    endif()
    target_link_libraries(check_ccl PRIVATE ccl ccl_compile_settings)
    ccl_enable_macos_dsym(check_ccl)
    add_test(NAME check_ccl COMMAND check_ccl WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
endif()

# pkg-config file for CCL
set(PKG_CONFIG_LIBDIR "${CMAKE_INSTALL_FULL_LIBDIR}")
set(PKG_CONFIG_INCLUDEDIR "${CMAKE_INSTALL_FULL_INCLUDEDIR}")
set(PKG_CONFIG_REQUIRES "gsl >= 2.1")
set(PKG_CONFIG_REQUIRES_PRIVATE "fftw3")
set(PKG_CONFIG_LIBS "-L\${libdir} -lccl -lm")
set(PKG_CONFIG_CFLAGS "-I\${includedir}")
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/pkg-config.cmakein"
    "${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}.pc"
    @ONLY
)

# Install rules
install(
    TARGETS ccl
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
)
install(
    DIRECTORY include/
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    FILES_MATCHING PATTERN "*.h"
)
install(FILES ${EXTRA_DIST} DESTINATION "${CMAKE_INSTALL_DATADIR}/ccl")
install(
    FILES "${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}.pc"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
)

# Uninstall target
if(PROJECT_IS_TOP_LEVEL AND NOT TARGET uninstall)
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/cmake_uninstall.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/cmake_uninstall.cmake"
        @ONLY
    )
    add_custom_target(uninstall
        COMMAND "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_BINARY_DIR}/cmake_uninstall.cmake"
    )
endif()

# Optional Python wrapper
if(CCL_BUILD_PYTHON)
    add_subdirectory(pyccl)
endif()
