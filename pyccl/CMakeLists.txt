find_package(SWIG 4.0 REQUIRED)
include(UseSWIG)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module NumPy)

set_source_files_properties(ccl.i PROPERTIES
    USE_TARGET_INCLUDE_DIRECTORIES TRUE
    USE_SWIG_DEPENDENCIES TRUE
)

swig_add_library(ccllib
    TYPE MODULE
    LANGUAGE python
    OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}"
    SOURCES ccl.i
)

set_target_properties(ccllib PROPERTIES
    C_STANDARD 99
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS ON
)

# Link Python3 targets before objlib so virtualenv Python/NumPy headers
# take precedence over Conda or system include directories.
target_link_libraries(ccllib PRIVATE
    Python3::Module
    Python3::NumPy
    objlib
    ccl_compile_settings
)

# SWIG >= 4.4 triggers an int-conversion error in NumPy's import_array() on
# GCC 14+ and Clang.
check_c_compiler_flag(-Wno-error=int-conversion CCL_HAS_WNO_ERROR_INT_CONVERSION)
if(CCL_HAS_WNO_ERROR_INT_CONVERSION)
    target_compile_options(ccllib PRIVATE -Wno-error=int-conversion)
endif()

ccl_enable_macos_dsym(ccllib)
