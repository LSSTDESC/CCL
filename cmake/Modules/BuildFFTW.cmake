if(NOT CCL_DOWNLOAD_DEPS)
    find_package(FFTW REQUIRED)
    return()
endif()

find_package(FFTW QUIET)
if(FFTW_FOUND)
    return()
endif()

include(ExternalProject)

set(FFTWVersion 3.3.7)
set(FFTWSHA256 3b609b7feba5230e8f6dd8d245ddbefac324c5a6ae4186947670d9ac2cd25573)

if(CMAKE_GENERATOR MATCHES "Makefiles")
    set(_ccl_make_program "${CMAKE_MAKE_PROGRAM}")
else()
    find_program(_ccl_make_program NAMES gmake make REQUIRED)
endif()

set(_ccl_extern_dir "${PROJECT_BINARY_DIR}/extern")
set(_ccl_fftw_lib "${_ccl_extern_dir}/lib/libfftw3.a")

message(STATUS "FFTW not found; downloading and building FFTW ${FFTWVersion} from source")
ExternalProject_Add(FFTW
    PREFIX "${PROJECT_BINARY_DIR}/FFTW"
    URL "https://www.fftw.org/fftw-${FFTWVersion}.tar.gz"
    URL_HASH "SHA256=${FFTWSHA256}"
    DOWNLOAD_NO_PROGRESS 1
    CONFIGURE_COMMAND ./configure
        "--prefix=${_ccl_extern_dir}"
        --enable-shared=no
        --with-pic=yes
    BUILD_COMMAND "${_ccl_make_program}"
    INSTALL_COMMAND "${_ccl_make_program}" install
    BUILD_IN_SOURCE 1
    BUILD_BYPRODUCTS "${_ccl_fftw_lib}"
)

file(MAKE_DIRECTORY "${_ccl_extern_dir}/include")

if(NOT TARGET FFTW::fftw3)
    add_library(FFTW::fftw3 STATIC IMPORTED)
    set_target_properties(FFTW::fftw3 PROPERTIES
        IMPORTED_LOCATION "${_ccl_fftw_lib}"
        INTERFACE_INCLUDE_DIRECTORIES "${_ccl_extern_dir}/include"
    )
    add_dependencies(FFTW::fftw3 FFTW)
endif()
