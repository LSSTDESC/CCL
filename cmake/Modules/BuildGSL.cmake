if(NOT CCL_DOWNLOAD_DEPS)
    find_package(GSL 2.1 REQUIRED)
    return()
endif()

find_package(GSL 2.1 QUIET)
if(GSL_FOUND)
    return()
endif()

include(ExternalProject)

set(GSLVersion 2.4)
set(GSLSHA256 4d46d07b946e7b31c19bbf33dda6204d7bedc2f5462a1bae1d4013426cd1ce9b)

if(CMAKE_GENERATOR MATCHES "Makefiles")
    set(_ccl_make_program "${CMAKE_MAKE_PROGRAM}")
else()
    find_program(_ccl_make_program NAMES gmake make REQUIRED)
endif()

set(_ccl_extern_dir "${PROJECT_BINARY_DIR}/extern")
set(_ccl_gsl_lib "${_ccl_extern_dir}/lib/libgsl.a")
set(_ccl_gslcblas_lib "${_ccl_extern_dir}/lib/libgslcblas.a")

message(STATUS "GSL not found; downloading and building GSL ${GSLVersion} from source")
ExternalProject_Add(GSL
    PREFIX "${PROJECT_BINARY_DIR}/GSL"
    URL
        "https://ftpmirror.gnu.org/gnu/gsl/gsl-${GSLVersion}.tar.gz"
        "https://ftp.gnu.org/gnu/gsl/gsl-${GSLVersion}.tar.gz"
    URL_HASH "SHA256=${GSLSHA256}"
    DOWNLOAD_NO_PROGRESS 1
    CONFIGURE_COMMAND ./configure
        "--prefix=${_ccl_extern_dir}"
        --enable-shared=no
        --with-pic=yes
    BUILD_COMMAND "${_ccl_make_program}"
    INSTALL_COMMAND "${_ccl_make_program}" install
    BUILD_IN_SOURCE 1
    BUILD_BYPRODUCTS "${_ccl_gsl_lib}" "${_ccl_gslcblas_lib}"
)

file(MAKE_DIRECTORY "${_ccl_extern_dir}/include")

if(NOT TARGET GSL::gslcblas)
    add_library(GSL::gslcblas STATIC IMPORTED)
    set_target_properties(GSL::gslcblas PROPERTIES
        IMPORTED_LOCATION "${_ccl_gslcblas_lib}"
        INTERFACE_INCLUDE_DIRECTORIES "${_ccl_extern_dir}/include"
    )
    add_dependencies(GSL::gslcblas GSL)
endif()

if(NOT TARGET GSL::gsl)
    add_library(GSL::gsl STATIC IMPORTED)
    set_target_properties(GSL::gsl PROPERTIES
        IMPORTED_LOCATION "${_ccl_gsl_lib}"
        INTERFACE_INCLUDE_DIRECTORIES "${_ccl_extern_dir}/include"
        INTERFACE_LINK_LIBRARIES "GSL::gslcblas;m"
    )
    add_dependencies(GSL::gsl GSL)
endif()
