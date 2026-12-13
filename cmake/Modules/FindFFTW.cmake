# Find double-precision FFTW (fftw3).
#
# Imported target:
#   FFTW::fftw3
#
# Result variables:
#   FFTW_FOUND, FFTW_INCLUDE_DIR, FFTW_LIBRARY, FFTW_INCLUDES, FFTW_LIBRARIES
#
# Hints:
#   FFTW_ROOT, ENV{FFTWDIR}, FFTW_USE_STATIC_LIBS

if(NOT FFTW_ROOT AND DEFINED ENV{FFTWDIR} AND NOT "$ENV{FFTWDIR}" STREQUAL "")
    set(FFTW_ROOT "$ENV{FFTWDIR}")
endif()

if(NOT FFTW_ROOT)
    find_package(PkgConfig QUIET)
    if(PKG_CONFIG_FOUND)
        pkg_check_modules(PC_FFTW QUIET fftw3)
    endif()
endif()

set(_fftw_orig_suffixes ${CMAKE_FIND_LIBRARY_SUFFIXES})
if(FFTW_USE_STATIC_LIBS)
    set(CMAKE_FIND_LIBRARY_SUFFIXES ${CMAKE_STATIC_LIBRARY_SUFFIX})
endif()

find_path(FFTW_INCLUDE_DIR
    NAMES fftw3.h
    HINTS ${PC_FFTW_INCLUDE_DIRS}
    PATH_SUFFIXES include
)

find_library(FFTW_LIBRARY
    NAMES fftw3
    HINTS ${PC_FFTW_LIBRARY_DIRS}
    PATH_SUFFIXES lib lib64
)

set(CMAKE_FIND_LIBRARY_SUFFIXES ${_fftw_orig_suffixes})
unset(_fftw_orig_suffixes)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(FFTW
    REQUIRED_VARS FFTW_LIBRARY FFTW_INCLUDE_DIR
)

if(FFTW_FOUND)
    set(FFTW_INCLUDES "${FFTW_INCLUDE_DIR}")
    set(FFTW_LIBRARIES "${FFTW_LIBRARY}")
    if(NOT TARGET FFTW::fftw3)
        add_library(FFTW::fftw3 UNKNOWN IMPORTED)
        set_target_properties(FFTW::fftw3 PROPERTIES
            IMPORTED_LOCATION "${FFTW_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${FFTW_INCLUDE_DIR}"
        )
    endif()
endif()

mark_as_advanced(FFTW_INCLUDE_DIR FFTW_LIBRARY)
