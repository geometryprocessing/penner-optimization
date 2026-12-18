if(TARGET SuiteSparse::SuiteSparseConfig)
  return()
endif()

if(WIN32)
  # Static SuiteSparse libraries on Windows: the executables and the Python
  # module then need no SuiteSparse DLLs next to them (the SuiteSparse::*
  # names alias the static targets when no shared ones are built).
  if(DEFINED BUILD_SHARED_LIBS)
    set(_penner_build_shared_libs ${BUILD_SHARED_LIBS})
  endif()
  set(BUILD_SHARED_LIBS OFF)
  # Without a Fortran compiler SuiteSparse assumes MSVC-style BLAS names
  # (dgemm); OpenBLAS and MKL export the Fortran ones (dgemm_).
  set(SUITESPARSE_USE_FORTRAN OFF CACHE BOOL "Compile no Fortran in SuiteSparse")
  set(SUITESPARSE_C_TO_FORTRAN "(name,NAME) name##_" CACHE STRING "C to Fortran name mangling")
endif()

include(FetchContent)
FetchContent_Declare(
    suitesparse
	SYSTEM
    GIT_REPOSITORY https://github.com/DrTimothyAldenDavis/SuiteSparse.git
	GIT_TAG v7.14.1
)
# SuiteSparse registers its own self-tests with CTest when BUILD_TESTING is on;
# keep ctest to Penner's tests
# (the normal variable hides the cache entry until it is unset)
set(BUILD_TESTING OFF)
FetchContent_MakeAvailable(suitesparse)
unset(BUILD_TESTING)

if(WIN32)
  if(DEFINED _penner_build_shared_libs)
    set(BUILD_SHARED_LIBS ${_penner_build_shared_libs})
    unset(_penner_build_shared_libs)
  else()
    unset(BUILD_SHARED_LIBS)
  endif()
endif()
