# polysolve (MIT, https://github.com/polyfem/polysolve): its mixed-integer solver,
# polysolve::mixed_integer, rounds the cross fields.
#
# Only polysolve's linear solvers and its mixed-integer solver are built. Every optional
# backend is off: SuiteSparse (CHOLMOD, UMFPACK and SPQR, whose GPL modules Penner keeps
# out of its default build), SuperLU, MKL, Pardiso, Hypre, AMGCL, Spectra, MPI and CUDA, and
# polysolve's tests. Apple's Accelerate stays at polysolve's default (on for Apple Silicon).
# Eigen, nlohmann_json and spdlog are Penner's: polysolve's recipes keep existing targets, so
# include this after eigen, json and spdlog.
#
# To build with another polysolve checkout, configure with
#   -DFETCHCONTENT_SOURCE_DIR_POLYSOLVE=/path/to/polysolve
if(TARGET polysolve::mixed_integer)
  return()
endif()

# The polysolve version Penner builds with: a commit of polyfem/polysolve
set(PENNER_POLYSOLVE_REPOSITORY "https://github.com/polyfem/polysolve.git")
set(PENNER_POLYSOLVE_TAG "29bd65043c58b108ec53d82efac34003b49277cb")

# For now, the mixed-integer solver is on a polysolve branch that is not on GitHub yet:
# build the polysolve clone next to this repository. Remove this block once the commit
# above is on polyfem/polysolve.
set(PENNER_POLYSOLVE_LOCAL_DIR "${CMAKE_CURRENT_LIST_DIR}/../../polysolve")
if(NOT FETCHCONTENT_SOURCE_DIR_POLYSOLVE AND EXISTS "${PENNER_POLYSOLVE_LOCAL_DIR}/CMakeLists.txt")
  get_filename_component(FETCHCONTENT_SOURCE_DIR_POLYSOLVE "${PENNER_POLYSOLVE_LOCAL_DIR}" ABSOLUTE)
endif()

if(FETCHCONTENT_SOURCE_DIR_POLYSOLVE)
  message(STATUS "Third-party: creating target 'polysolve::mixed_integer' from ${FETCHCONTENT_SOURCE_DIR_POLYSOLVE}")
else()
  message(STATUS "Third-party: creating target 'polysolve::mixed_integer'")
endif()

set(POLYSOLVE_WITH_MIXED_INTEGER ON CACHE BOOL "" FORCE)
foreach(backend IN ITEMS CHOLMOD UMFPACK SPQR SUPERLU MKL PARDISO HYPRE AMGCL SPECTRA MPI CUDA CUSOLVER)
  set(POLYSOLVE_WITH_${backend} OFF CACHE BOOL "polysolve: ${backend} (off in Penner)" FORCE)
endforeach()
set(POLYSOLVE_WITH_TESTS OFF CACHE BOOL "" FORCE)

include(FetchContent)
FetchContent_Declare(
  polysolve
  GIT_REPOSITORY ${PENNER_POLYSOLVE_REPOSITORY}
  GIT_TAG ${PENNER_POLYSOLVE_TAG}
  # download only: added below, out of the default build target
  SOURCE_SUBDIR do-not-add
)
FetchContent_MakeAvailable(polysolve)

# EXCLUDE_FROM_ALL: only the targets Penner links are built (not, e.g., polysolve's
# nonlinear solvers); SYSTEM: no warnings from polysolve's headers
add_subdirectory(${polysolve_SOURCE_DIR} ${polysolve_BINARY_DIR} EXCLUDE_FROM_ALL SYSTEM)
