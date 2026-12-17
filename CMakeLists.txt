cmake_minimum_required(VERSION 3.25)

# Several dependencies still declare cmake_minimum_required < 3.5, which CMake 4
# rejects; let them configure with 3.5 policies.
if(NOT DEFINED CMAKE_POLICY_VERSION_MINIMUM)
  set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
endif()

project(PennerOptimization)


set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
  # large template-heavy translation units exceed the default section limit
  add_compile_options(/bigobj)
  # Visual Studio generators: compile the files of each target in parallel,
  # with at most one compiler per core across all targets
  if(CMAKE_GENERATOR MATCHES "Visual Studio" AND NOT DEFINED CMAKE_VS_GLOBALS)
    set(CMAKE_VS_GLOBALS "UseMultiToolTask=true" "EnforceProcessCountAcrossBuilds=true")
  endif()
else()
  add_compile_options(-fPIC)

  # fix deprecated register usage in dependencies
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wno-register>)
endif()

set(DIR_EXT "${CMAKE_CURRENT_SOURCE_DIR}/ext")

list(PREPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)

# Set options if top level
if (PROJECT_IS_TOP_LEVEL)
  # Options to generate python bindings
  option(USE_PYBIND "Generate pybindings" ON)

  # Visualization options (polyscope viewers)
  option(ENABLE_VISUALIZATION "Generate viewers for visualization" OFF)

  # Validity check options
  option(BUILD_CURVATURE_METRIC_TESTS "Build tests" ON)
  option(CHECK_VALIDITY "Check validity pre and post conditions" ON)

  # Set default libigl and suitesparse options
  #set ( SUITESPARSE_ENABLE_PROJECTS "suitesparse_config;cholmod;spqr" )
  option ( SUITESPARSE_USE_CUDA OFF )
endif()

# Parts that use GPL code, all off unless PENNER_WITH_GPL is on:
# - USE_COMISO: CoMISo (GPL-3.0), a second mixed-integer solver for cross fields,
#   for comparison (FieldParameters.mixed_integer_solver = "comiso"); fields are
#   rounded by polysolve's mixed-integer solver (MIT) in every build
# - USE_SUITESPARSE: SuiteSparse CHOLMOD with its GPL modules (supernodal), an
#   optional Newton solver (--solver cholmod)
# - USE_UV_OPTIMIZATION: the symmetric Dirichlet UV optimization (src/uv, which
#   solves with SuiteSparse's SPQR, UMFPACK and CHOLMOD) and the Resolution module
# - USE_MULTIPRECISION and USE_MULTIPRECISION_OVERLAY: MPFR through mpreal.h (GPL)
# With PENNER_WITH_GPL off they cannot be turned on; with it on they default on
# (USE_MULTIPRECISION off, USE_MULTIPRECISION_OVERLAY AUTO).
option(PENNER_WITH_GPL "Build the parts that use GPL code (CoMISo, SuiteSparse, UV optimization, MPFR)" OFF)
include(CMakeDependentOption)
cmake_dependent_option(USE_COMISO "Add CoMISo as a second field mixed-integer solver (GPL)" ON "PENNER_WITH_GPL" OFF)
cmake_dependent_option(USE_SUITESPARSE "Use SuiteSparse CHOLMOD for matrix inversion (GPL)" ON "PENNER_WITH_GPL" OFF)
cmake_dependent_option(USE_UV_OPTIMIZATION "Add uv optimization library (uses SuiteSparse, GPL)" ON "PENNER_WITH_GPL" OFF)
cmake_dependent_option(USE_MULTIPRECISION "Use high precision floating point everywhere (mpreal.h, GPL)" OFF "PENNER_WITH_GPL" OFF)
option(LIBIGL_PREDICATES "Use Predicates" ON)

# set Penner libraries to build
set(PENNER_LIBS
  "Field;Optimization;Holonomy;Feature;Resolution;Tools"
  CACHE STRING
  "Libraries exposed through PennerLib; dependencies are added automatically"
)

list(PREPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)

# add needed suitesparse projects
set ( SUITESPARSE_ENABLE_PROJECTS "${SUITESPARSE_ENABLE_PROJECTS};suitesparse_config;cholmod" CACHE STRING "" FORCE)
if (USE_UV_OPTIMIZATION)
  set ( SUITESPARSE_ENABLE_PROJECTS "${SUITESPARSE_ENABLE_PROJECTS};spqr;umfpack" CACHE STRING "" FORCE)
endif()

if(USE_OMP)
    if(APPLE)
        # Apple/macOS: use homebrew libomp
        set(OpenMP_C_FLAGS "-Xpreprocessor -fopenmp")
        set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp")
        set(OpenMP_C_LIB_NAMES "omp")
        set(OpenMP_CXX_LIB_NAMES "omp")
        set(OpenMP_omp_LIBRARY "omp")
        include_directories("/opt/homebrew/opt/libomp/include")
        link_directories("/opt/homebrew/opt/libomp/lib")
        list(APPEND CMAKE_PREFIX_PATH "/opt/homebrew/opt/libomp")
    else()
        # Linux: use GNU OpenMP (libgomp)
        set(OpenMP_C_FLAGS "-fopenmp")
        set(OpenMP_CXX_FLAGS "-fopenmp")
        set(OpenMP_C_LIB_NAMES "gomp")
        set(OpenMP_CXX_LIB_NAMES "gomp")
        # Explicitly set the libgomp library path for Linux
        find_library(LIBGOMP NAMES gomp libgomp.so.1 PATHS /usr/lib/x86_64-linux-gnu /usr/lib /usr/local/lib REQUIRED)
        set(OpenMP_gomp_LIBRARY ${LIBGOMP})
    endif()
    
    find_package(OpenMP REQUIRED)
    find_package(BLAS REQUIRED)
    set (OMP_LIBS
        OpenMP::OpenMP_CXX
    )
    add_compile_definitions(USE_OMP)
endif()

include(eigen)

include(boost)
# create a fake BoostConfig.cmake before libigl runs and force Boost_DIR
# to it so ignore_package (which uses no FORCE) cannot override it.
set(_fake_boost_dir "${CMAKE_BINARY_DIR}/cmake/FakeBoost")
file(MAKE_DIRECTORY "${_fake_boost_dir}")
file(WRITE "${_fake_boost_dir}/BoostConfig.cmake"
    "set(Boost_FOUND TRUE)\nset(Boost_system_FOUND TRUE)\nset(Boost_thread_FOUND TRUE)\n")
file(WRITE "${_fake_boost_dir}/BoostConfigVersion.cmake"
    "set(PACKAGE_VERSION 1.93.0)\nset(PACKAGE_VERSION_COMPATIBLE TRUE)\nset(PACKAGE_VERSION_EXACT FALSE)\n")
set(Boost_DIR "${_fake_boost_dir}" CACHE PATH "" FORCE)

if(BUILD_CURVATURE_METRIC_TESTS)
  include(Catch2)
  include(CTest)
endif()

# Optionally get multiprecision libraries. USE_MULTIPRECISION_OVERLAY enables
# the MPFR fallback used when a double precision overlay parametrization is not
# accurate enough (feature-aligned parametrization); it uses mpreal.h (GPL).
set(USE_MULTIPRECISION_OVERLAY AUTO CACHE STRING
  "MPFR fallback for inaccurate overlay parametrizations (ON, OFF, or AUTO: if MPFR is found)")
set_property(CACHE USE_MULTIPRECISION_OVERLAY PROPERTY STRINGS AUTO ON OFF)
if(NOT PENNER_WITH_GPL)
  if(USE_MULTIPRECISION_OVERLAY STREQUAL "ON")
    message(FATAL_ERROR "USE_MULTIPRECISION_OVERLAY uses mpreal.h (GPL): also set PENNER_WITH_GPL=ON")
  endif()
  set(PENNER_MPFR_OVERLAY OFF)
elseif(USE_MULTIPRECISION_OVERLAY STREQUAL "AUTO")
  find_package(MPFR QUIET)
  if(MPFR_FOUND AND GMP_FOUND)
    set(PENNER_MPFR_OVERLAY ON)
  else()
    set(PENNER_MPFR_OVERLAY OFF)
    message(STATUS "MPFR not found: no high precision fallback for overlay parametrizations")
  endif()
else()
  set(PENNER_MPFR_OVERLAY ${USE_MULTIPRECISION_OVERLAY})
endif()
if(USE_MULTIPRECISION OR PENNER_MPFR_OVERLAY)
  add_compile_definitions(WITH_MPFR)
  find_package(MPFR REQUIRED)
  # Copy just the MPFR and GMP headers: adding their prefix (e.g. /opt/homebrew/include)
  # to the include path would let other headers there, such as a newer fmt, shadow
  # the ones bundled with the dependencies.
  set(PENNER_MPFR_INCLUDE_DIR ${CMAKE_BINARY_DIR}/mpfr-include)
  foreach(header mpfr.h mpf2mpfr.h)
    if(EXISTS ${MPFR_INCLUDE_DIR}/${header})
      configure_file(${MPFR_INCLUDE_DIR}/${header} ${PENNER_MPFR_INCLUDE_DIR}/${header} COPYONLY)
    endif()
  endforeach()
  foreach(header gmp.h gmpxx.h)
    if(EXISTS ${GMP_INCLUDE_DIR}/${header})
      configure_file(${GMP_INCLUDE_DIR}/${header} ${PENNER_MPFR_INCLUDE_DIR}/${header} COPYONLY)
    endif()
  endforeach()
  include_directories(SYSTEM ${PENNER_MPFR_INCLUDE_DIR})
  list(APPEND MPFR_LIBRARIES ${GMP_LIBRARIES})
endif()
if(USE_MULTIPRECISION) 
  add_compile_definitions(MULTIPRECISION)
endif()

# Optionally get frame field libraries
if (USE_COMISO)
  add_compile_definitions(USE_COMISO)
  set(LIBIGL_COPYLEFT_CORE   ON CACHE BOOL "" FORCE)
  #set(LIBIGL_COPYLEFT_COMISO   ON CACHE BOOL "" FORCE)
  #option(LIBIGL_COPYLEFT_COMISO "Use COSIMO" ON)
  #set(COMISO_ENABLE_SUITESPARSE_DEFAULT OFF)
  set(COMISO_NO_INSTALL ON)
  set(COMISO_LIBS
    #igl_copyleft::comiso
    CoMISo
  )
endif()


# Set compile definitions
add_compile_definitions(_USE_MATH_DEFINES)
if(USE_MULTIPRECISION)
  add_compile_definitions(MULTIPRECISION)
endif()
if(CHECK_VALIDITY)
  add_compile_definitions(CHECK_VALIDITY)
endif()
if(USE_PYBIND)
  add_compile_definitions(PYBIND)
  
  # prefer conda environment OpenMP if building in a python environment
  if(DEFINED ENV{CONDA_PREFIX} AND NOT DEFINED OpenMP_ROOT)
    set(OpenMP_ROOT "$ENV{CONDA_PREFIX}" CACHE PATH "Root directory for OpenMP search")
  endif()
endif()

# WARNING: This compile definition publicly links suitesparse into the
# conformal ideal delaunay library
if(USE_SUITESPARSE)
  add_compile_definitions(USE_SUITESPARSE)
  list(APPEND SUITESPARSE_LIBS
    SuiteSparse::SuiteSparseConfig
    #SuiteSparse::SPQR
    SuiteSparse::CHOLMOD
  )
endif()

# Get external libraries
include(spdlog)
include(libigl)
include(spectra)
include(cli11)
# Penner only uses geometry-central's mesh and geodesic code, never its linear
# solvers: keep it from linking a SuiteSparse it finds on the system (GPL, and
# a build that depends on what happens to be installed)
set(SUITESPARSE OFF CACHE BOOL "geometry-central: use SuiteSparse" FORCE)
include(geometry-central)
if(USE_COMISO)
  include(comiso)
endif()
include(json)
# polysolve's mixed-integer solver (MIT): field generation; after eigen, spdlog and json
include(polysolve)
# HDF5: .h5 mesh input and output, and the UV optimization apps; optional
find_package(HDF5 COMPONENTS CXX)
if(HDF5_FOUND)
  set(PENNER_HDF5_LIBRARIES HDF5::HDF5)
else()
  message(STATUS "HDF5 (C++) not found: .h5 input and output disabled")
  if(USE_UV_OPTIMIZATION)
    message(STATUS "HDF5 not found: disabling USE_UV_OPTIMIZATION")
    set(USE_UV_OPTIMIZATION OFF)
  endif()
endif()
if(USE_SUITESPARSE OR USE_UV_OPTIMIZATION)
  include(suitesparse)
endif()

if(PENNER_WITH_GPL)
  message(STATUS "Penner GPL parts: CoMISo ${USE_COMISO}, SuiteSparse ${USE_SUITESPARSE}, "
    "UV optimization ${USE_UV_OPTIMIZATION}, MPFR overlay fallback ${PENNER_MPFR_OVERLAY}")
else()
  message(STATUS "PENNER_WITH_GPL is off: no CoMISo (fields are rounded by polysolve), "
    "SuiteSparse, UV optimization or MPFR; set PENNER_WITH_GPL=ON for them")
endif()

# Conformal Ideal Delaunay, in tree (src/cid)
add_subdirectory(src/cid)

# get optimization library
if (USE_UV_OPTIMIZATION)
    add_compile_definitions(USE_UV_OPTIMIZATION)
    add_subdirectory(src/uv)
    set(UV_OPT_LIBRARIES
      SymmetricDirichletLib
    )
endif()

include(directional)
add_library(DirectionalLib INTERFACE)
target_include_directories(DirectionalLib SYSTEM INTERFACE 
  ${directional_SOURCE_DIR}/include
)
target_compile_features(DirectionalLib INTERFACE cxx_std_20)

# Optionally enable polyscope visualization
if(ENABLE_VISUALIZATION)
  add_compile_definitions(ENABLE_VISUALIZATION)
  include(polyscope)
  set(POLYSCOPE_LIBRARIES
    polyscope
  )
endif()

# Optionally build pybind 
if(USE_PYBIND)
  include(pybind11)
  set(PYBIND_LIBRARIES
    pybind11::module
  )
endif()

if(USE_JXL)
  add_compile_definitions(USE_JXL)
endif()

if(USE_EXR)
  add_compile_definitions(USE_EXR)
endif()

# Install executables to bin directory
# the generator expression keeps multi-config generators (Visual Studio) from
# adding a per-configuration subdirectory
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY $<1:${CMAKE_BINARY_DIR}/bin>)

# Make main cpp library
add_subdirectory(src)

# Add executable files
add_subdirectory(apps)
