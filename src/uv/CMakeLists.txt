# Symmetric Dirichlet UV optimization preserving seamless constraints
# (seamless-optimization). It solves with SuiteSparse's GPL modules (SPQR,
# UMFPACK, CHOLMOD), so it is built only with USE_UV_OPTIMIZATION.
add_library(SymmetricDirichletLib
  src/energy.cpp
  src/ExtremeOpt.cpp
  src/opt.cpp
  src/main_helper.cpp
  src/rref.cpp
  src/smooth.cpp
  src/smooth_utils.cpp
  src/SYMDIR_NEW.cpp
  src/MeshCutter.cpp
)
add_library(penner::uv ALIAS SymmetricDirichletLib)
target_include_directories(SymmetricDirichletLib PUBLIC include)
target_include_directories(SymmetricDirichletLib SYSTEM PRIVATE ${spectra_SOURCE_DIR}/include)
target_compile_features(SymmetricDirichletLib PUBLIC cxx_std_17)
target_link_libraries(SymmetricDirichletLib PUBLIC
  igl::core
  igl::predicates
  nlohmann_json::nlohmann_json
  Eigen3::Eigen
  spdlog::spdlog
  HDF5::HDF5
  Boost::boost
  SuiteSparse::SuiteSparseConfig
  SuiteSparse::SPQR
  SuiteSparse::CHOLMOD
  SuiteSparse::UMFPACK
  ${OMP_LIBS}
)
target_compile_definitions(SymmetricDirichletLib PUBLIC USE_SUITESPARSE)
if(ENABLE_VISUALIZATION)
  target_link_libraries(SymmetricDirichletLib PUBLIC polyscope)
endif()

if(BUILD_CURVATURE_METRIC_TESTS)
  add_executable(penner_uv_rotation_test tests/test_rotation.cpp)
  target_link_libraries(penner_uv_rotation_test PRIVATE penner::uv)
  add_test(NAME penner_uv_rotation COMMAND penner_uv_rotation_test)
endif()
