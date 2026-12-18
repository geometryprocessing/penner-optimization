# Conformal Ideal Delaunay: overlay meshes, ideal Delaunay flips and layout
# (Campen, Capouellez, Shen, Zhu, Panozzo, Zorin, SIGGRAPH Asia 2021). MIT
# licensed, see LICENSE in this directory.
add_library(conformal_cpp
  conformal_ideal_delaunay/Halfedge.cc
  conformal_ideal_delaunay/OverlayMesh.cc
  conformal_ideal_delaunay/BarycenterMapping.cc
  util/check_flip.cc
  # get_edges, used by the Python bindings (the viewer functions need RENDER_TEXTURE)
  util/plot.cc
)
add_library(penner::cid ALIAS conformal_cpp)
target_include_directories(conformal_cpp SYSTEM PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/util
)
target_compile_features(conformal_cpp PUBLIC cxx_std_17)
target_compile_features(conformal_cpp PRIVATE cxx_std_20)
target_link_libraries(conformal_cpp PUBLIC
  Eigen3::Eigen
  igl::core
  igl::predicates
  spdlog::spdlog
  ${MPFR_LIBRARIES}
)
if(USE_SUITESPARSE)
  target_link_libraries(conformal_cpp PUBLIC SuiteSparse::SuiteSparseConfig SuiteSparse::CHOLMOD)
endif()
if(APPLE)
  target_compile_options(conformal_cpp PRIVATE -Wno-extra-tokens)
endif()
