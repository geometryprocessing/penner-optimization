if(TARGET igl::core)
  return()
endif()

# Upstream libigl plus one fix (patches/libigl-principal-curvature.patch):
# principal_curvature returns a zero quadric instead of NaNs when a vertex
# neighbourhood is degenerate. It used to come from the rjc8237/libigl fork.
include(FetchContent)
  FetchContent_Declare(
  libigl
  SYSTEM
  GIT_REPOSITORY https://github.com/libigl/libigl.git
  GIT_TAG v2.6.4
  PATCH_COMMAND ${CMAKE_COMMAND}
    -D PATCH_FILE=${CMAKE_CURRENT_LIST_DIR}/patches/libigl-principal-curvature.patch
    -P ${CMAKE_CURRENT_LIST_DIR}/patches/apply_patch.cmake
)
FetchContent_MakeAvailable(libigl)
