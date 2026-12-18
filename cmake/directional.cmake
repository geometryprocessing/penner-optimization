include(FetchContent)
# Directional v2 with one patch for libigl 2.6, which removed igl/diag.h: the
# header included it without using it
# (patches/directional-igl-diag.patch).
FetchContent_Declare(
    directional
    SYSTEM
    GIT_REPOSITORY https://github.com/avaxman/Directional.git
    GIT_TAG v2.0.0
    PATCH_COMMAND ${CMAKE_COMMAND}
      -D PATCH_FILE=${CMAKE_CURRENT_LIST_DIR}/patches/directional-igl-diag.patch
      -P ${CMAKE_CURRENT_LIST_DIR}/patches/apply_patch.cmake
)
FetchContent_MakeAvailable(directional)

