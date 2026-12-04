include(FetchContent)
find_package(Git REQUIRED)

FetchContent_Declare(
    seamless_optimization
    SYSTEM
    GIT_REPOSITORY https://github.com/rjc8237/seamless-optimization.git
    GIT_TAG 145622ee13144566ea9285b6843386675475fdd7
    PATCH_COMMAND "${CMAKE_COMMAND}"
        "-DGIT_EXECUTABLE=${GIT_EXECUTABLE}"
        -P "${CMAKE_CURRENT_LIST_DIR}/patch_seamless_optimization.cmake"
)
FetchContent_MakeAvailable(seamless_optimization)
