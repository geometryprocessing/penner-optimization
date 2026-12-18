if(TARGET geometry-central)
    return()
endif()

include(FetchContent)
FetchContent_Declare(
    geometry-central
    SYSTEM
    GIT_REPOSITORY https://github.com/nmwsharp/geometry-central.git
    GIT_TAG v1.1.0
)
FetchContent_MakeAvailable(geometry-central)
