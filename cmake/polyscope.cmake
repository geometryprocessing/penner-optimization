if(TARGET polyscope)
    return()
endif()

include(FetchContent)
FetchContent_Declare(
    polyscope
    SYSTEM
    GIT_REPOSITORY https://github.com/nmwsharp/polyscope.git
    GIT_TAG v2.6.1
)
FetchContent_MakeAvailable(polyscope)
