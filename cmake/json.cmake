if(TARGET nlohmann_json::nlohmann_json)
    return()
endif()

include(FetchContent)
FetchContent_Declare(
    json
    SYSTEM
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.12.0
)
FetchContent_MakeAvailable(json)

