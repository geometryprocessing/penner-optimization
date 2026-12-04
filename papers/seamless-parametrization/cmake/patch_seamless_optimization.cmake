set(patch "${CMAKE_CURRENT_LIST_DIR}/seamless_optimization-headless.patch")

# FetchContent can rerun the patch step in an existing checkout.
execute_process(
    COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${patch}"
    RESULT_VARIABLE already_applied
    OUTPUT_QUIET
    ERROR_QUIET
)
if(NOT already_applied EQUAL 0)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" apply "${patch}"
        COMMAND_ERROR_IS_FATAL ANY
    )
endif()
