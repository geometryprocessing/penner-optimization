# Apply a patch to a fetched dependency; meant as a FetchContent PATCH_COMMAND:
#
#   PATCH_COMMAND ${CMAKE_COMMAND} -D PATCH_FILE=<patch> -P <this file>
#
# runs in the dependency's source directory. Idempotent: a patch that is
# already applied (the download step was skipped, or the patch step reruns) is
# left alone. Carriage returns are stripped from the patch first, so a CRLF
# checkout of this repository still gives a valid patch.
find_package(Git QUIET REQUIRED)

get_filename_component(name "${PATCH_FILE}" NAME)
file(READ "${PATCH_FILE}" patch_text)
string(REPLACE "\r" "" patch_text "${patch_text}")
set(patch "${CMAKE_CURRENT_BINARY_DIR}/.${name}")
file(WRITE "${patch}" "${patch_text}")

execute_process(
    COMMAND "${GIT_EXECUTABLE}" apply --reverse --check --ignore-whitespace "${patch}"
    RESULT_VARIABLE already_applied OUTPUT_QUIET ERROR_QUIET)
if(already_applied EQUAL 0)
    message(STATUS "${name}: already applied")
else()
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" apply --ignore-whitespace "${patch}"
        RESULT_VARIABLE result)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "${name}: could not apply to ${CMAKE_CURRENT_BINARY_DIR}")
    endif()
    message(STATUS "${name}: applied")
endif()
file(REMOVE "${patch}")
