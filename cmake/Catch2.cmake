if (TARGET Catch2::Catch2WithMain)
  return()
endif()

Include(FetchContent)
FetchContent_Declare(
  Catch2
  GIT_REPOSITORY https://github.com/catchorg/Catch2.git
  GIT_TAG        v3.16.1
)
FetchContent_MakeAvailable(Catch2)
# catch_discover_tests (include(Catch))
list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
