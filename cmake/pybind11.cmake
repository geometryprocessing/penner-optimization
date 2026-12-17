if(TARGET pybind11::module)
  return()
endif()

message(STATUS "Third-party: creating target 'pybind11::module'")

# Use CMake's FindPython; Python_EXECUTABLE (or the interpreter running
# pip / scikit-build-core) selects the Python the module is built for.
set(PYBIND11_FINDPYTHON ON)

include(FetchContent)
FetchContent_Declare(
  pybind11
  SYSTEM
  GIT_REPOSITORY https://github.com/pybind/pybind11.git
  GIT_TAG v3.1.0
)
FetchContent_MakeAvailable(pybind11)
