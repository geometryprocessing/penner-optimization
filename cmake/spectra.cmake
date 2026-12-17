if(TARGET Spectra)
  return()
endif()

include(FetchContent)
  FetchContent_Declare(
  spectra
  SYSTEM
  GIT_REPOSITORY https://github.com/yixuan/spectra.git
  GIT_TAG v1.2.0
)
FetchContent_MakeAvailable(spectra)
