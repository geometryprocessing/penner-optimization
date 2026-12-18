if(TARGET CoMISo)
  return()
endif()

FetchContent_Declare(
    comiso
    SYSTEM
    GIT_REPOSITORY https://github.com/rjc8237/CoMISo.git
    GIT_TAG        93b2dde67a2345793b0d6928e6c2ea04cf4aa5e7 # master, 2026-02-24
)
FetchContent_MakeAvailable(comiso)

add_library(CoMISo::CoMISo ALIAS CoMISo)

# Copy .hh headers into a subfolder `CoMISo/`
file(GLOB_RECURSE INC_FILES "${comiso_SOURCE_DIR}/*.hh" "${comiso_SOURCE_DIR}/*.cc")
set(output_folder "${CMAKE_CURRENT_BINARY_DIR}/CoMISo/include/CoMISo")
message(VERBOSE "Copying CoMISo headers to '${output_folder}'")
foreach(filepath IN ITEMS ${INC_FILES})
    file(RELATIVE_PATH filename "${comiso_SOURCE_DIR}" ${filepath})
    configure_file(${filepath} "${output_folder}/${filename}" COPYONLY)
endforeach()

target_include_directories(CoMISo PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/CoMISo/include)

set_target_properties(CoMISo PROPERTIES FOLDER ThirdParty)

if(MSVC)
  # gmm (bundled with CoMISo) still declares a 'register' variable in a function
  # template, which MSVC rejects in C++20 mode; the storage class has no effect,
  # so define it away in the code that includes the CoMISo headers
  target_compile_definitions(CoMISo INTERFACE register= _ALLOW_KEYWORD_MACROS)
endif()

if(WIN32)
  # On Windows CoMISo links a bundled OpenBLAS DLL built with 64-bit integers,
  # while gmm declares the BLAS functions with 32-bit ones (wrong sizes and
  # strides, crashes), and the DLL is not shipped with the binaries. GMM_Tools
  # turns the BLAS interface on itself (#define GMM_USES_LAPACK), also in the
  # code that includes it: mark the interface headers as already included, so
  # that gmm uses its own vector operations and nothing calls into the DLL.
  target_compile_definitions(CoMISo PUBLIC GMM_BLAS_INTERFACE_H GMM_LAPACK_INTERFACE_H)
endif()

# include(FetchContent)
#   FetchContent_Declare(
#   comiso
#   SYSTEM
#   GIT_REPOSITORY https://gitlab.inf.unibe.ch/CGG-public/CoMISo/CoMISo.git
# )
# FetchContent_MakeAvailable(comiso)
