set(FieldSrc
  frame_field.cpp
  cones.cpp
  cross_field.cpp
  facet_field.cpp
  forms.cpp
  intrinsic_field.cpp
  rotation_form.cpp
  vector_field.cpp
  viewer.cpp
)
if(USE_COMISO)
  # libigl's CoMISo N-RoSy field, which libigl 2.6 no longer ships
  list(APPEND FieldSrc libigl/nrosy.cpp)
endif()

add_library(PennerFieldLib
  ${FieldSrc}
)
target_include_directories(PennerFieldLib PUBLIC ../../include/field)
target_link_libraries(PennerFieldLib PUBLIC
  PennerCoreLib
  ${VISUALIZATION_LIBS}
)
target_link_libraries(PennerFieldLib PRIVATE
  geometry-central
  nlohmann_json::nlohmann_json
  DirectionalLib
  ${COMISO_LIBS}
)
target_compile_definitions(PennerFieldLib PUBLIC
  SPDLOG_ACTIVE_LEVEL=SPDLOG_LEVEL_DEBUG
)
if ((NOT USE_MULTIPRECISION) AND (USE_WARNINGS))
    target_compile_options(PennerFieldLib PRIVATE
      -Wall -Wpedantic -Wextra -Werror
    )
endif()
