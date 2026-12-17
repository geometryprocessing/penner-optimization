# Command line tools as library functions, shared by apps/ and penner.tools
add_library(PennerToolsLib
  tools.cpp
)
target_include_directories(PennerToolsLib PUBLIC ../../include/tools)
target_link_libraries(PennerToolsLib PUBLIC
  PennerFeatureLib
)
target_link_libraries(PennerToolsLib PRIVATE
  nlohmann_json::nlohmann_json
  ${UV_OPT_LIBRARIES}
)
