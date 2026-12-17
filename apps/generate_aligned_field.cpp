// Thin wrapper around Penner::Tools::generate_aligned_field (src/tools/tools.cpp).
#include "tools_cli.h"

int main(int argc, char* argv[])
{
    return Penner::Tools::run_tool_main<Penner::Tools::GenerateAlignedFieldOptions>(
        "Refine a mesh along features and generate a feature-aligned cross field.",
        &Penner::Tools::generate_aligned_field,
        argc,
        argv);
}
