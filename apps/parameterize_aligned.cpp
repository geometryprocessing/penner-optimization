// Thin wrapper around Penner::Tools::parameterize_aligned (src/tools/tools.cpp).
#include "tools_cli.h"

int main(int argc, char* argv[])
{
    return Penner::Tools::run_tool_main<Penner::Tools::ParameterizeAlignedOptions>(
        "Generate a feature aligned parametrization.",
        &Penner::Tools::parameterize_aligned,
        argc,
        argv);
}
