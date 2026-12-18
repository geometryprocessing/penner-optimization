#pragma once

#ifdef PYBIND
#ifndef MULTIPRECISION

#include <pybind11/pybind11.h>

namespace Penner {
namespace Tools {

/// Add the penner.tools submodule: the command line tools as Python functions.
void init_tools_pybind(pybind11::module& m);

} // namespace Tools
} // namespace Penner

#endif
#endif
