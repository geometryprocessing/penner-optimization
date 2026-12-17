#pragma once

// fmt >= 10 (bundled with spdlog >= 1.11) only formats types that have a
// formatter: log mpfr::mpreal through its operator<<, as older fmt did.
#include "mpreal.h"
#include <spdlog/fmt/ostr.h>

template <>
struct fmt::formatter<mpfr::mpreal> : fmt::ostream_formatter {};
