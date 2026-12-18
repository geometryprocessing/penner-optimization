// This file is part of penner, a constrained parametrization library.
//
// Copyright (C) 2026 Ryan Capouellez <rjcapouellez@gmail.com>
//
// SPDX-License-Identifier: MIT
// Licensed under the MIT License: see the LICENSE file at the root of the repository.

#pragma once

#include "util/common.h"

#ifdef PYBIND
#ifndef MULTIPRECISION

#include <pybind11/eigen.h>
#include <pybind11/iostream.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace Penner {
namespace Holonomy {

void init_holonomy_pybind(pybind11::module& m);
void init_additional_holonomy_pybind(pybind11::module& m);


} // namespace Holonomy
} // namespace Penner

#endif
#endif