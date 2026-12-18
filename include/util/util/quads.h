// This file is part of penner, a constrained parametrization library.
//
// Copyright (C) 2026 Ryan Capouellez <rjcapouellez@gmail.com>
//
// SPDX-License-Identifier: MIT
// Licensed under the MIT License: see the LICENSE file at the root of the repository.


#pragma once

#include "util/common.h"

/**
 * @brief Methods to compute relevant quad mesh statistics, including degree valences.
 * 
 */

namespace Penner {

/**
 * @brief Compute the vertex valences of a given (tri or quad) mesh
 * 
 * @param F: mesh faces
 * @return valences of the mesh vertices
 */
std::vector<int> compute_valences(const Eigen::MatrixXi& F);

} // namespace Penner