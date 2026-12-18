// This file is part of penner, a constrained parametrization library.
//
// Copyright (C) 2026 Ryan Capouellez <rjcapouellez@gmail.com>
//
// SPDX-License-Identifier: MIT
// Licensed under the MIT License: see the LICENSE file at the root of the repository.

#pragma once

#include "util/common.h"
#include "conformal_ideal_delaunay/OverlayMesh.hh"

/**
 * @brief Method to compute hyperbolic translations determining a continuous map between
 * two intrinsic metrics.
 * 
 */

namespace Penner {

/// Generate the least squares solution to the halfedge translations in the
/// hyperbolic metric needed to satisfy the per halfedge shear change and face
/// zero sum condition.
///
/// The zero sum face condition is necessary to extend the edge translations
/// to a projective transformation on the entire face.
///
/// @param[in] m: mesh
/// @param[in] he_metric_coords: metric coordinates for m
/// @param[in] he_metric_target: target metric coordinates for m
/// @param[out] he_translations: per halfedge translations
template <typename OverlayScalar>
bool compute_as_symmetric_as_possible_translations(
    const Mesh<OverlayScalar>& m,
    const VectorX& he_metric_coords,
    const VectorX& he_metric_target,
    VectorX& he_translations);
// TODO: Add option to bypass and use zero translations or to solve in double precision

} // namespace Penner