// This file is part of penner, a constrained parametrization library.
//
// Copyright (C) 2026 Ryan Capouellez <rjcapouellez@gmail.com>
//
// SPDX-License-Identifier: MIT
// Licensed under the MIT License: see the LICENSE file at the root of the repository.

#pragma once

#include "holonomy/core/common.h"

// get holonomy classes to put in feature namespace
#include "holonomy/core/dual_loop.h"
#include "holonomy/holonomy/marked_penner_cone_metric.h"
#include "holonomy/holonomy/newton.h"
#include "holonomy/interface.h"

/**
 * @brief Assorted utility functions.
 * 
 */

namespace Penner {
namespace Feature {

using Holonomy::DualLoop;
using Holonomy::MarkedPennerConeMetric;
using Holonomy::NewtonParameters;
using Holonomy::MarkedMetricParameters;

/**
 * @brief Compute the one ring of halfedges emenating from a mesh vertex.
 *
 * @param m: mesh
 * @param vertex_index: index of a vertex in the mesh
 * @return halfedges emenating from a given vertex
 */
std::vector<int> generate_vertex_one_ring(const Mesh<Scalar>& m, int vertex_index);


/**
 * @brief Reindex list of edge endpoints under vertex reindexing.
 * 
 * @param endpoints: list of vertex endpoints before reindexing
 * @param vtx_reindex: map from old to new vertex indices
 * @return list of reindexed vertex endpoints
 */
std::vector<std::pair<int, int>> reindex_endpoints(
    const std::vector<std::pair<int, int>>& endpoints,
    const std::vector<int>& vtx_reindex);


} // namespace Feature
} // namespace Penner