// This file is part of penner, a constrained parametrization library.
//
// SPDX-License-Identifier: MIT
// Licensed under the MIT License: see the LICENSE file at the root of the repository.

// Mixed-integer rounding of cross fields with polysolve::mixed_integer (MIT), the default
// solver of field generation. Private to the Field library.
#pragma once

#include "field/rounder.h"

#include <polysolve/mixed_integer/RoundingPolicy.hpp>

#include <Eigen/Sparse>

#include <cstdint>
#include <string>
#include <vector>

namespace Penner {
namespace Field {

/**
 * @brief Minimize 1/2 x^T A x - b^T x with x_i integer for i in integer_vars, with
 * polysolve's mixed-integer solver at its default settings: the greedy multiple rounding of
 * Bommes, Zimmer and Kobbelt, "Practical Mixed-Integer Optimization for Geometry Processing".
 *
 * @param A: symmetric positive definite matrix, both triangles stored
 * @param b: right-hand side
 * @param integer_vars: indices of the integer variables
 * @param linear_solver: polysolve linear solver of the full solves
 * @param policy: rounding of the integer variables; nullptr to round to the nearest integer
 * @return minimizer, with exactly integral integer variables
 */
Eigen::VectorXd solve_mixed_integer(
    const Eigen::SparseMatrix<double>& A,
    const Eigen::VectorXd& b,
    const std::vector<int>& integer_vars,
    const std::string& linear_solver,
    polysolve::mixed_integer::RoundingPolicy* policy = nullptr);

/**
 * @brief Rounding of period jumps that keeps cones above the minimum cone angle: the
 * proposals (test_round) and commits (commit_round) of a Rounder.
 */
class ConeRoundingPolicy : public polysolve::mixed_integer::RoundingPolicy
{
public:
    explicit ConeRoundingPolicy(Rounder& rounder)
        : m_rounder(rounder)
    {}

    std::int64_t propose(int var, double value) override { return m_rounder.test_round(var, value); }
    std::int64_t commit(int var, double value) override { return m_rounder.commit_round(var, value); }

private:
    Rounder& m_rounder;
};

} // namespace Field
} // namespace Penner
