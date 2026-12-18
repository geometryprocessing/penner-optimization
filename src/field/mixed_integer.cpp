// This file is part of penner, a constrained parametrization library.
//
// SPDX-License-Identifier: MIT
// Licensed under the MIT License: see the LICENSE file at the root of the repository.

#include "mixed_integer.h"

#include "field/intrinsic_field.h"

#include <polysolve/linear/Solver.hpp>
#include <polysolve/mixed_integer/Solver.hpp>

#include <spdlog/spdlog.h>

#include <algorithm>
#include <stdexcept>

namespace Penner {
namespace Field {

void check_field_solvers(const FieldParameters& field_params)
{
    if (field_params.mixed_integer_solver == "comiso") {
#if USE_COMISO
        return;
#else
        throw std::runtime_error(
            "mixed_integer_solver \"comiso\" needs CoMISo, which this build leaves out "
            "(PENNER_WITH_GPL=OFF): use \"polysolve\", or build with PENNER_WITH_GPL=ON");
#endif
    }
    if (field_params.mixed_integer_solver != "polysolve") {
        throw std::runtime_error(
            "unknown mixed_integer_solver \"" + field_params.mixed_integer_solver +
            "\": use \"polysolve\" or \"comiso\"");
    }

    const std::vector<std::string> available = polysolve::linear::Solver::available_solvers();
    if (std::find(available.begin(), available.end(), field_params.linear_solver) == available.end()) {
        std::string names;
        for (const std::string& name : available) names += (names.empty() ? "" : ", ") + name;
        throw std::runtime_error(
            "unknown linear_solver \"" + field_params.linear_solver + "\": this build has " + names);
    }
}

Eigen::VectorXd solve_mixed_integer(
    const Eigen::SparseMatrix<double>& A,
    const Eigen::VectorXd& b,
    const std::vector<int>& integer_vars,
    const std::string& linear_solver,
    polysolve::mixed_integer::RoundingPolicy* policy)
{
    // messages (a summary at debug level) and errors go to Penner's log
    spdlog::logger& logger = *spdlog::default_logger();
    auto solver = polysolve::mixed_integer::Solver::create(
        polysolve::json::object(),
        polysolve::json{{"solver", linear_solver}},
        logger);

    Eigen::VectorXd x;
    solver->solve(A, b, integer_vars, x, policy);
    return x;
}

} // namespace Field
} // namespace Penner
