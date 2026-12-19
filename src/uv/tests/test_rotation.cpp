// SPDX-License-Identifier: MIT

#include <Eigen/Sparse>
#include <cmath>
#include <stdexcept>
#include <string>

namespace SymDir {
using Builder = void(const Eigen::MatrixXi&, const Eigen::MatrixXi&, const Eigen::MatrixXi&,
                     const Eigen::MatrixXd&, const Eigen::MatrixXi&, Eigen::SparseMatrix<double>&,
                     bool);
extern Builder buildAeq, build_free_cone_Aeq;
}

int main()
{
    Eigen::MatrixXi faces(2, 3);
    faces << 0, 1, 2, 3, 4, 5;
    const Eigen::MatrixXi seams(0, 5), features(0, 3), boundary(0, 2);
    for (auto build : {SymDir::buildAeq, SymDir::build_free_cone_Aeq}) {
        // Two components with horizontal and oblique positive-u boundary edges.
        Eigen::MatrixXd uv(6, 2);
        uv << 0, 0, 2, 0, 0, 3, 4, 0, 6, 1, 4, 4;
        Eigen::SparseMatrix<double> A;
        build(seams, features, boundary, uv, faces, A, false);
        if (A.rows() != 6 || A.cols() != 12)
            throw std::runtime_error("Expected three constraints per component");
        for (int j : {1, 4}) {
            Eigen::Vector2d d = (uv.row(j) - uv.row(j - 1)).normalized().transpose();
            Eigen::VectorXd step = Eigen::VectorXd::Zero(12);
            step[j] = d.x();
            step[j + 6] = d.y();
            if ((A * step).norm() > 1e-12)
                throw std::runtime_error("Parallel motion was constrained");
            step[j] = -d.y();
            step[j + 6] = d.x();
            if (std::abs((A * step).norm() - 1) > 1e-12)
                throw std::runtime_error("Expected a unit rotation constraint");
        }
        build(seams, features, boundary, uv, faces, A, true);
        if (A.rows() != 4)
            throw std::runtime_error("Aligned fields only need translation pins");
        uv.row(1) = uv.row(0);
        try {
            build(seams, features, boundary, uv, faces, A, false);
        } catch (const std::runtime_error& error) {
            if (std::string(error.what()) == "Invalid UV edge for rotation constraint")
                continue;
            throw;
        }
        throw std::runtime_error("Accepted a zero-length anchor edge");
    }
}
