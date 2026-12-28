// The tool implementations below were moved from the apps/ executables. Parts of
// generate_field and parametrize_seamless come from the reference implementation
// of the SIGGRAPH 2024 paper and carry its notice:
/*********************************************************************************
*  This file is part of reference implementation of SIGGRAPH 2024 Paper          *
*  `Seamless Parametrization in Penner Coordinates`                              *
*  v1.0                                                                          *
*                                                                                *
*  The MIT License                                                               *
*                                                                                *
*  Permission is hereby granted, free of charge, to any person obtaining a       *
*  copy of this software and associated documentation files (the "Software"),    *
*  to deal in the Software without restriction, including without limitation     *
*  the rights to use, copy, modify, merge, publish, distribute, sublicense,      *
*  and/or sell copies of the Software, and to permit persons to whom the         *
*  Software is furnished to do so, subject to the following conditions:          *
*                                                                                *
*  The above copyright notice and this permission notice shall be included in    *
*  all copies or substantial portions of the Software.                           *
*                                                                                *
*  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR    *
*  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,      *
*  FITNESS FOR A PARTICULAR PURPOSE AND NON INFRINGEMENT. IN NO EVENT SHALL THE  *
*  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER        *
*  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING       *
*  FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS  *
*  IN THE SOFTWARE.                                                              *
*                                                                                *
*  Author(s):                                                                    *
*  Ryan Capouellez, Denis Zorin,                                                 *
*  Courant Institute of Mathematical Sciences, New York University, USA          *
*                                          *                                     *
*********************************************************************************/

#include "tools/tools.h"

#include "util/io.h"
#include "util/map.h"
#include "util/union_find.h"
#include "util/vector.h"

#include "field/cones.h"
#include "field/cross_field.h"
#include "field/frame_field.h"
#include "field/intrinsic_field.h"
#include "field/rotation_form.h"
#include "field/vector_field.h"
#include "field/viewer.h"

#include "optimization/interface.h"
#include "optimization/metric_optimization/uv_optimization.h"

#include "holonomy/core/viewer.h"
#include "holonomy/holonomy/constraint.h"
#include "holonomy/holonomy/newton.h"
#include "holonomy/interface.h"

#include "parametrization/parametrize.h"
#include "parametrization/refinement.h"

#include "feature/core/io.h"
#include "feature/core/vf_corners.h"
#include "feature/interface.h"
#include "feature/surgery/cut_metric_generator.h"

#include <igl/boundary_facets.h>
#include <igl/facet_components.h>
#include <igl/internal_angles.h>
#include <igl/is_edge_manifold.h>
#include <igl/is_vertex_manifold.h>
#include <igl/readOBJ.h>
#include <igl/readSTL.h>
#include <igl/remove_duplicate_vertices.h>
#include <igl/triangle_triangle_adjacency.h>
#include <igl/writeOBJ.h>
#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>

namespace Penner {
namespace Tools {

using namespace Penner::Field;
using namespace Penner::Holonomy;
using namespace Penner::Feature;

namespace {

void set_log_level(const std::string& level)
{
    static const std::map<std::string, spdlog::level::level_enum> levels{
        {"trace", spdlog::level::trace},
        {"debug", spdlog::level::debug},
        {"info", spdlog::level::info},
        {"warn", spdlog::level::warn},
        {"error", spdlog::level::err},
        {"critical", spdlog::level::critical},
        {"off", spdlog::level::off},
    };
    auto it = levels.find(level);
    if (it == levels.end()) throw std::runtime_error("unknown log level " + level);
    spdlog::set_level(it->second);
}

// Sets the log level for the duration of an in-memory tool call.
class ScopedLogLevel
{
public:
    explicit ScopedLogLevel(const std::string& level)
        : m_previous(spdlog::get_level())
    {
        set_log_level(level);
    }
    ~ScopedLogLevel() { spdlog::set_level(m_previous); }
    ScopedLogLevel(const ScopedLogLevel&) = delete;
    ScopedLogLevel& operator=(const ScopedLogLevel&) = delete;

private:
    spdlog::level::level_enum m_previous;
};

// The value a frame field file gives back for x: write_frame_field writes 17 decimal places,
// and load_frame_field reads them with a stream.
double as_written_in_frame_field(double x)
{
    std::ostringstream out;
    out << std::fixed << std::setprecision(17) << x;
    std::istringstream in(out.str());
    double y;
    in >> y;
    return y;
}

// A frame field as its file gives it back.
FrameField as_written(FrameField field)
{
    field.reference_field = field.reference_field.unaryExpr(&as_written_in_frame_field);
    field.theta = field.theta.unaryExpr(&as_written_in_frame_field);
    field.kappa = field.kappa.unaryExpr(&as_written_in_frame_field);
    return field;
}

void write_frame_field_file(const std::string& filename, const FrameField& field)
{
    Field::write_frame_field(
        filename,
        field.reference_field,
        field.theta,
        field.kappa,
        field.period_jump);
}

FrameField load_frame_field_file(const std::string& filename)
{
    FrameField field;
    std::tie(field.reference_field, field.theta, field.kappa, field.period_jump) =
        Field::load_frame_field(filename);
    return field;
}

Eigen::MatrixXi edge_matrix(const std::vector<VertexEdge>& edges)
{
    Eigen::MatrixXi matrix(edges.size(), 2);
    for (size_t i = 0; i < edges.size(); ++i) {
        matrix(i, 0) = edges[i][0];
        matrix(i, 1) = edges[i][1];
    }
    return matrix;
}

std::vector<VertexEdge> edge_list(const Eigen::MatrixXi& matrix)
{
    if (matrix.size() > 0 && matrix.cols() != 2) {
        throw std::runtime_error("edges must be pairs of vertices (#E x 2)");
    }
    std::vector<VertexEdge> edges(matrix.rows());
    for (Eigen::Index i = 0; i < matrix.rows(); ++i) {
        edges[i] = {matrix(i, 0), matrix(i, 1)};
    }
    return edges;
}

// The checks of an in-memory tool's mesh, which the file tools get from reading an OBJ file.
void check_mesh(const Eigen::MatrixXd& V, const Eigen::MatrixXi& F)
{
    if (V.rows() == 0 || F.rows() == 0) throw std::runtime_error("the mesh is empty");
    if (V.cols() != 3) throw std::runtime_error("V must be #V x 3");
    if (F.cols() != 3) throw std::runtime_error("F must be #F x 3 (triangles)");
    if (F.minCoeff() < 0 || F.maxCoeff() >= V.rows()) {
        throw std::runtime_error("F has a vertex index out of range");
    }
}

void check_frame_field(const FrameField& field, Eigen::Index num_faces)
{
    if (field.reference_field.rows() != num_faces || field.reference_field.cols() != 3 ||
        field.theta.size() != num_faces || field.kappa.rows() != num_faces ||
        field.kappa.cols() != 3 || field.period_jump.rows() != num_faces ||
        field.period_jump.cols() != 3) {
        throw std::runtime_error(
            "the frame field must have one row per face: reference_field, kappa and period_jump "
            "#F x 3, theta #F");
    }
}

// The uv optimization is in builds with USE_UV_OPTIMIZATION: fails before any work otherwise.
void check_uv_optimization(bool optimize)
{
#if !USE_UV_OPTIMIZATION
    if (optimize) {
        throw std::runtime_error(
            "uv optimization (optimize) is not in this build: it needs PENNER_WITH_GPL=ON and "
            "HDF5's C++ library (USE_UV_OPTIMIZATION)");
    }
#else
    (void)optimize;
#endif
}

void write_error_record(const std::filesystem::path& filepath, const std::string& error_message)
{
    std::ofstream output_file(filepath, std::ios::out | std::ios::app);
    output_file << error_message << std::endl;
}

// The writers below throw when the file cannot be written, where igl::writeOBJ only logs.
void write_obj_checked(const std::string& filename, const Eigen::MatrixXd& V, const Eigen::MatrixXi& F)
{
    if (!igl::writeOBJ(filename, V, F)) throw std::runtime_error("could not write " + filename);
}

void write_obj_with_uv_checked(
    const std::string& filename,
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const Eigen::MatrixXd& uv,
    const Eigen::MatrixXi& FT)
{
    Eigen::MatrixXd N;
    Eigen::MatrixXi FN;
    if (!igl::writeOBJ(filename, V, F, N, FN, uv, FT)) {
        throw std::runtime_error("could not write " + filename);
    }
}

// Creates a tool's output directory (and its parents), like every tool does.
void create_output_dir(const std::filesystem::path& dir)
{
    if (dir.empty()) return;
    std::filesystem::create_directories(dir);
    if (!std::filesystem::is_directory(dir)) {
        throw std::runtime_error("output directory " + dir.string() + " is not a directory");
    }
}

// The tools' input files must exist: the library's readers return empty data for a missing
// file, and the Python functions do not have the command line's checks.
void require_file(const std::string& filename, const std::string& what)
{
    if (!std::filesystem::is_regular_file(filename)) {
        throw std::runtime_error("no " + what + " file " + filename);
    }
}

void read_obj_mesh(const std::string& filename, Eigen::MatrixXd& V, Eigen::MatrixXi& F)
{
    Eigen::MatrixXd uv, N;
    Eigen::MatrixXi FT, FN;
    igl::readOBJ(filename, V, uv, N, F, FT, FN);
    if (V.rows() == 0 || F.rows() == 0) {
        throw std::runtime_error("could not read a triangle mesh from " + filename);
    }
}

#if USE_UV_OPTIMIZATION
// Settings for the uv optimization: the defaults (those of apps/symdir.json), or a json file's.
SymDir::Parameters read_uv_optimization_parameters(const std::string& json_file)
{
    if (json_file.empty()) return SymDir::Parameters();
    std::ifstream js_in(json_file);
    if (!js_in) throw std::runtime_error("could not open " + json_file);
    return Optimization::read_parameters(nlohmann::json::parse(js_in));
}
#endif

// Tag the corners of a parametrized mesh at uv cones, treating feature edges as boundary (like
// the edges of the mesh boundary).
Eigen::MatrixXi tag_cone_corners(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const Eigen::MatrixXd& uv,
    const Eigen::MatrixXi& FT,
    const std::vector<FaceEdge>& feature_face_edges)
{
    // get mask of feature corners
    int num_faces = FT.rows();
    int num_vertices = V.rows();
    Eigen::MatrixXi is_feature = compute_mask_from_face_edges(num_faces, feature_face_edges);

    // get triangle adjacency for mesh
    Eigen::MatrixXi TT, TTi;
    igl::triangle_triangle_adjacency(F, TT, TTi);

    // get unioned vertices, split by features
    int num_halfedges = 3 * num_faces;
    UnionFind cut_vertices(num_halfedges);
    Eigen::VectorXi is_boundary = Eigen::VectorXi::Zero(num_vertices);
    for (int f = 0; f < num_faces; ++f) {
        for (int i = 0; i < 3; ++i) {
            int l = (i + 2) % 3;

            // mark feature and boundary edges
            if ((is_feature(f, l)) || (TT(f, i) < 0)) {
                is_boundary(F(f, i)) = 1;
            }
            // union tips across edge otherwise
            else {
                // halfedge with F(f, i) at tip
                int hki = 3 * f + i;

                // get halfedge rotated clockwise, using libigls halfedge base indexing
                int f_opp = TT(f, i);
                int j = TTi(f, i); // index for halfedge opposite hij
                int k = (j + 1) % 3; // index for halfedge in f pointing to vi
                int hji = 3 * f_opp + k;
                cut_vertices.union_sets(hki, hji);
            }
        }
    }

    // compute cone angles of unioned vertices
    int num_cut_vertices = cut_vertices.count_sets();
    std::vector<int> set_index = cut_vertices.index_sets();
    Eigen::MatrixXd corner_angles;
    igl::internal_angles(uv, FT, corner_angles);
    VectorX cone_angles = VectorX::Zero(num_cut_vertices);
    for (int fijk = 0; fijk < num_faces; ++fijk) {
        for (int i = 0; i < 3; ++i) {
            int vi = set_index[3 * fijk + i];
            cone_angles[vi] += corner_angles(fijk, i);
        }
    }

    Eigen::MatrixXd halfedge_tip_angles = Eigen::MatrixXd::Zero(num_faces, 3);
    Eigen::MatrixXi is_cone = Eigen::MatrixXi::Zero(num_faces, 3);
    for (int f = 0; f < num_faces; ++f) {
        for (int i = 0; i < 3; ++i) {
            halfedge_tip_angles(f, i) += cone_angles[set_index[3 * f + i]];
        }
    }
    for (int f = 0; f < num_faces; ++f) {
        for (int i = 0; i < 3; ++i) {
            int v = F(f, i);
            if ((!is_boundary[v]) && (!float_equal(halfedge_tip_angles(f, i), 2 * PI))) {
                is_cone(f, i) = 1;
            } else if ((is_boundary[v]) && (!float_equal(halfedge_tip_angles(f, i), PI))) {
                is_cone(f, i) = 1;
            }
        }
    }

    return is_cone;
}

// Field parameters with the given mixed-integer and linear solvers; fails, before any work,
// for a solver this build does not have
FieldParameters field_solver_parameters(
    const std::string& field_solver,
    const std::string& field_linear_solver)
{
    FieldParameters field_params;
    field_params.mixed_integer_solver = field_solver;
    field_params.linear_solver = field_linear_solver;
    check_field_solvers(field_params);
    return field_params;
}

void check_field_method(const std::string& method)
{
    if (method != "intrinsic" && method != "nrosy") {
        throw std::runtime_error("unknown field method " + method);
    }
}

// generate_field on a mesh. A problem found is passed to `record` (the file tool appends it to
// error_mesh_list), and an invalid mesh throws, with `mesh_label` in the message.
GenerateFieldResult compute_field(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const std::string& method,
    FieldParameters field_params,
    const std::function<void(const std::string&)>& record,
    const std::string& mesh_label)
{
    // check validity
    Eigen::MatrixXd bd;
    Eigen::VectorXi components;
    igl::boundary_facets(F, bd);
    igl::facet_components(F, components);
    auto fail = [&](const std::string& message) {
        spdlog::error("Mesh {}", message);
        record(message);
        throw std::runtime_error(mesh_label + "mesh " + message);
    };
    if (bd.size() > 1) {
        spdlog::warn("Mesh has boundary");
        record("has boundary");
    }
    if (components.maxCoeff() != 0) fail("has multiple components");
    if (!igl::is_edge_manifold(F)) fail("is not edge manifold");
    Eigen::VectorXi B;
    if (!igl::is_vertex_manifold(F, B)) fail("is not vertex manifold");

    GenerateFieldResult result;
    result.V = V;
    result.F = F;
    if (method == "intrinsic") {
        field_params.use_principal_directions = true;
        FrameField& field = result.frame_field;
        std::tie(field.reference_field, field.theta, field.kappa, field.period_jump) =
            generate_frame_field(V, F, field_params);
        return result;
    }

    // libigl N-RoSy cross field and its cones
    auto [frame_field, field_Th_hat] = generate_rosy_field(V, F, field_params);

    // check the mesh metric for degeneracies
    std::vector<int> vtx_reindex;
    std::vector<int> free_cones(0);
    bool fix_boundary = false;
    bool use_discrete_metric = true;
    std::unique_ptr<DifferentiableConeMetric> cone_metric =
        Optimization::generate_initial_mesh(
            V,
            F,
            V,
            F,
            field_Th_hat,
            vtx_reindex,
            free_cones,
            fix_boundary,
            use_discrete_metric);
    VectorX he2angle, he2cot;
    cone_metric->get_corner_angles(he2angle, he2cot);
    int num_halfedges = cone_metric->n_halfedges();
    for (int hij = 0; hij < num_halfedges; ++hij) {
        if (float_equal(cone_metric->l[hij], 0.)) fail("has 0 length edge");
        if (float_equal(he2angle[hij], 0.)) fail("has 0 corner angle");
        if (float_equal(he2angle[hij], M_PI)) fail("has pi corner angle");
    }

    // convert the cross field to a rotation form and check the cones agree
    VectorX rotation_form =
        generate_rotation_form_from_cross_field(*cone_metric, vtx_reindex, V, F, frame_field);
    std::vector<Scalar> form_Th_hat =
        generate_cones_from_rotation_form(*cone_metric, vtx_reindex, rotation_form, bd.size() > 1);
    int num_vertices = V.rows();
    for (int vi = 0; vi < num_vertices; ++vi) {
        if (!float_equal(form_Th_hat[vi], field_Th_hat[vi], 1e-6)) {
            spdlog::warn("Inconsistent cones {} and {}", form_Th_hat[vi], field_Th_hat[vi]);
            record("has inconsistent cones");
        }
    }

    result.rosy_field = frame_field;
    result.kappa_hat = rotation_form;
    result.Th_hat = form_Th_hat;
    return result;
}

// The Newton parameters of parametrize_seamless; its logs go to log_dir, if not empty.
NewtonParameters seamless_newton_parameters(
    const ParametrizeSeamlessOptions& options,
    const std::string& log_dir)
{
    NewtonParameters alg_params;
    alg_params.max_itr = options.max_itr;
    alg_params.error_eps = options.error_eps;
    alg_params.output_dir = log_dir;
    alg_params.error_log = true;
    if (options.solver != "ldlt" && options.solver != "cholmod") {
        throw std::runtime_error("Unknown solver " + options.solver + "; use ldlt or cholmod");
    }
#ifndef USE_SUITESPARSE
    if (options.solver == "cholmod") {
        throw std::runtime_error("The cholmod solver needs a build with PENNER_WITH_GPL=ON (SuiteSparse)");
    }
#endif
    alg_params.solver = options.solver;
    return alg_params;
}

// parametrize_seamless on a mesh, with the given Newton parameters.
ParametrizeSeamlessResult compute_seamless_parametrization(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const SeamlessFieldInput& input,
    const ParametrizeSeamlessOptions& options,
    const NewtonParameters& alg_params)
{
    using Kind = SeamlessFieldInput::Kind;
    MarkedMetricParameters marked_metric_params;
    marked_metric_params.remove_loop_constraints = options.remove_loop_constraints;
    marked_metric_params.use_initial_zero = options.use_initial_zero;
    marked_metric_params.use_free_cones = options.use_free_cones;

    // Get input angles from the cross field
    MarkedPennerConeMetric marked_metric;
    std::vector<int> vtx_reindex;
    std::vector<Scalar> Th_hat;
    VectorX rotation_form(F.rows() * 3);
    Eigen::MatrixXd reference_field;
    Eigen::VectorXd theta;
    Eigen::MatrixXd kappa;
    Eigen::MatrixXi period_jump;
    if ((options.fit_field) || (input.kind == Kind::none)) {
        FieldParameters field_params =
            field_solver_parameters(options.field_solver, options.field_linear_solver);
        field_params.use_principal_directions = true;
        std::tie(reference_field, theta, kappa, period_jump) =
            generate_frame_field(V, F, field_params);
        std::tie(marked_metric, vtx_reindex, rotation_form, Th_hat) =
            generate_metric_from_field(V, F, theta, kappa, period_jump, marked_metric_params);
    } else if (input.kind == Kind::frame_field) {
        reference_field = input.frame_field.reference_field;
        theta = input.frame_field.theta;
        kappa = input.frame_field.kappa;
        period_jump = input.frame_field.period_jump;
        std::tie(marked_metric, vtx_reindex, rotation_form, Th_hat) =
            generate_metric_from_field(V, F, theta, kappa, period_jump, marked_metric_params);
    } else if (input.kind == Kind::rosy_field) {
        auto [m, m_vtx_reindex] = generate_mesh(V, F, V, F, Th_hat);
        const Eigen::MatrixXd& rosy_field = input.rosy_field;
        if (rosy_field.rows() != F.rows()) {
            throw std::runtime_error("Rosy field face count does not match mesh");
        }

        // initialize field generator with the given theta
        int num_faces = F.rows();
        Eigen::VectorXi reference_corner(num_faces);
        theta.resize(num_faces);
        kappa.resize(num_faces, 3);
        period_jump.resize(num_faces, 3);
        IntrinsicNRosyField field_generator;
        field_generator.min_angle = M_PI / 2.;
        field_generator.use_trivial_boundary = true;
        field_generator.initialize(m);
        field_generator.get_field(m, m_vtx_reindex, F, reference_corner, theta, kappa, period_jump);
        theta = infer_theta(V, F, reference_corner, rosy_field);
        field_generator.set_field(m, m_vtx_reindex, F, theta, kappa, period_jump);
        field_generator.compute_principal_matchings(m);

        // get field
        field_generator.get_field(m, m_vtx_reindex, F, reference_corner, theta, kappa, period_jump);
        reference_field = generate_reference_field(V, F, reference_corner);
        if (!input.Th_hat) {
            rotation_form = field_generator.compute_rotation_form(m);
            Th_hat = generate_cones_from_rotation_form(m, m_vtx_reindex, rotation_form);
        } else {
            // Use the same rotation convention as generate_field --method nrosy.
            rotation_form = generate_rotation_form_from_cross_field(m, m_vtx_reindex, V, F, rosy_field);
            Eigen::MatrixXi boundary;
            igl::boundary_facets(F, boundary);
            const auto expected = generate_cones_from_rotation_form(
                m, m_vtx_reindex, rotation_form, boundary.size() > 1);
            Th_hat = *input.Th_hat;
            if (Th_hat.size() != expected.size()) {
                throw std::runtime_error("Cone angle count does not match rosy field");
            }
            for (size_t v = 0; v < expected.size(); ++v) {
                if (!float_equal(Th_hat[v], expected[v], 1e-6)) {
                    throw std::runtime_error("Rosy field disagrees with cone at vertex " + std::to_string(v));
                }
            }
        }
        std::vector<int> free_cones = {};
        std::tie(marked_metric, vtx_reindex) =
            generate_marked_metric(V, F, V, F, Th_hat, rotation_form, free_cones, marked_metric_params);
    } else {
        // Get input rotation form
        rotation_form = input.rotation_form;
        if (input.Th_hat) {
            Th_hat = *input.Th_hat;
        } else {
            auto [m, m_vtx_reindex] = generate_mesh(V, F, V, F, Th_hat);
            Th_hat = generate_cones_from_rotation_form(m, m_vtx_reindex, rotation_form);
        }

        // Generate initial marked mesh for optimization
        std::vector<int> free_cones = {};
        std::tie(marked_metric, vtx_reindex) =
            generate_marked_metric(V, F, V, F, Th_hat, rotation_form, free_cones, marked_metric_params);
    }
    bool has_frame_field = (reference_field.rows() == F.rows());

    // Check for invalid cones and fix any issues
    if (!validate_cones(marked_metric)) {
        spdlog::info("Fixing invalid cones");
        fix_cones(marked_metric);
    }

    if (options.show_field) {
        view_rotation_form(marked_metric, vtx_reindex, V, rotation_form, Th_hat, "rotation", false);
    }

    // Make initial mesh Delaunay if desired
    std::vector<int> flip_seq = {};
    if (options.use_delaunay) {
        marked_metric.make_discrete_metric();
        flip_seq = marked_metric.get_flip_sequence();
        marked_metric.reset_flip_sequence();
    }

    // Regularize
    if (options.max_triangle_quality > 0.) {
        regularize_metric(marked_metric, options.max_triangle_quality);
    }

    // Optimize metric
    spdlog::info("Beginning optimization");
    auto opt_marked_metric = optimize_metric_angles(marked_metric, alg_params);

    // Undo any initial flips to make Delaunay
    for (auto iter = flip_seq.rbegin(); iter != flip_seq.rend(); ++iter) {
        int h = *iter;
        spdlog::trace("Flipping {} cw", h);
        opt_marked_metric.flip_ccw(h, true);
        opt_marked_metric.flip_ccw(h, true);
        opt_marked_metric.flip_ccw(h, true);
    }

    // The output metric coordinates
    ParametrizeSeamlessResult result;
    result.metric_coords = opt_marked_metric.get_reduced_metric_coordinates();

    // Generate full overlay
    std::vector<bool> is_cut = {};
    auto vf_res = generate_VF_mesh_from_metric(
        V,
        F,
        Th_hat,
        marked_metric,
        opt_marked_metric.get_metric_coordinates(),
        is_cut,
        false);
    Eigen::MatrixXd V_o = std::get<1>(vf_res);
    Eigen::MatrixXi F_o = std::get<2>(vf_res);
    Eigen::MatrixXd uv_o = std::get<3>(vf_res);
    Eigen::MatrixXi FT_o = std::get<4>(vf_res);
    std::vector<int> fn_to_f_o = std::get<7>(vf_res);
    std::vector<std::pair<int, int>> endpoints_o = std::get<8>(vf_res);

    if (options.write_overlay) {
        result.has_overlay = true;
        result.V_overlay = V_o;
        result.F_overlay = F_o;
        result.uv_overlay = uv_o;
        result.FT_overlay = FT_o;
    }

    // Generate minimal refinement
    RefinementMesh refinement_mesh(V_o, F_o, uv_o, FT_o, fn_to_f_o, endpoints_o);
    refinement_mesh.refine_mesh();
    refinement_mesh.simplify_mesh();
    auto [V_r, F_r, uv_r, FT_r, fn_to_f_r, endpoints_r] = refinement_mesh.get_VF_mesh();

    // Transfer the frame field to the output mesh, if there is one
    if ((options.write_field || options.optimize) && !has_frame_field) {
        if (options.optimize) {
            throw std::runtime_error("uv optimization needs a frame field (.ffield or .rosy input)");
        }
        spdlog::info("No frame field for a rotation form input; not writing the .ffield");
    }
    if ((options.write_field || options.optimize) && has_frame_field) {
        auto [reference_field_r, theta_r, kappa_r, period_jump_r] = refine_frame_field(
            F_r,
            FT_r,
            fn_to_f_r,
            endpoints_r,
            F,
            reference_field,
            theta,
            kappa,
            period_jump);
        if (options.write_field) {
            result.frame_field = FrameField{reference_field_r, theta_r, kappa_r, period_jump_r};
        }

        // Optionally optimize parameterization
        if (options.optimize) {
#if USE_UV_OPTIMIZATION
            SymDir::Parameters uv_param = read_uv_optimization_parameters(options.json);
            if (options.use_free_cones) {
                // Free cones have arbitrary seam rotations. Preserve them with
                // build_free_cone_Aeq and skip the quarter-turn subspace.
                uv_param.fix_boundary = true;
                uv_param.precompute_seamless = false;
            }
            auto [Du, Dv] =
                comb_frame_field(V_r, F_r, uv_r, FT_r, reference_field_r, theta_r, period_jump_r);
            uv_r = Optimization::optimize_seamless_parameterization(V_r, F_r, uv_r, FT_r, Du, Dv, uv_param);
#else
            check_uv_optimization(true);
#endif
        }
    }

    if (options.show_parameterization) {
        view_seamless_parameterization(V_r, F_r, uv_r, FT_r, "simplified");
    }

    result.V = V_r;
    result.F = F_r;
    result.uv = uv_r;
    result.FT = FT_r;
    result.fn_to_f = fn_to_f_r;
    return result;
}

// generate_aligned_field on a mesh.
GenerateAlignedFieldResult compute_aligned_field(
    const Eigen::MatrixXd& V_in,
    const Eigen::MatrixXi& F_in,
    const GenerateAlignedFieldOptions& options,
    const FieldParameters& field_params)
{
    // refine input mesh
    Eigen::MatrixXd V;
    Eigen::MatrixXi F;
    std::vector<VertexEdge> feature_edges, hard_feature_edges;
    std::vector<int> fn_to_f;
    std::tie(V, F, feature_edges, hard_feature_edges, fn_to_f) =
        generate_refined_feature_mesh(V_in, F_in, false, options.dihedral_angle);

    // get cut feature mesh
    FeatureFinder feature_finder(V, F);
    feature_finder.mark_features(feature_edges);
    Eigen::MatrixXd V_cut;
    Eigen::MatrixXi F_cut, F_is_feature;
    Eigen::VectorXi V_map;
    std::tie(V_cut, F_cut, V_map, F_is_feature) = feature_finder.generate_feature_cut_mesh();

    // generate field
    GenerateAlignedFieldResult result;
    FrameField& field = result.frame_field;
    std::tie(field.reference_field, field.theta, field.kappa, field.period_jump) =
        generate_refined_feature_field(
            V_cut,
            F_cut,
            V_map,
            options.collapse_cones,
            options.move_cones,
            field_params);
    if (options.view) {
        view_cross_field(V, F, field.reference_field, field.theta, field.kappa, field.period_jump);
    }

    result.V = V;
    result.F = F;
    result.feature_edges = edge_matrix(feature_edges);
    result.hard_feature_edges = edge_matrix(hard_feature_edges);
    result.fn_to_f = fn_to_f;
    return result;
}

// parameterize_aligned on a mesh, with the given features and field or, without them, with
// generated ones (field_params is then the generated field's solver); Newton's logs and
// checkpoints go to log_dir, if not empty.
ParameterizeAlignedResult compute_aligned_parametrization(
    const Eigen::MatrixXd& V_in,
    const Eigen::MatrixXi& F_in,
    const std::optional<AlignedFieldInput>& input,
    const ParameterizeAlignedOptions& options,
    const FieldParameters& field_params,
    const std::string& log_dir,
    int checkpoint_frequency)
{
    // Get features and field
    Eigen::MatrixXd V = V_in;
    Eigen::MatrixXi F = F_in;
    std::vector<VertexEdge> feature_edges, hard_feature_edges;
    std::vector<int> fn_to_f = arange(F.rows());
    Eigen::MatrixXd reference_field;
    Eigen::VectorXd theta;
    Eigen::MatrixXd kappa;
    Eigen::MatrixXi period_jump;
    if (input) {
        feature_edges = edge_list(input->feature_edges);
        hard_feature_edges = edge_list(input->hard_feature_edges);
        reference_field = input->frame_field.reference_field;
        theta = input->frame_field.theta;
        kappa = input->frame_field.kappa;
        period_jump = input->frame_field.period_jump;
    } else {
        spdlog::info("generating feature edges");
        std::tie(V, F, feature_edges, hard_feature_edges, fn_to_f) =
            generate_refined_feature_mesh(V, F, false, options.dihedral_angle);

        spdlog::info("optimizing field");
        FeatureFinder feature_finder(V, F);
        feature_finder.mark_features(feature_edges);
        auto [V_cut, F_cut, V_map, F_is_feature] = feature_finder.generate_feature_cut_mesh();
        std::tie(reference_field, theta, kappa, period_jump) =
            generate_refined_feature_field(V_cut, F_cut, V_map, false, false, field_params);
    }
    if (options.show_field) view_cross_field(V, F, reference_field, theta, kappa, period_jump);

    // get optimized metric
    spdlog::info("projecting to feature constraints");
    NewtonParameters alg_params;
    alg_params.output_dir = log_dir;
    alg_params.error_eps = options.error_eps;
    alg_params.solver = options.solver;
    alg_params.do_reduction = options.do_reduction;
    alg_params.reset_lambda = options.reset_lambda;
    alg_params.bound_norm_thres = options.bound_norm_thres;
    alg_params.checkpoint_frequency = checkpoint_frequency;
    alg_params.error_log = options.error_log;
    MarkedMetricParameters marked_metric_params;
    if (options.use_free_cones) {
        marked_metric_params.use_free_cones = true;
        marked_metric_params.max_boundary_constraints = 0;
        marked_metric_params.max_loop_constraints = 0;
    }
    auto optimize_metric = [&](Scalar regularization_factor, bool use_minimal_forest) {
        AlignedMetricGenerator generator(
            V,
            F,
            feature_edges,
            hard_feature_edges,
            reference_field,
            theta,
            kappa,
            period_jump,
            marked_metric_params,
            regularization_factor,
            use_minimal_forest);

        // run iterations of fully optimized method
        alg_params.max_itr = options.full_itr;
        generator.optimize_full(alg_params);

        // relaxed optimization only works for feature alignment
        if (!options.use_free_cones) {
            alg_params.max_itr = options.max_itr;
            generator.optimize_relaxed(alg_params);
        } else {
            generator.is_axis_aligned = false;
        }
        return generator;
    };
    AlignedMetricGenerator aligned_metric_generator = optimize_metric(1., false);

    // fallback: if the optimization did not converge, rerun it from zero metric coordinates with
    // greedily pruned hard features, and use that result
    Scalar error = aligned_metric_generator.compute_error();
    if (options.zero_fallback && !(error <= options.error_eps)) {
        spdlog::warn(
            "metric optimization did not converge (error {}); rerunning from zero metric "
            "coordinates with greedily pruned hard features",
            error);
        aligned_metric_generator = optimize_metric(0., true);
        error = aligned_metric_generator.compute_error();
        if (!(error <= options.error_eps)) {
            spdlog::warn("fallback metric optimization did not converge (error {})", error);
        }
    }
    aligned_metric_generator.parameterize(false, options.use_uniform_bc);
    auto [V_r, F_r, uv_r, FT_r, fn_to_f_r, endpoints_r] = aligned_metric_generator.get_parameterization();
    auto [feature_face_edges, misaligned_edges] = aligned_metric_generator.get_refined_features();
    auto feature_edges_r = compute_face_edge_endpoints(feature_face_edges, F_r);
    [[maybe_unused]] auto misaligned_edges_r = compute_face_edge_endpoints(misaligned_edges, F_r);
    ParameterizeAlignedResult result;
    FrameField& field_r = result.frame_field;
    std::tie(field_r.reference_field, field_r.theta, field_r.kappa, field_r.period_jump) =
        aligned_metric_generator.get_refined_field();

    // for free cones, mark all feature edges
    if (options.use_free_cones) {
        feature_edges_r = feature_edges;
    }

    // Optionally optimize parameterization
    if (options.optimize) {
#if USE_UV_OPTIMIZATION
        SymDir::Parameters uv_param = read_uv_optimization_parameters(options.json);

        int num_features = feature_edges_r.size();
        Eigen::MatrixXi FE(num_features, 2);
        for (int eij = 0; eij < num_features; ++eij) {
            FE(eij, 0) = feature_edges_r[eij][0];
            FE(eij, 1) = feature_edges_r[eij][1];
        }
        int num_misaligned = misaligned_edges_r.size();
        Eigen::MatrixXi ME(num_misaligned, 2);
        for (int eij = 0; eij < num_misaligned; ++eij) {
            ME(eij, 0) = misaligned_edges_r[eij][0];
            ME(eij, 1) = misaligned_edges_r[eij][1];
        }

        auto [Du, Dv] = comb_frame_field(
            V_r,
            F_r,
            uv_r,
            FT_r,
            field_r.reference_field,
            field_r.theta,
            field_r.period_jump);
        uv_param.fix_boundary = options.use_free_cones; // fix boundary if using free cones
        uv_r = Optimization::optimize_aligned_parameterization(
            V_r,
            F_r,
            uv_r,
            FT_r,
            FE,
            ME,
            Du,
            Dv,
            uv_param);
#else
        check_uv_optimization(true);
#endif
    }

    if (options.show_parameterization) {
        view_seamless_parameterization(V_r, F_r, uv_r, FT_r, "refined mesh", true);
    }

    // tag uv cone corners
    result.uv_cone_corners = tag_cone_corners(V_r, F_r, uv_r, FT_r, feature_face_edges);
    result.V = V_r;
    result.F = F_r;
    result.uv = uv_r;
    result.FT = FT_r;
    result.feature_edges = edge_matrix(feature_edges_r);
    result.fn_to_f = fn_to_f_r;
    result.fn_to_f_para = vector_compose(fn_to_f, fn_to_f_r);
    return result;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// The file tools: read the inputs, compute, write the outputs

void generate_field(const GenerateFieldOptions& options)
{
    set_log_level(options.log_level);
    check_field_method(options.method);
    FieldParameters field_params =
        field_solver_parameters(options.field_solver, options.field_linear_solver);

    // get mesh name from file (keeps the directory part of the mesh path)
    std::string mesh_name = std::filesystem::path(options.mesh).replace_extension().string();
    create_output_dir(join_path(options.output_dir, mesh_name).parent_path());

    // get input mesh
    Eigen::MatrixXd V;
    Eigen::MatrixXi F;
    std::string mesh_filename = join_path(options.input_dir, options.mesh).string();
    spdlog::info("Using mesh at {}", mesh_filename);
    if (options.is_stl) {
        std::ifstream input_stream(mesh_filename);
        Eigen::MatrixXd V_stl, N_stl;
        Eigen::MatrixXi F_stl;
        Eigen::VectorXi I, J;
        igl::readSTL(input_stream, V_stl, F_stl, N_stl);
        igl::remove_duplicate_vertices(V_stl, F_stl, 1e-14, V, I, J, F);
        if (V.rows() == 0) throw std::runtime_error("could not read " + mesh_filename);
    } else {
        read_obj_mesh(mesh_filename, V, F);
    }

    std::string error_filename = join_path(options.output_dir, "error_mesh_list").string();
    auto record = [&](const std::string& problem) {
        write_error_record(error_filename, mesh_name + " " + problem);
    };
    GenerateFieldResult result =
        compute_field(V, F, options.method, field_params, record, mesh_filename + ": ");

    write_obj_checked(join_path(options.output_dir, mesh_name + ".obj").string(), result.V, result.F);
    if (options.method == "intrinsic") {
        write_frame_field_file(
            join_path(options.output_dir, mesh_name + ".ffield").string(),
            result.frame_field);
        return;
    }
    write_rosy_field(join_path(options.output_dir, mesh_name + ".rosy").string(), result.rosy_field);
    write_vector(result.kappa_hat, join_path(options.output_dir, mesh_name + "_kappa_hat").string());
    write_vector(result.Th_hat, join_path(options.output_dir, mesh_name + "_Th_hat").string());
}

void parametrize_seamless(const ParametrizeSeamlessOptions& options)
{
    set_log_level(options.log_level);
    std::filesystem::path mesh_filename = options.mesh;
    std::filesystem::path field_filename = options.field;
    std::filesystem::path output_dir = options.output_dir;
    std::string mesh = mesh_filename.stem().string();
    create_output_dir(output_dir);
    NewtonParameters alg_params = seamless_newton_parameters(options, output_dir.string());
    check_uv_optimization(options.optimize);

    // Get input mesh
    Eigen::MatrixXd V;
    Eigen::MatrixXi F;
    spdlog::info("Using mesh at {}", mesh_filename.string());
    read_obj_mesh(mesh_filename.string(), V, F);
    if (!options.fit_field && !options.field.empty()) require_file(options.field, "field");
    if (!options.cones.empty()) require_file(options.cones, "cone angle");

    // Get the field (by its file extension) and the cone angles
    using Kind = SeamlessFieldInput::Kind;
    SeamlessFieldInput input;
    std::string field_format = field_filename.extension().string();
    if ((options.fit_field) || (options.field.empty())) {
        input.kind = Kind::none;
    } else if (field_format == ".ffield") {
        input.kind = Kind::frame_field;
        input.frame_field = load_frame_field_file(field_filename.string());
    } else if (field_format == ".rosy") {
        input.kind = Kind::rosy_field;
        input.rosy_field = load_rosy_field(field_filename.string());
    } else {
        input.kind = Kind::rotation_form;
        std::vector<Scalar> rotation_form_vec;
        spdlog::info("Using rotation_form at {}", field_filename.string());
        read_vector_from_file(field_filename.string(), rotation_form_vec);
        convert_std_to_eigen_vector(rotation_form_vec, input.rotation_form);
    }
    if (!options.cones.empty() && (input.kind == Kind::rosy_field || input.kind == Kind::rotation_form)) {
        if (input.kind == Kind::rotation_form) spdlog::info("Using cone angles at {}", options.cones);
        input.Th_hat.emplace();
        read_vector_from_file(options.cones, *input.Th_hat);
    }

    ParametrizeSeamlessResult result =
        compute_seamless_parametrization(V, F, input, options, alg_params);

    // Write the outputs
    write_vector(result.metric_coords, join_path(output_dir, "optimized_metric_coords").string());
    if (result.has_overlay) {
        write_obj_with_uv_checked(
            join_path(output_dir, mesh + "_overlay.obj").string(),
            result.V_overlay,
            result.F_overlay,
            result.uv_overlay,
            result.FT_overlay);
    }
    write_vector(result.fn_to_f, join_path(output_dir, mesh + "_fn_to_f_para").string());
    if (result.frame_field) {
        write_frame_field_file(join_path(output_dir, mesh + ".ffield").string(), *result.frame_field);
    }
    write_obj_with_uv_checked(
        join_path(output_dir, mesh + options.output_suffix + ".obj").string(),
        result.V,
        result.F,
        result.uv,
        result.FT);
}

void generate_aligned_field(const GenerateAlignedFieldOptions& options)
{
    set_log_level(options.log_level);
    FieldParameters field_params =
        field_solver_parameters(options.field_solver, options.field_linear_solver);
    create_output_dir(options.output_dir);
    std::string mesh = std::filesystem::path(options.mesh).stem().string();

    // Get input mesh
    Eigen::MatrixXd V;
    Eigen::MatrixXi F;
    spdlog::info("optimizing mesh at {}", options.mesh);
    read_obj_mesh(options.mesh, V, F);

    GenerateAlignedFieldResult result = compute_aligned_field(V, F, options, field_params);

    // write output
    write_obj_checked(join_path(options.output_dir, mesh + ".obj").string(), result.V, result.F);
    write_feature_edges(
        join_path(options.output_dir, mesh + "_features").string(),
        edge_list(result.feature_edges));
    write_feature_edges(
        join_path(options.output_dir, mesh + "_hard_features").string(),
        edge_list(result.hard_feature_edges));
    write_frame_field_file(join_path(options.output_dir, mesh + ".ffield").string(), result.frame_field);
    write_vector(result.fn_to_f, join_path(options.output_dir, mesh + "_fn_to_f_field").string());
}

void parameterize_aligned(const ParameterizeAlignedOptions& options)
{
    set_log_level(options.log_level);
    create_output_dir(options.output_dir);
    check_uv_optimization(options.optimize);
    const std::string& mesh = options.name;
    const std::string& input_dir = options.input_dir;
    const std::string& output_dir = options.output_dir;

    // create filepaths for input data
    std::string mesh_filename = join_path(input_dir, mesh + ".obj").string();
    std::string feature_filename = join_path(input_dir, mesh + "_features").string();
    std::string hard_feature_filename = join_path(input_dir, mesh + "_hard_features").string();
    std::string field_filename = join_path(input_dir, mesh + ".ffield").string();

    // Get input mesh
    Eigen::MatrixXd V;
    Eigen::MatrixXi F;
    spdlog::info("optimizing mesh at {}", mesh_filename);
    read_obj_mesh(mesh_filename, V, F);

    // Get features and field
    std::optional<AlignedFieldInput> input;
    FieldParameters field_params;
    if (options.use_existing_field) {
        require_file(feature_filename, "feature edge");
        require_file(hard_feature_filename, "hard feature edge");
        require_file(field_filename, "field");
        input.emplace();
        spdlog::info("loading feature edges");
        input->feature_edges = edge_matrix(load_feature_edges(feature_filename));
        input->hard_feature_edges = edge_matrix(load_feature_edges(hard_feature_filename));

        spdlog::info("loading constraints");
        input->frame_field = load_frame_field_file(field_filename);
    } else {
        field_params = field_solver_parameters(options.field_solver, options.field_linear_solver);
    }

    ParameterizeAlignedResult result =
        compute_aligned_parametrization(
            V,
            F,
            input,
            options,
            field_params,
            output_dir,
            options.checkpoint_frequency);

    std::string output_filename = join_path(output_dir, mesh + "_opt.obj").string();
    write_obj_with_uv_checked(output_filename, result.V, result.F, result.uv, result.FT);
    write_mesh_edges(output_filename, edge_list(result.feature_edges));
    write_frame_field_file(join_path(output_dir, mesh + ".ffield").string(), result.frame_field);
    write_vector(result.fn_to_f, join_path(output_dir, mesh + "_fn_to_f").string());
    write_vector(result.fn_to_f_para, join_path(output_dir, mesh + "_fn_to_f_para").string());
    write_integer_matrix(
        result.uv_cone_corners,
        join_path(output_dir, mesh + "_uv_cone_corners").string(),
        " ");
}

// ---------------------------------------------------------------------------------------------
// The in-memory tools: the same computations, on arrays

GenerateFieldResult generate_field(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const GenerateFieldOptions& options)
{
    ScopedLogLevel log_level(options.log_level);
    check_field_method(options.method);
    FieldParameters field_params =
        field_solver_parameters(options.field_solver, options.field_linear_solver);
    check_mesh(V, F);
    std::vector<std::string> warnings;
    auto record = [&](const std::string& problem) { warnings.push_back(problem); };
    GenerateFieldResult result = compute_field(V, F, options.method, field_params, record, "");
    if (options.method == "intrinsic") result.frame_field = as_written(result.frame_field);
    result.warnings = warnings;
    return result;
}

ParametrizeSeamlessResult parametrize_seamless(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const SeamlessFieldInput& field,
    const ParametrizeSeamlessOptions& options)
{
    using Kind = SeamlessFieldInput::Kind;
    ScopedLogLevel log_level(options.log_level);
    NewtonParameters alg_params = seamless_newton_parameters(options, "");
    check_uv_optimization(options.optimize);
    check_mesh(V, F);
    if (!options.fit_field) {
        if (field.kind == Kind::frame_field) check_frame_field(field.frame_field, F.rows());
        if (field.kind == Kind::rosy_field && field.rosy_field.cols() != 3) {
            throw std::runtime_error("the rosy field must be #F x 3");
        }
        if (field.kind == Kind::rotation_form && field.rotation_form.size() != 3 * F.rows()) {
            throw std::runtime_error("the rotation form must have 3 angles per face");
        }
        bool uses_cones = (field.kind == Kind::rosy_field || field.kind == Kind::rotation_form);
        if (uses_cones && field.Th_hat && field.Th_hat->size() != static_cast<size_t>(V.rows())) {
            throw std::runtime_error("Th_hat must have one cone angle per vertex");
        }
    }
    ParametrizeSeamlessResult result =
        compute_seamless_parametrization(V, F, field, options, alg_params);
    if (result.frame_field) result.frame_field = as_written(*result.frame_field);
    return result;
}

GenerateAlignedFieldResult generate_aligned_field(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const GenerateAlignedFieldOptions& options)
{
    ScopedLogLevel log_level(options.log_level);
    FieldParameters field_params =
        field_solver_parameters(options.field_solver, options.field_linear_solver);
    check_mesh(V, F);
    GenerateAlignedFieldResult result = compute_aligned_field(V, F, options, field_params);
    result.frame_field = as_written(result.frame_field);
    return result;
}

ParameterizeAlignedResult parameterize_aligned(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const std::optional<AlignedFieldInput>& field,
    const ParameterizeAlignedOptions& options)
{
    ScopedLogLevel log_level(options.log_level);
    check_uv_optimization(options.optimize);
    check_mesh(V, F);
    FieldParameters field_params;
    if (field) {
        check_frame_field(field->frame_field, F.rows());
        for (const Eigen::MatrixXi* edges : {&field->feature_edges, &field->hard_feature_edges}) {
            edge_list(*edges); // checks the shape
            if (edges->size() > 0 && (edges->minCoeff() < 0 || edges->maxCoeff() >= V.rows())) {
                throw std::runtime_error("a feature edge has a vertex index out of range");
            }
        }
    } else {
        field_params = field_solver_parameters(options.field_solver, options.field_linear_solver);
    }
    ParameterizeAlignedResult result =
        compute_aligned_parametrization(V, F, field, options, field_params, "", 0);
    result.frame_field = as_written(result.frame_field);
    return result;
}

} // namespace Tools
} // namespace Penner
