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
#include <map>
#include <stdexcept>

namespace Penner {
namespace Tools {

using namespace Penner::Field;
using namespace Penner::Holonomy;
using namespace Penner::Feature;

namespace {

// Default settings for the symmetric Dirichlet uv optimization (apps/symdir.json).
[[maybe_unused]] const char* default_uv_optimization_config = R"json({
    "max_iters": 500, "projected_newton": true, "max_time": 28800,
    "smooth_only_iters": 30, "do_feature_alignment": true, "fix_misaligned": false,
    "do_newton": true, "do_swap": false, "do_collapse": false, "do_split": false,
    "split_thresh": 2.1, "local_smooth": false, "global_smooth": true,
    "use_envelope": false, "global_upsample": 0, "ls_iters": 100, "E_target": 0.0,
    "elen_alpha": 0.03, "do_projection": false, "with_cons": true, "save_meshes": false,
    "Lp": 2.0, "symdir_weight": 1e-3, "alignment_weight": 1.0, "degenerate_weight": 0.0,
    "use_rref": true, "percentage_target": 0, "percentage_target_value": 0.0,
    "p_energy": 2, "precompute_seamless": true, "E_worst_2_target": 1.0,
    "E_rel_err": 1e-6, "E_abs_err": 1e-6, "grad_abs_err": 1e-4, "grad_rel_err": 1e-4,
    "cg_rel_err": 1e-2, "cg_iters": 10000, "diff_err": 1e-4, "soft_max": false, "t": 5.0,
    "use_worst_n_energy_in_ls": false, "percentage_target_converge": false,
    "energy_diff_converge": true, "max_grad_abs_converge": true,
    "max_grad_rel_converge": false, "E_abs_converge": false, "E_rel_converge": false,
    "last_screenshot_after_optimization": false, "screenshot_interval": 1,
    "output_dir_for_screenshots": "screenshots", "uv_scale_for_screenshots": 0.005,
    "angle_to_rotate_model_for_screenshots": 180, "screenshot_during_optimization": false,
    "degenerate_vertices_preconditioner": false, "precond_dim": 2, "triangle_threshold": 5,
    "percentages": [10.0, 50.0, 100.0], "save_percentages_meshes": false
})json";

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

// The uv optimization (--optimize) does not support meshes with boundary: fail before the
// parametrization rather than after it.
void require_closed_mesh_for_uv_optimization(const Eigen::MatrixXi& F)
{
    Eigen::MatrixXi boundary_edges;
    igl::boundary_facets(F, boundary_edges);
    if (boundary_edges.rows() > 0) {
        throw std::runtime_error("The uv optimization (optimize) does not support meshes with boundary");
    }
}

#if USE_UV_OPTIMIZATION
nlohmann::json read_uv_optimization_config(const std::string& json_file)
{
    if (json_file.empty()) return nlohmann::json::parse(default_uv_optimization_config);
    std::ifstream js_in(json_file);
    if (!js_in) throw std::runtime_error("could not open " + json_file);
    return nlohmann::json::parse(js_in);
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

} // namespace

void generate_field(const GenerateFieldOptions& options)
{
    set_log_level(options.log_level);
    if (options.method != "intrinsic" && options.method != "nrosy") {
        throw std::runtime_error("unknown field method " + options.method);
    }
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

    // check validity
    Eigen::MatrixXd bd;
    Eigen::VectorXi components;
    igl::boundary_facets(F, bd);
    igl::facet_components(F, components);
    std::string error_filename = join_path(options.output_dir, "error_mesh_list").string();
    auto fail = [&](const std::string& message) {
        spdlog::error("Mesh {}", message);
        write_error_record(error_filename, mesh_name + " " + message);
        throw std::runtime_error(mesh_filename + ": mesh " + message);
    };
    if (bd.size() > 1) {
        spdlog::warn("Mesh has boundary");
        write_error_record(error_filename, mesh_name + " has boundary");
    }
    if (components.maxCoeff() != 0) fail("has multiple components");
    if (!igl::is_edge_manifold(F)) fail("is not edge manifold");
    Eigen::VectorXi B;
    if (!igl::is_vertex_manifold(F, B)) fail("is not vertex manifold");

    if (options.method == "intrinsic") {
        field_params.use_principal_directions = true;
        auto [reference_field, theta, kappa, period_jump] = generate_frame_field(V, F, field_params);
        write_obj_checked(join_path(options.output_dir, mesh_name + ".obj").string(), V, F);
        write_frame_field(
            join_path(options.output_dir, mesh_name + ".ffield").string(),
            reference_field,
            theta,
            kappa,
            period_jump);
        return;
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
            write_error_record(error_filename, mesh_name + " has inconsistent cones");
        }
    }

    write_obj_checked(join_path(options.output_dir, mesh_name + ".obj").string(), V, F);
    write_vector(rotation_form, join_path(options.output_dir, mesh_name + "_kappa_hat").string());
    write_vector(form_Th_hat, join_path(options.output_dir, mesh_name + "_Th_hat").string());
}

void parametrize_seamless(const ParametrizeSeamlessOptions& options)
{
    set_log_level(options.log_level);
    std::filesystem::path mesh_filename = options.mesh;
    std::filesystem::path field_filename = options.field;
    std::filesystem::path output_dir = options.output_dir;
    std::string mesh = mesh_filename.stem().string();
    create_output_dir(output_dir);

    MarkedMetricParameters marked_metric_params;
    marked_metric_params.remove_loop_constraints = options.remove_loop_constraints;
    marked_metric_params.use_initial_zero = options.use_initial_zero;
    marked_metric_params.use_free_cones = options.use_free_cones;
    NewtonParameters alg_params;
    alg_params.max_itr = options.max_itr;
    alg_params.error_eps = options.error_eps;
    alg_params.output_dir = output_dir.string();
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

    // Get input mesh
    Eigen::MatrixXd V;
    Eigen::MatrixXi F;
    spdlog::info("Using mesh at {}", mesh_filename.string());
    read_obj_mesh(mesh_filename.string(), V, F);
    if (options.optimize) require_closed_mesh_for_uv_optimization(F);
    if (!options.fit_field && !options.field.empty()) require_file(options.field, "field");
    if (!options.cones.empty()) require_file(options.cones, "cone angle");

    // Get input angles from cross field or file
    std::string field_format = field_filename.extension().string();
    MarkedPennerConeMetric marked_metric;
    std::vector<int> vtx_reindex;
    std::vector<Scalar> Th_hat;
    VectorX rotation_form(F.rows() * 3);
    Eigen::MatrixXd reference_field;
    Eigen::VectorXd theta;
    Eigen::MatrixXd kappa;
    Eigen::MatrixXi period_jump;
    if ((options.fit_field) || (options.field.empty())) {
        FieldParameters field_params =
            field_solver_parameters(options.field_solver, options.field_linear_solver);
        field_params.use_principal_directions = true;
        std::tie(reference_field, theta, kappa, period_jump) =
            generate_frame_field(V, F, field_params);
        std::tie(marked_metric, vtx_reindex, rotation_form, Th_hat) =
            generate_metric_from_field(V, F, theta, kappa, period_jump, marked_metric_params);
    } else if (field_format == ".ffield") {
        std::tie(reference_field, theta, kappa, period_jump) = load_frame_field(field_filename.string());
        std::tie(marked_metric, vtx_reindex, rotation_form, Th_hat) =
            generate_metric_from_field(V, F, theta, kappa, period_jump, marked_metric_params);
    } else if (field_format == ".rosy") {
        auto [m, m_vtx_reindex] = generate_mesh(V, F, V, F, Th_hat);
        auto rosy_field = load_rosy_field(field_filename.string());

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
        rotation_form = field_generator.compute_rotation_form(m);
        Th_hat = generate_cones_from_rotation_form(m, m_vtx_reindex, rotation_form);
        std::vector<int> free_cones = {};
        std::tie(marked_metric, vtx_reindex) =
            generate_marked_metric(V, F, V, F, Th_hat, rotation_form, free_cones, marked_metric_params);
    } else {
        // Get input rotation form
        std::vector<Scalar> rotation_form_vec;
        spdlog::info("Using rotation_form at {}", field_filename.string());
        read_vector_from_file(field_filename.string(), rotation_form_vec);
        convert_std_to_eigen_vector(rotation_form_vec, rotation_form);

        if (!options.cones.empty()) {
            spdlog::info("Using cone angles at {}", options.cones);
            read_vector_from_file(options.cones, Th_hat);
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

    // Write the output metric coordinates
    write_vector(
        opt_marked_metric.get_reduced_metric_coordinates(),
        join_path(output_dir, "optimized_metric_coords").string());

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
        write_obj_with_uv_checked(join_path(output_dir, mesh + "_overlay.obj").string(), V_o, F_o, uv_o, FT_o);
    }

    // Generate minimal refinement
    RefinementMesh refinement_mesh(V_o, F_o, uv_o, FT_o, fn_to_f_o, endpoints_o);
    refinement_mesh.refine_mesh();
    refinement_mesh.simplify_mesh();
    auto [V_r, F_r, uv_r, FT_r, fn_to_f_r, endpoints_r] = refinement_mesh.get_VF_mesh();
    write_vector(fn_to_f_r, join_path(output_dir, mesh + "_fn_to_f_para").string());

    // Transfer the frame field to the output mesh, if there is one
    if ((options.write_field || options.optimize) && !has_frame_field) {
        if (options.optimize) {
            throw std::runtime_error("uv optimization needs a frame field (.ffield or .rosy input)");
        }
        spdlog::info("No frame field for a rotation form input; not writing {}.ffield", mesh);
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
            write_frame_field(
                join_path(output_dir, mesh + ".ffield").string(),
                reference_field_r,
                theta_r,
                kappa_r,
                period_jump_r);
        }

        // Optionally optimize parameterization
        if (options.optimize) {
#if USE_UV_OPTIMIZATION
            nlohmann::json config = read_uv_optimization_config(options.json);
            config["model"] = mesh;
            SymDir::Parameters uv_param = Optimization::read_parameters(config);
            auto [Du, Dv] =
                comb_frame_field(V_r, F_r, uv_r, FT_r, reference_field_r, theta_r, period_jump_r);
            uv_r = Optimization::optimize_seamless_parameterization(V_r, F_r, uv_r, FT_r, Du, Dv, uv_param);
#else
            throw std::runtime_error("uv optimization is not available in this build (USE_UV_OPTIMIZATION)");
#endif
        }
    }

    if (options.show_parameterization) {
        view_seamless_parameterization(V_r, F_r, uv_r, FT_r, "simplified");
    }

    // Write the output mesh
    write_obj_with_uv_checked(
        join_path(output_dir, mesh + options.output_suffix + ".obj").string(),
        V_r,
        F_r,
        uv_r,
        FT_r);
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

    // refine input mesh
    std::vector<VertexEdge> feature_edges, hard_feature_edges;
    std::vector<int> fn_to_f;
    std::tie(V, F, feature_edges, hard_feature_edges, fn_to_f) =
        generate_refined_feature_mesh(V, F, false, options.dihedral_angle);

    // get cut feature mesh
    FeatureFinder feature_finder(V, F);
    feature_finder.mark_features(feature_edges);
    Eigen::MatrixXd V_cut;
    Eigen::MatrixXi F_cut, F_is_feature;
    Eigen::VectorXi V_map;
    std::tie(V_cut, F_cut, V_map, F_is_feature) = feature_finder.generate_feature_cut_mesh();

    // generate field
    auto [reference_field, theta, kappa, period_jump] = generate_refined_feature_field(
        V_cut,
        F_cut,
        V_map,
        options.collapse_cones,
        options.move_cones,
        field_params);
    if (options.view) view_cross_field(V, F, reference_field, theta, kappa, period_jump);

    // write output
    write_obj_checked(join_path(options.output_dir, mesh + ".obj").string(), V, F);
    write_feature_edges(join_path(options.output_dir, mesh + "_features").string(), feature_edges);
    write_feature_edges(
        join_path(options.output_dir, mesh + "_hard_features").string(),
        hard_feature_edges);
    write_frame_field(
        join_path(options.output_dir, mesh + ".ffield").string(),
        reference_field,
        theta,
        kappa,
        period_jump);
    write_vector(fn_to_f, join_path(options.output_dir, mesh + "_fn_to_f_field").string());
}

void parameterize_aligned(const ParameterizeAlignedOptions& options)
{
    set_log_level(options.log_level);
    create_output_dir(options.output_dir);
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
    if (options.optimize) require_closed_mesh_for_uv_optimization(F);

    // Get features and field
    std::vector<VertexEdge> feature_edges, hard_feature_edges;
    std::vector<int> fn_to_f = arange(F.rows());
    Eigen::MatrixXd reference_field;
    Eigen::VectorXd theta;
    Eigen::MatrixXd kappa;
    Eigen::MatrixXi period_jump;
    FieldParameters field_params;
    if (!options.use_existing_field) {
        field_params = field_solver_parameters(options.field_solver, options.field_linear_solver);
    }
    if (options.use_existing_field) {
        require_file(feature_filename, "feature edge");
        require_file(hard_feature_filename, "hard feature edge");
        require_file(field_filename, "field");
        spdlog::info("loading feature edges");
        feature_edges = load_feature_edges(feature_filename);
        hard_feature_edges = load_feature_edges(hard_feature_filename);

        spdlog::info("loading constraints");
        std::tie(reference_field, theta, kappa, period_jump) = load_frame_field(field_filename);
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
    alg_params.output_dir = output_dir;
    alg_params.error_eps = options.error_eps;
    alg_params.solver = options.solver;
    alg_params.do_reduction = options.do_reduction;
    alg_params.reset_lambda = options.reset_lambda;
    alg_params.bound_norm_thres = options.bound_norm_thres;
    alg_params.checkpoint_frequency = options.checkpoint_frequency;
    MarkedMetricParameters marked_metric_params;
    if (options.use_free_cones) {
        marked_metric_params.use_free_cones = true;
        marked_metric_params.max_boundary_constraints = 0;
        marked_metric_params.max_loop_constraints = 0;
    }
    AlignedMetricGenerator aligned_metric_generator(
        V,
        F,
        feature_edges,
        hard_feature_edges,
        reference_field,
        theta,
        kappa,
        period_jump,
        marked_metric_params);

    // run iterations of fully optimized method
    alg_params.max_itr = options.full_itr;
    aligned_metric_generator.optimize_full(alg_params);

    // relaxed optimization only works for feature alignment
    if (!options.use_free_cones) {
        alg_params.max_itr = options.max_itr;
        aligned_metric_generator.optimize_relaxed(alg_params);
    } else {
        aligned_metric_generator.is_axis_aligned = false;
    }
    aligned_metric_generator.parameterize(false, options.use_uniform_bc);
    auto [V_r, F_r, uv_r, FT_r, fn_to_f_r, endpoints_r] = aligned_metric_generator.get_parameterization();
    auto [feature_face_edges, misaligned_edges] = aligned_metric_generator.get_refined_features();
    auto feature_edges_r = compute_face_edge_endpoints(feature_face_edges, F_r);
    [[maybe_unused]] auto misaligned_edges_r = compute_face_edge_endpoints(misaligned_edges, F_r);
    auto [reference_field_r, theta_r, kappa_r, period_jump_r] =
        aligned_metric_generator.get_refined_field();

    // for free cones, mark all feature edges
    if (options.use_free_cones) {
        feature_edges_r = feature_edges;
    }

    // Optionally optimize parameterization
    if (options.optimize) {
#if USE_UV_OPTIMIZATION
        nlohmann::json config = read_uv_optimization_config(options.json);
        config["model"] = mesh;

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

        auto [Du, Dv] =
            comb_frame_field(V_r, F_r, uv_r, FT_r, reference_field_r, theta_r, period_jump_r);
        SymDir::Parameters uv_param = Optimization::read_parameters(config);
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
        throw std::runtime_error("uv optimization is not available in this build (USE_UV_OPTIMIZATION)");
#endif
    }

    if (options.show_parameterization) {
        view_seamless_parameterization(V_r, F_r, uv_r, FT_r, "refined mesh", true);
    }

    std::string output_filename = join_path(output_dir, mesh + "_opt.obj").string();
    write_obj_with_uv_checked(output_filename, V_r, F_r, uv_r, FT_r);
    write_mesh_edges(output_filename, feature_edges_r);
    write_frame_field(
        join_path(output_dir, mesh + ".ffield").string(),
        reference_field_r,
        theta_r,
        kappa_r,
        period_jump_r);
    write_vector(fn_to_f_r, join_path(output_dir, mesh + "_fn_to_f").string());
    write_vector(vector_compose(fn_to_f, fn_to_f_r), join_path(output_dir, mesh + "_fn_to_f_para").string());

    // tag uv cone corners
    Eigen::MatrixXi is_cone_corner = tag_cone_corners(V_r, F_r, uv_r, FT_r, feature_face_edges);
    write_integer_matrix(is_cone_corner, join_path(output_dir, mesh + "_uv_cone_corners").string(), " ");
}

} // namespace Tools
} // namespace Penner
