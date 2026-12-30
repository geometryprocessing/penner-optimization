// This file is part of penner, a constrained parametrization library.
//
// Copyright (C) 2026 Ryan Capouellez <rjcapouellez@gmail.com>
//
// SPDX-License-Identifier: MIT
// Licensed under the MIT License: see the LICENSE file at the root of the repository.

#include "feature/interface.h"

#ifdef WITH_MPFR
#include <unsupported/Eigen/MPRealSupport>
#endif

#include "util/vf_mesh.h"
#include "util/boundary.h"
#include "metric/constraint.h"
#include "util/linear_algebra.h"

#include "parametrization/refinement.h"

#include "holonomy/interface.h"
#include "field/frame_field.h"
#include "holonomy/core/viewer.h"

#include "feature/feature/gluing.h"
#include "feature/core/component_mesh.h"
#include "feature/dirichlet/angle_constraint_relaxer.h"
#include "feature/core/vf_corners.h"
#include "feature/feature/error.h"
#include "feature/dirichlet/optimization.h"
#include "feature/surgery/cut_metric_generator.h"
#include "feature/surgery/cut_mesh_layout.h"
#include "feature/surgery/refinement.h"
#include "feature/surgery/stitching.h"
#include "feature/core/union_meshes.h"

#include <igl/facet_components.h>
#include <igl/doublearea.h>
#include <stdexcept>
#include <igl/bounding_box_diagonal.h>
#include <igl/triangle_triangle_adjacency.h>

namespace Penner {
namespace Feature {

namespace {

// mask of the face corners opposite the boundary edges of a mesh
Eigen::MatrixXi compute_boundary_mask(const Eigen::MatrixXi& F)
{
    Eigen::MatrixXi TT, TTi;
    igl::triangle_triangle_adjacency(F, TT, TTi);
    int num_faces = F.rows();
    Eigen::MatrixXi F_is_boundary = Eigen::MatrixXi::Zero(num_faces, 3);
    for (int fijk = 0; fijk < num_faces; ++fijk) {
        for (int i = 0; i < 3; ++i) {
            // the edge from corner i to corner i + 1 is opposite corner i + 2
            if (TT(fijk, i) < 0) F_is_boundary(fijk, (i + 2) % 3) = 1;
        }
    }

    return F_is_boundary;
}

// number of uv triangles with negative (or NaN) area
int count_inverted_triangles(const Eigen::MatrixXd& uv, const Eigen::MatrixXi& FT)
{
    Eigen::VectorXd double_area;
    igl::doublearea(uv, FT, double_area);
    int num_inverted = 0;
    for (int fi = 0; fi < double_area.size(); ++fi) {
        if (!(double_area[fi] >= 0)) ++num_inverted;
    }
    return num_inverted;
}

} // namespace

std::tuple<
    Eigen::MatrixXd,
    Eigen::MatrixXi,
    std::vector<VertexEdge>,
    std::vector<VertexEdge>,
    Eigen::MatrixXd,
    Eigen::VectorXd,
    Eigen::MatrixXd,
    Eigen::MatrixXi>
generate_feature_aligned_frame_field(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    Field::FieldParameters field_params)
{ 
    // refine input mesh
    [[maybe_unused]] auto [V_ref, F_ref, feature_edges, hard_feature_edges, face_parent] = generate_refined_feature_mesh(V, F, false);

    spdlog::info("optimizing field");
    FeatureFinder feature_finder(V_ref, F_ref);
    feature_finder.mark_features(feature_edges);
    auto [V_cut, F_cut, V_map, F_is_feature] = feature_finder.generate_feature_cut_mesh();
    auto [reference_field, theta, kappa, period_jump] =
        generate_refined_feature_field(V_cut, F_cut, V_map, false, false, field_params);

    return std::make_tuple(V_ref, F_ref, feature_edges, hard_feature_edges, reference_field, theta, kappa, period_jump);
}

std::tuple<
    Eigen::MatrixXd,
    Eigen::MatrixXi,
    Eigen::MatrixXd,
    Eigen::MatrixXi,
    std::vector<VertexEdge>,
    std::vector<VertexEdge>,
    Eigen::MatrixXd,
    Eigen::VectorXd,
    Eigen::MatrixXd,
    Eigen::MatrixXi>
generate_feature_aligned_parameterization(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const std::vector<VertexEdge>& feature_edges,
    const std::vector<VertexEdge>& hard_feature_edges,
    const Eigen::MatrixXd& reference_field,
    const Eigen::VectorXd& theta,
    const Eigen::MatrixXd& kappa,
    const Eigen::MatrixXi& period_jump,
    NewtonParameters alg_params)
{
    // use utility class
    MarkedMetricParameters marked_metric_params;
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

    int max_itr = alg_params.max_itr;
    alg_params.max_itr = 50;
    aligned_metric_generator.optimize_full(alg_params);

    alg_params.max_itr = max_itr;
    aligned_metric_generator.optimize_relaxed(alg_params);
    
    auto [V_r, F_r, uv_r, FT_r, fn_to_f_r, endpoints_r] = aligned_metric_generator.get_parameterization();
    auto [feature_face_edges, misaligned_edges] = aligned_metric_generator.get_refined_features();
    auto feature_edges_r = compute_face_edge_endpoints(feature_face_edges, F_r);
    auto misaligned_edges_r = compute_face_edge_endpoints(misaligned_edges, F_r);
    auto [reference_field_r, theta_r, kappa_r, period_jump_r] = aligned_metric_generator.get_refined_field();

    return std::make_tuple(
        V_r, 
        F_r,
        uv_r,
        FT_r,
        feature_edges_r,
        misaligned_edges_r,
        reference_field_r,
        theta_r,
        kappa_r,
        period_jump_r);
}

std::tuple<
    Eigen::MatrixXd,
    Eigen::MatrixXi,
    Eigen::MatrixXd,
    Eigen::MatrixXi,
    Eigen::MatrixXi,
    Eigen::MatrixXi,
    Eigen::MatrixXd,
    Eigen::MatrixXd>
parametrize_aligned(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    Field::FieldParameters field_params,
    NewtonParameters alg_params)
{
    // find feature edges and refine mesh to allow for a well defined cross field
    auto [V_ref, F_ref, feature_edges, hard_feature_edges, reference_field, theta, kappa, period_jump] = generate_feature_aligned_frame_field(V, F, field_params);

    // parametrize with feature alignment constraints
    auto param_data = generate_feature_aligned_parameterization(
        V_ref,
        F_ref,
        feature_edges,
        hard_feature_edges,
        reference_field,
        theta,
        kappa,
        period_jump,
        alg_params);
    auto V_r = std::get<0>(param_data);
    auto F_r = std::get<1>(param_data);
    auto uv_r = std::get<2>(param_data);
    auto FT_r = std::get<3>(param_data);
    auto feature_edges_r = std::get<4>(param_data);
    auto misaligned_edges_r = std::get<5>(param_data);
    auto reference_field_r = std::get<6>(param_data);
    auto theta_r = std::get<7>(param_data);
    auto kappa_r = std::get<8>(param_data);
    auto period_jump_r = std::get<9>(param_data);

    // get feature edges
    int num_features = feature_edges_r.size();
    Eigen::MatrixXi FE(num_features, 2);
    for (int eij = 0; eij < num_features; ++eij)
    {
        FE(eij, 0) = feature_edges_r[eij][0];
        FE(eij, 1) = feature_edges_r[eij][1];
    }

    // get misaliged edges
    int num_misaligned = misaligned_edges_r.size();
    Eigen::MatrixXi ME(num_misaligned, 2);
    for (int eij = 0; eij < num_misaligned; ++eij)
    {
        ME(eij, 0) = misaligned_edges_r[eij][0];
        ME(eij, 1) = misaligned_edges_r[eij][1];
    }

    // comb frame field
    auto [PD1, PD2] = Field::comb_frame_field(V_r, F_r, uv_r, FT_r, reference_field_r, theta_r, period_jump_r);

    return std::make_tuple(V_r, F_r, uv_r, FT_r, FE, ME, PD1, PD2);
}

std::tuple<DirichletPennerConeMetric, std::vector<int>> generate_dirichlet_metric(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const Eigen::MatrixXd& uv,
    const Eigen::MatrixXi& F_uv,
    const std::vector<Scalar>& Th_hat,
    const VectorX& rotation_form,
    std::vector<int> free_cones,
    MarkedMetricParameters marked_metric_params)
{
    // Convert VF mesh to halfedge
    bool fix_boundary = false;
    std::vector<int> vtx_reindex, indep_vtx, dep_vtx, v_rep, bnd_loops;
    Mesh<Scalar> m = FV_to_double<Scalar>(
        V,
        F,
        uv,
        F_uv,
        Th_hat,
        vtx_reindex,
        indep_vtx,
        dep_vtx,
        v_rep,
        bnd_loops,
        free_cones,
        fix_boundary);

    // Use halfedge mesh method
    DirichletPennerConeMetric dirichlet_metric =
        generate_dirichlet_metric_from_mesh(m, rotation_form, marked_metric_params);
    if (marked_metric_params.remove_symmetry) {
        vtx_reindex = Holonomy::extend_vtx_reindex(m, vtx_reindex);
    }

    return std::make_tuple(dirichlet_metric, vtx_reindex);
}

MarkedPennerConeMetric generate_marked_metric_components(
    const Mesh<Scalar>& m,
    const VectorX& rotation_form,
    MarkedMetricParameters marked_metric_params)
{
    // build marked metric components
    std::vector<MarkedPennerConeMetric> marked_metrics = {};
    ComponentMesh component_mesh(m);
    const auto& components = component_mesh.get_mesh_components();
    const auto& he_maps = component_mesh.get_halfedge_maps();

    // build marked metrics from meshes and rotation forms
    int num_components = components.size();
    for (int i = 0; i < num_components; ++i)
    {
        const auto& component_mesh = components[i];
        const auto& he_index = he_maps[i];
        VectorX component_form = vector_compose(rotation_form, he_index);

        marked_metrics.push_back(
            generate_marked_metric_from_mesh(component_mesh, component_form, marked_metric_params));
    }

    // union components
    return union_marked_metrics(marked_metrics);
}

DirichletPennerConeMetric generate_dirichlet_metric_from_mesh(
    const Mesh<Scalar>& m,
    const VectorX& rotation_form,
    MarkedMetricParameters marked_metric_params)
{
    // Generate the base underlying marked metric
    MarkedPennerConeMetric marked_metric =
        generate_marked_metric_components(m, rotation_form, marked_metric_params);

    // Find all boundary vertices
    auto boundary_vertices = find_boundary_vertices(m);
    int num_bd = boundary_vertices.size();

    // Build boundary paths and compute initial lengths
    std::vector<BoundaryPath> boundary_paths = {};
    boundary_paths.reserve(num_bd);
    std::vector<Scalar> ell_vec;
    ell_vec.reserve(num_bd);
    for (int i = 0; i < num_bd; ++i) {
        if (i == 0) continue;
        int vi = boundary_vertices[i];
        if (!float_equal<Scalar>(m.Th_hat[m.v_rep[vi]], 2. * M_PI)) continue;
        boundary_paths.push_back(BoundaryPath(m, vi));
        ell_vec.push_back(boundary_paths.back().compute_log_length(m));
    }
    VectorX ell;
    convert_std_to_eigen_vector(ell_vec, ell);

    // Use identity for matrix system
    MatrixX identity = id_matrix(ell.size());

    return DirichletPennerConeMetric(
        m,
        marked_metric.get_reduced_metric_coordinates(),
        marked_metric.get_homology_basis_loops(),
        marked_metric.kappa_hat,
        boundary_paths,
        identity,
        ell);
}


std::tuple<std::vector<Mesh<Scalar>>, std::vector<Eigen::VectorXi>> generate_component_meshes(
    const Eigen::MatrixXd& V_cut,
    const Eigen::MatrixXi& F_cut)
{
    // Get components and boundary
    Eigen::VectorXi components;
    igl::facet_components(F_cut, components);
    int num_components = components.maxCoeff() + 1;

    // Parameterize each component
    std::vector<Mesh<Scalar>> meshes;
    std::vector<Eigen::VectorXi> vertex_maps;
    for (int i = 0; i < num_components; ++i) {
        // Get component
        Eigen::MatrixXd V;
        Eigen::MatrixXi F;
        std::vector<int> component_f;
        Eigen::VectorXi J;
        std::tie(V, F, component_f, J) = build_component(V_cut, F_cut, components, i);

        // Get initial dirichlet mesh for optimization
        int num_vertices = V.rows();
        std::vector<int> free_cones(0);
        std::vector<Scalar> Th_hat_flat(num_vertices, 2 * M_PI);
        bool fix_boundary = false;
        std::vector<int> vtx_reindex, indep_vtx, dep_vtx, v_rep, bnd_loops;
        Mesh<Scalar> m = FV_to_double<Scalar>(
            V,
            F,
            V,
            F,
            Th_hat_flat,
            vtx_reindex,
            indep_vtx,
            dep_vtx,
            v_rep,
            bnd_loops,
            free_cones,
            fix_boundary);
        meshes.push_back(m);

        // Build vertex map for this component
        int domain_size = J.size();
        Eigen::VectorXi vertex_map(domain_size);
        for (int i = 0; i < domain_size; ++i) {
            vertex_map[i] = J[vtx_reindex[i]];
        }
        vertex_maps.push_back(vertex_map);
    }

    return std::make_tuple(meshes, vertex_maps);
}


std::tuple<Eigen::MatrixXd, Eigen::MatrixXi, std::vector<VertexEdge>, std::vector<VertexEdge>, std::vector<int>> generate_refined_feature_mesh(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    bool use_minimal_forest,
    Scalar target_angle)
{
    // generate default features
    FeatureFinder feature_finder(V, F);
    feature_finder.mark_dihedral_angle_features(target_angle);
    feature_finder.prune_small_components(4);
    feature_finder.prune_small_features(5);

    // refine faces to avoid faces with two boundary edges
    auto [V_ref_f, F_ref_f, feature_edges_f, fn_to_f_f] = refine_corner_feature_faces(feature_finder);

    // refine edges to avoid feature components without a forest edge
    feature_finder = FeatureFinder(V_ref_f, F_ref_f);
    feature_finder.mark_features(feature_edges_f);
    auto [V_ref_e, F_ref_e, feature_edges_e, spanning_edges_e, fn_to_f_e] = refine_feature_components(feature_finder, use_minimal_forest);
    auto fn_to_f = vector_compose(fn_to_f_f, fn_to_f_e);
    return std::make_tuple(V_ref_e, F_ref_e, feature_edges_e, spanning_edges_e, fn_to_f);
}

std::tuple<
    Eigen::MatrixXd,
    Eigen::VectorXd,
    Eigen::MatrixXd,
    Eigen::MatrixXi>
generate_refined_feature_field(
    const Eigen::MatrixXd& V_cut,
    const Eigen::MatrixXi& F_cut,
    const Eigen::VectorXi& V_map,
    bool collapse_cones,
    bool move_cones,
    const Field::FieldParameters& field_params)
{
    int radius = 5;
    Scalar rel_anisotropy=0.9;
    Scalar abs_anisotropy=0.2;
    Scalar bb_diag = igl::bounding_box_diagonal(V_cut);
    auto [direction, is_fixed_direction] = Penner::Field::compute_field_direction(
        V_cut,
        F_cut,
        radius,
        abs_anisotropy / bb_diag,
        rel_anisotropy);

    MarkedMetricParameters marked_metric_params;
    marked_metric_params.remove_trivial_torus = false; // FIXME
    marked_metric_params.use_log_length = true;
    marked_metric_params.use_initial_zero = false;

    // generate fields
    Eigen::MatrixXd reference_field;
    Eigen::VectorXd theta;
    Eigen::MatrixXd kappa;
    Eigen::MatrixXi period_jump;
    CutMetricGenerator cut_metric_generator(V_cut, F_cut, marked_metric_params, {});
    cut_metric_generator.generate_fields(V_cut, F_cut, V_map, direction, is_fixed_direction, field_params);
    std::tie(reference_field, theta, kappa, period_jump) = cut_metric_generator.get_field();

    // optionally move and collapse cones
    if (collapse_cones || move_cones)
    {
        // generate initial metric to use for collapse
        MarkedPennerConeMetric marked_metric;
        std::vector<int> vtx_reindex;
        std::vector<int> face_reindex;
        VectorX rotation_form;
        std::vector<Scalar> Th_hat;
        std::tie(marked_metric, vtx_reindex, face_reindex, rotation_form, Th_hat) = cut_metric_generator.get_union_metric( marked_metric_params);

        // do collapse and get fixed field
        Penner::Field::IntrinsicNRosyField field_generator;
        Eigen::VectorXi reference_corner(reference_field.rows());
        field_generator.initialize(marked_metric);
        field_generator.set_field(marked_metric, vtx_reindex, F_cut, face_reindex, theta, kappa, period_jump);
        if (move_cones) field_generator.move_nearby_cones(marked_metric);
        if (collapse_cones) {
            field_generator.collapse_nearby_cones(marked_metric);
            if (move_cones) field_generator.move_nearby_cones(marked_metric);
        }
        field_generator.get_field(marked_metric, vtx_reindex, F_cut, face_reindex, reference_corner, theta, kappa, period_jump);
    }

    return std::make_tuple(reference_field, theta, kappa, period_jump);
}

AlignedMetricGenerator::AlignedMetricGenerator(
    const Eigen::MatrixXd& V_,
    const Eigen::MatrixXi& F_,
    const std::vector<VertexEdge>& feature_edges_,
    const std::vector<VertexEdge>& hard_feature_edges_,
    const Eigen::MatrixXd& reference_field_,
    const Eigen::VectorXd& theta_,
    const Eigen::MatrixXd& kappa_,
    const Eigen::MatrixXi& period_jump_,
    MarkedMetricParameters marked_metric_params,
    Scalar regularization_factor,
    bool use_minimal_forest)
    : parameterized(false)
    , V(V_)
    , F(F_)
    , feature_edges(feature_edges_)
    , hard_feature_edges(hard_feature_edges_)
    , reference_field(reference_field_)
    , theta(theta_)
    , kappa(kappa_)
    , period_jump(period_jump_)
    , has_field(true)
{
    initialize(marked_metric_params, regularization_factor, use_minimal_forest);
}

AlignedMetricGenerator::AlignedMetricGenerator(
    const Eigen::MatrixXd& V_,
    const Eigen::MatrixXi& F_,
    const std::vector<VertexEdge>& feature_edges_,
    const std::vector<VertexEdge>& hard_feature_edges_,
    const Eigen::MatrixXd& target_angles_,
    MarkedMetricParameters marked_metric_params,
    Scalar regularization_factor,
    bool use_minimal_forest)
    : is_axis_aligned(false)
    , parameterized(false)
    , V(V_)
    , F(F_)
    , feature_edges(feature_edges_)
    , hard_feature_edges(hard_feature_edges_)
    , target_angles(target_angles_)
    , has_field(false)
{
    initialize(marked_metric_params, regularization_factor, use_minimal_forest);
}

void AlignedMetricGenerator::initialize(
    MarkedMetricParameters marked_metric_params,
    Scalar regularization_factor,
    bool use_minimal_forest)
{
    // the holonomy of loops is determined by a field, but not by target angles
    // (a negative maximum means that all loops are constrained)
    bool has_loop_constraints = (!marked_metric_params.remove_loop_constraints) &&
                                ((marked_metric_params.max_loop_constraints != 0) ||
                                 (marked_metric_params.max_boundary_constraints != 0));
    if ((!has_field) && has_loop_constraints) {
        throw std::runtime_error(
            "homology and boundary loop constraints need a field: with target angles, set "
            "remove_loop_constraints to true, or max_loop_constraints and "
            "max_boundary_constraints to 0");
    }

    // generate feature finders for all features
    FeatureFinder feature_finder(V, F);
    feature_finder.mark_features(feature_edges);

    // generate feature finders for hard features
    FeatureFinder hard_feature_finder(V, F);
    hard_feature_finder.mark_features(hard_feature_edges);

    if (use_minimal_forest)
    {
        UnionFind cut_feature_components = feature_finder.compute_cut_feature_components();
        hard_feature_finder.prune_refined_greedy(cut_feature_components);
    }

    // build cut mesh and feature masks
    std::tie(V_cut, F_cut, V_map, F_is_hard_feature) =
            hard_feature_finder.generate_feature_cut_mesh();
    std::tie(V_cut, F_cut, V_map, F_is_feature) = feature_finder.generate_feature_cut_mesh();

    // build soft feature mask and corresponding corners opposite relaxed edges
    F_is_soft_feature = mask_difference(F_is_feature, F_is_hard_feature);
    std::vector<std::pair<int, int>> relaxed_corners = compute_mask_corners(F_is_soft_feature);

    // build a cut metric generator for the cut mesh
    // the embedding metric always uses Euclidean log lengths; marked_metric_params.use_log_length
    // only chooses the initial coordinates of the optimization below
    marked_metric_params.remove_trivial_torus = false;
    MarkedMetricParameters embedding_metric_params = marked_metric_params;
    embedding_metric_params.use_initial_zero = false;
    embedding_metric_params.use_log_length = true;
    CutMetricGenerator cut_metric_generator(V_cut, F_cut, embedding_metric_params, relaxed_corners);

    // get the metric from the generator, with constraints from the input field or target angles
    if (has_field)
    {
        cut_metric_generator.set_fields(F_cut, reference_field, theta, kappa, period_jump);
        std::tie(embedding_metric, vtx_reindex, face_reindex, rotation_form, Th_hat) = cut_metric_generator.get_fixed_aligned_metric(V_map, embedding_metric_params);
    }
    else
    {
        // use the targets as given: get_fixed_aligned_metric may move or remove cones
        cut_metric_generator.set_target_angles(F_cut, target_angles);
        std::tie(embedding_metric, vtx_reindex, face_reindex, rotation_form, Th_hat) = cut_metric_generator.get_aligned_metric(V_map, embedding_metric_params);
    }

    // build an initial metric with Penner coordinates
    dirichlet_metric = embedding_metric;
    VectorX metric_coords = dirichlet_metric.get_metric_coordinates();
    if (!marked_metric_params.use_log_length)
    {
        metric_coords = generate_penner_coordinates(embedding_metric);
        dirichlet_metric.change_metric(embedding_metric, metric_coords, true, false);
    }

    // build the relaxed constraints
    std::vector<std::pair<int, int>> relaxed_edges = compute_relaxed_edges(relaxed_corners, dirichlet_metric, vtx_reindex, V_map, F_cut);
    AngleConstraintMatrixRelaxer relaxer;
    MatrixX relaxed_angle_constraint_system = relaxer.run(dirichlet_metric, relaxed_edges);
    dirichlet_metric.set_angle_constraint_system(relaxed_angle_constraint_system);

    // initialize metric for optimization
    opt_dirichlet_metric = dirichlet_metric;
    opt_dirichlet_metric.change_metric(embedding_metric, regularization_factor * metric_coords, true, false);
}

void make_minimal_forest();

void AlignedMetricGenerator::optimize_full(const NewtonParameters& alg_params)
{
    // make sure using full constraints
    opt_dirichlet_metric.use_relaxed_system = false;

    // optimize the metric to satisfy the constraints, in the full metric space (as
    // optimize_metric_angles), keeping the log of the last iteration
    MatrixX identity = id_matrix(opt_dirichlet_metric.n_reduced_coordinates());
    auto opt_marked_metric =
        optimize_subspace_metric_angles_log(opt_dirichlet_metric, identity, alg_params, full_newton_log);
    opt_metric_coords = opt_marked_metric.get_metric_coordinates();
    opt_dirichlet_metric.change_metric(opt_dirichlet_metric, opt_metric_coords);
}

void AlignedMetricGenerator::reset_to_zero_coordinates()
{
    VectorX zero_coords = VectorX::Zero(dirichlet_metric.get_metric_coordinates().size());
    opt_dirichlet_metric = dirichlet_metric;
    opt_dirichlet_metric.change_metric(embedding_metric, zero_coords, true, false);
    full_newton_log = Holonomy::NewtonLog();
}

void AlignedMetricGenerator::optimize_relaxed(const NewtonParameters& alg_params)
{
    opt_dirichlet_metric.use_relaxed_system = true;

    // optimize the metric to satisfy the constraints
    auto opt_marked_metric = optimize_relaxed_angles(opt_dirichlet_metric, alg_params);
    opt_metric_coords = opt_marked_metric.get_metric_coordinates();
    opt_dirichlet_metric.change_metric(opt_dirichlet_metric, opt_metric_coords);
}

Scalar AlignedMetricGenerator::compute_error() const
{
    return opt_dirichlet_metric.max_constraint_error();
}

int AlignedMetricGenerator::count_unsatisfied_cone_angles(Scalar tolerance) const
{
    return Penner::count_unsatisfied_cone_angles(opt_dirichlet_metric, tolerance);
}

Eigen::MatrixXd AlignedMetricGenerator::get_metric() const
{
    return transfer_halfedge_function_to_corner(
        opt_dirichlet_metric,
        vtx_reindex,
        V_map,
        F,
        opt_dirichlet_metric.get_metric_coordinates());
}

void AlignedMetricGenerator::view_constraints() const
{
    int num_ind_vertices = dirichlet_metric.n_ind_vertices();
    VectorX independent = VectorX::Zero(num_ind_vertices);
    VectorX Th_hat;
    convert_std_to_eigen_vector(dirichlet_metric.Th_hat, Th_hat);
    for (int i = 0; i < num_ind_vertices; ++i)
    {
        if (dirichlet_metric.fixed_dof[i]) independent[i] = 1.;
    }
    view_independent_vertex_function(
        dirichlet_metric,
        vtx_reindex,
        V_cut,
        Th_hat,
        "Th_hat",
        false
    );
    view_independent_vertex_function(
        dirichlet_metric,
        vtx_reindex,
        V_cut,
        independent,
        "independent vertices"
    );
}


bool AlignedMetricGenerator::needs_high_precision(
    const Eigen::MatrixXd& V_l,
    const Eigen::MatrixXi& F_l,
    const Eigen::MatrixXd& uv_l,
    const Eigen::MatrixXi& FT_l) const
{
    if (!high_precision_fallback) return false;
    if (matrix_contains_nan(uv_l) || matrix_contains_nan(V_l)) {
        spdlog::warn("double precision layout has NaN coordinates");
        return true;
    }

    auto [uv_length_error, uv_angle_error, uv_length, uv_angle] =
        Holonomy::compute_seamless_error(F_l, uv_l, FT_l);
    int num_inverted = count_inverted_triangles(uv_l, FT_l);
    Scalar length_error = uv_length_error.maxCoeff();
    if ((num_inverted > 0) || (length_error > length_error_threshold)) {
        spdlog::warn(
            "double precision layout has {} inverted triangles and seam length error {}",
            num_inverted,
            length_error);
        return true;
    }

    // check for axis alignment
    Scalar angle_error = uv_angle_error.maxCoeff();
    if (is_axis_aligned && (angle_error > 1e-10)) {
        spdlog::warn(
            "double precision layout has axis alignment error {}",
            angle_error);
        return true;
    }

    return false;
}

void AlignedMetricGenerator::parameterize(bool use_high_precision, bool use_uniform_bc)
{
    used_high_precision = use_high_precision;
    Eigen::MatrixXd V_o, uv_o;
    Eigen::MatrixXi F_o, FT_o;
    std::vector<int> fn_to_f;
    std::vector<std::pair<int, int>> endpoints;

    // parameterize the cut mesh in low precision
    if (use_high_precision) {
#ifndef WITH_MPFR
        throw std::runtime_error(
            "the double precision parametrization is not accurate enough and the high precision "
            "fallback needs MPFR; build with USE_MULTIPRECISION_OVERLAY=ON");
#else
        mpfr::mpreal::set_default_prec(100);
        std::tie(V_o, F_o, uv_o, FT_o, fn_to_f, endpoints) = parameterize_cut_mesh<mpfr::mpreal>(
            embedding_metric,
            dirichlet_metric,
            opt_dirichlet_metric,
            V_cut,
            vtx_reindex,
            face_reindex,
            use_uniform_bc,
            "./");
#endif
    }
    else
    {
        std::tie(V_o, F_o, uv_o, FT_o, fn_to_f, endpoints) = parameterize_cut_mesh<Scalar>(
            embedding_metric,
            dirichlet_metric,
            opt_dirichlet_metric,
            V_cut,
            vtx_reindex,
            face_reindex,
            use_uniform_bc,
            "./");
    }

    // if using low precision, check if sufficiently accurate
    if ((!use_high_precision) && needs_high_precision(V_o, F_o, uv_o, FT_o))
    {
        spdlog::warn("Falling back to high precision");
        return parameterize(true, use_uniform_bc);
    }

    // get fetaure edges in the cut mesh
    Eigen::MatrixXi F_o_is_feature = generate_overlay_cut_mask(F_o, endpoints, F_cut, F_is_feature);
    Eigen::MatrixXi F_o_is_hard_feature =
        generate_overlay_cut_mask(F_o, endpoints, F_cut, F_is_hard_feature);
    Eigen::MatrixXi F_o_is_soft_feature =
        generate_overlay_cut_mask(F_o, endpoints, F_cut, F_is_soft_feature);

    // align the mesh to the hard features and to the mesh boundary, which is aligned like them
    // (the cut mesh faces and corners are those of the mesh)
    Eigen::MatrixXi F_o_is_aligned = F_o_is_hard_feature;
    Eigen::MatrixXi F_is_boundary = compute_boundary_mask(F);
    if (F_is_boundary.any()) {
        Eigen::MatrixXi F_o_is_boundary =
            generate_overlay_cut_mask(F_o, endpoints, F_cut, F_is_boundary);
        F_o_is_aligned = F_o_is_aligned.cwiseMax(F_o_is_boundary);
    }
    uv_o = align_to_hard_features(uv_o, FT_o, F_o_is_aligned);
    //Holonomy::view_seamless_parameterization(V_o, F_o, uv_o, FT_o, "overlay mesh", true);

    // stitch mesh together
    auto [V_s, F_s, uv_s, FT_s, fn_to_f_s, endpoints_s, F_s_is_feature] =
        stitch_cut_overlay(V_o, F_o, uv_o, FT_o, fn_to_f, endpoints, F_o_is_feature, V_map, use_uniform_bc);

    // simplify mesh using minimal refinement
    bool simplify = true;
    if (simplify)
    {
        //Optimization::view_triangulation(V_s, F_s, fn_to_f_s, endpoints_s, "stitched mesh");
        RefinementMesh refinement_mesh(V_s, F_s, uv_s, FT_s, fn_to_f_s, endpoints_s);
        refinement_mesh.refine_mesh();
        refinement_mesh.simplify_mesh();
        refinement_mesh.get_VF_mesh(V_r, F_r, uv_r, FT_r, fn_to_f_r, endpoints_r);
    }
    else {
        std::tie(V_r, F_r, uv_r, FT_r, fn_to_f_r, endpoints_r) = std::tie(V_s, F_s, uv_s, FT_s, fn_to_f_s, endpoints_s);
    }

    // check error and fallback to high precision if high
    // if using low precision, check if sufficiently accurate
    if ((!use_high_precision) && needs_high_precision(V_r, F_r, uv_r, FT_r))
    {
        spdlog::warn("Falling back to high precision");
        return parameterize(true, use_uniform_bc);
    }

    // refine feature and misaligned edges
    Eigen::MatrixXi F_r_is_feature = generate_overlay_cut_mask(F_r, endpoints_r, F, F_is_feature);
    auto feature_corners = compute_mask_corners(F_r_is_feature);
    auto full_feature_face_edges = compute_face_edges_from_corners(F_r, feature_corners);
    if (is_axis_aligned)
    {
        std::tie(feature_edges_r, misaligned_edges_r) = prune_misaligned_face_edges(uv_r, FT_r, full_feature_face_edges, 1e-10);
    }
    else
    {
        feature_edges_r = full_feature_face_edges;
        misaligned_edges_r.clear();
    }

    // refine frame field, if there is one
    if (has_field)
    {
        std::tie(reference_field_r, theta_r, kappa_r, period_jump_r) = Field::refine_frame_field(
            F_r,
            FT_r,
            fn_to_f_r,
            endpoints_r,
            F,
            reference_field,
            theta,
            kappa,
            period_jump);
    }

    // mark mesh as parameterized
    parameterized = true;
}

std::tuple<
    Eigen::MatrixXd,
    Eigen::MatrixXi,
    Eigen::MatrixXd,
    Eigen::MatrixXi,
    std::vector<int>,
    std::vector<std::pair<int, int>>>
AlignedMetricGenerator::get_parameterization()
{
    // do paramaterization if not done yet
    if (!parameterized) parameterize();

    return std::make_tuple(V_r, F_r, uv_r, FT_r, fn_to_f_r, endpoints_r);
}

std::tuple<
    Eigen::MatrixXd,
    Eigen::VectorXd,
    Eigen::MatrixXd,
    Eigen::MatrixXi>
    AlignedMetricGenerator::get_refined_field()
{
    if (!has_field) {
        throw std::runtime_error("no refined field: the metric was generated from target angles");
    }

    // do paramaterization if not done yet
    if (!parameterized) parameterize();

    return std::make_tuple(reference_field_r, theta_r, kappa_r, period_jump_r);
}

std::tuple<std::vector<FaceEdge>, std::vector<FaceEdge>>
AlignedMetricGenerator::get_refined_features()
{
    // do paramaterization if not done yet
    if (!parameterized) parameterize();

    return std::make_tuple(feature_edges_r, misaligned_edges_r);
}


Eigen::MatrixXd generate_feature_aligned_metric(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const std::vector<VertexEdge>& feature_edges,
    const std::vector<VertexEdge>& hard_feature_edges,
    const Eigen::MatrixXd& reference_field,
    const Eigen::VectorXd& theta,
    const Eigen::MatrixXd& kappa,
    const Eigen::MatrixXi& period_jump,
    const NewtonParameters& alg_params)
{
    // use utility class
    MarkedMetricParameters marked_metric_params;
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
    aligned_metric_generator.optimize_relaxed(alg_params);
    
    return aligned_metric_generator.get_metric();
}


} // namespace Feature
} // namespace Penner
