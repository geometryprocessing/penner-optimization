// This file is part of penner, a constrained parametrization library.
//
// Copyright (C) 2026 Ryan Capouellez <rjcapouellez@gmail.com>
//
// SPDX-License-Identifier: MIT
// Licensed under the MIT License: see the LICENSE file at the root of the repository.

#pragma once

#include "feature/core/common.h"
#include "feature/dirichlet/dirichlet_penner_cone_metric.h"
#include "feature/feature/features.h"
#include "field/intrinsic_field.h"
#include "feature/core/vf_corners.h"
#include "holonomy/interface.h"

namespace Penner {
namespace Feature {

/**
 * @brief Generate a parametrization satisfying feature alignment constraints inferred
 * from dihedral angle based features and a smooth cross-field, optimized with a MIQ method 
 * 
 * The parametrization algorithm is based on a two-phase modified newton's method.
 * 
 * @param V: mesh vertices
 * @param F: mesh faces
 * @param field_params: (optional) parameters for field generation
 * @param alg_params: (optional) parameters for modified Newton method
 * @return parametrized VF mesh with uv coordinates
 * @return aligned feature edges
 * @return target feature edges that are not fully aligned
 * @return refined frame field
 */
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
    Field::FieldParameters field_params=Field::FieldParameters(),
    NewtonParameters alg_params=NewtonParameters());

/**
 * @brief Generate feature edges and a feature aligned cross field for a mesh.
 * 
 * Generating a feature aligned field that can be parametrized may require some moderate
 * refinement, so a refined mesh is also produced.
 * 
 * @param V: mesh vertices
 * @param F: mesh faces
 * @param field_params: (optional) parameters for cross field optimization
 * @return refined mesh vertices
 * @return refined mesh faces
 * @return feature edges to softly align to coordinate axes
 * @return feature edges to hard align to coordinate axes
 * @return per-face reference tangent direction matrix
 * @return offset angles of a representative cross field direction relative to the reference
 * @return per-corner rotation angle of the reference direction field across the opposite edge
 * @return per-corner period jump of the cross field across the opposite edge
 */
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
    Field::FieldParameters field_params=Field::FieldParameters());

/**
 * @brief Generate a parameterization aligned to given features and a cross field.
 * 
 * @param V: mesh vertices
 * @param F: mesh faces
 * @param feature_edges: feature edges to softly align to coordinate axes
 * @param hard_feature_edges: feature edges to hard align to coordinate axes
 * @param reference_field: per-face reference tangent direction matrix
 * @param theta: offset angles of a representative cross field direction relative to the reference
 * @param kappa: per-corner rotation angle of the reference direction field across the opposite edge
 * @param period_jump: per-corner period jump of the cross field across the opposite edge
 * @param alg_params: parameters for Newton method
 * @return parametrized VF mesh with uv coordinates
 * @return aligned feature edges
 * @return target feature edges that are not fully aligned
 * @return refined frame field
 */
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
    NewtonParameters alg_params=NewtonParameters());

/**
 * @brief Find features on a mesh with dihedral angle heuristics, and generate a refined
 * mesh suitable for seamless parameterization.
 * 
 * @param V: mesh vertices
 * @param F: mesh faces
 * @param use_minimal_forest: (optional) if true, use minimal feature forest instead of spanning tree
 * @param target_angle: (optional) dihedral angle for features
 * @return refined vertex positions
 * @return refined face indices
 * @return refined feature edges
 * @return refined feature forest edges (spanning or minimal)
 * @return map from refined faces to parent faces
 */
std::tuple<Eigen::MatrixXd, Eigen::MatrixXi, std::vector<VertexEdge>, std::vector<VertexEdge>, std::vector<int>> generate_refined_feature_mesh(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    bool use_minimal_forest=false,
    Scalar target_angle=60.);

/**
 * @brief Find an aligned cross field for a mesh cut along feature edges.
 * 
 * @param V_cut: cut mesh vertices
 * @param F_cut: cut mesh faces
 * @param V_map: vertex identifications in the cut mesh
 * @param collapse_cones: (optional) attempt to collapse nearby cones if true
 * @param move_cones: (optional) move nearby cones apart before collapsing (and again after
 * collapsing if collapse_cones is true)
 * @param field_params: (optional) field parameters; only the solver choice
 * (mixed_integer_solver and linear_solver) applies
 * @return base per-face reference tangent direction matrix
 * @return base offset angles of a representative cross field direction relative to the reference
 * @return base per-corner rotation angle of the reference direction field across the opposite edge
 * @return base per-corner period jump of the cross field across the opposite edge
 */
std::tuple<
    Eigen::MatrixXd,
    Eigen::VectorXd,
    Eigen::MatrixXd,
    Eigen::MatrixXi>
generate_refined_feature_field(
    const Eigen::MatrixXd& V_cut,
    const Eigen::MatrixXi& F_cut,
    const Eigen::VectorXi& V_map,
    bool collapse_cones=false,
    bool move_cones=false,
    const Field::FieldParameters& field_params=Field::FieldParameters());


/**
 * @brief Generate an intrinsic metric aligned to features and the given cross field.
 * 
 * @param V: mesh vertices
 * @param F: mesh faces
 * @param feature_edges: feature edges to softly align to coordinate axes
 * @param hard_feature_edges: feature edges to hard align to coordinate axes
 * @param reference_field: per-face reference tangent direction matrix
 * @param theta: offset angles of a representative cross field direction relative to the reference
 * @param kappa: per-corner rotation angle of the reference direction field across the opposite edge
 * @param period_jump: per-corner period jump of the cross field across the opposite edge
 * @param alg_params: parameters for Newton method
 * @return per-corner aligned metric coordinates corresponding to opposite halfedges
 */
Eigen::MatrixXd generate_feature_aligned_metric(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const std::vector<VertexEdge>& feature_edges,
    const std::vector<VertexEdge>& hard_feature_edges,
    const Eigen::MatrixXd& reference_field,
    const Eigen::VectorXd& theta,
    const Eigen::MatrixXd& kappa,
    const Eigen::MatrixXi& period_jump,
    const NewtonParameters& alg_params);

/**
 * @brief Generate a dirichlet metric from a VF mesh, cones, and rotation form with
 * fixed boundary length constraints
 *
 * @param V: mesh vertices
 * @param F: mesh faces
 * @param uv: mesh metric vertices
 * @param F_uv: mesh metric faces
 * @param Th_hat: per-vertex cone angles
 * @param rotation_form: per-halfedge rotation values
 * @param free_cones: list of cones to leave free
 * @param marked_mesh_params: (optional) parameters for the marked mesh construction
 * @return dirichlet metric
 * @return vertex reindexing from the halfedge to VF vertices
 */
std::tuple<DirichletPennerConeMetric, std::vector<int>> generate_dirichlet_metric(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const Eigen::MatrixXd& uv,
    const Eigen::MatrixXi& F_uv,
    const std::vector<Scalar>& Th_hat,
    const VectorX& rotation_form,
    std::vector<int> free_cones,
    MarkedMetricParameters marked_mesh_params);

/**
 * @brief Generate a dirichlet metric from a halfedge mesh and rotation form.
 *
 * @param m: mesh with metric and cones
 * @param rotation_form: per-halfedge rotation values
 * @param marked_mesh_params: (optional) parameters for the marked mesh construction
 * @return dirichlet metric
 */
DirichletPennerConeMetric generate_dirichlet_metric_from_mesh(
    const Mesh<Scalar>& m,
    const VectorX& rotation_form,
    MarkedMetricParameters marked_mesh_params);

/**
 * @brief Class to handle aligned metric generation with 
 * 
 */
class AlignedMetricGenerator
{
public:
    bool is_axis_aligned = true;

    // if true, parameterize redoes a double precision layout in high precision when it has
    // inverted uv triangles or a seam length error above length_error_threshold (axis aligned
    // layouts always fall back when their seam length or angle error is above 1e-10)
    bool high_precision_fallback = true;
    Scalar length_error_threshold = 1e-10;

    // true if the last parameterize used a high precision layout
    bool used_high_precision = false;

    AlignedMetricGenerator(
        const Eigen::MatrixXd& V_,
        const Eigen::MatrixXi& F_,
        const std::vector<VertexEdge>& feature_edges_,
        const std::vector<VertexEdge>& hard_feature_edges_,
        const Eigen::MatrixXd& reference_field_,
        const Eigen::VectorXd& theta_,
        const Eigen::MatrixXd& kappa_,
        const Eigen::MatrixXi& period_jump_,
        MarkedMetricParameters marked_metric_params,
        Scalar regularization_factor=1.,
        bool use_minimal_forest=false);

    /**
     * @brief Construct the generator from target angles instead of a cross field.
     *
     * Holonomy loop constraints are not determined by the angles, so this throws a
     * std::runtime_error unless marked_metric_params disables them: set remove_loop_constraints
     * to true, or both max_loop_constraints and max_boundary_constraints to 0.
     *
     * @param V_: mesh vertices
     * @param F_: mesh faces
     * @param feature_edges_: feature edges to softly align to coordinate axes
     * @param hard_feature_edges_: feature edges to hard align to coordinate axes
     * @param target_angles_: per-corner target angle (radians) of the whole sector (the corners
     * around a vertex between feature or boundary edges) containing the corner
     * @param marked_metric_params: parameters for the metric construction
     * @param regularization_factor: (optional) scale of the initial metric coordinates
     * @param use_minimal_forest: (optional) if true, greedily prune the hard features
     */
    AlignedMetricGenerator(
        const Eigen::MatrixXd& V_,
        const Eigen::MatrixXi& F_,
        const std::vector<VertexEdge>& feature_edges_,
        const std::vector<VertexEdge>& hard_feature_edges_,
        const Eigen::MatrixXd& target_angles_,
        MarkedMetricParameters marked_metric_params,
        Scalar regularization_factor=1.,
        bool use_minimal_forest=false);

    void make_minimal_forest();

    void optimize_full(const NewtonParameters& alg_params);

    /**
     * @brief Restart the optimization from zero metric coordinates, discarding any optimized
     * metric: the initial metric of the constructor with regularization_factor = 0.
     */
    void reset_to_zero_coordinates();

    void optimize_relaxed(const NewtonParameters& alg_params);

    Scalar compute_error() const;

    // number of constrained vertices of the optimized metric whose angle differs from its target
    // angle by more than tolerance; free cones (unconstrained vertices) are ignored
    int count_unsatisfied_cone_angles(Scalar tolerance) const;

    /**
     * @brief Get the number of Newton iterations performed by the last call to optimize_full.
     *
     * @return number of Newton iterations (0 if optimize_full has not been called)
     */
    int get_num_newton_iterations() const { return full_newton_log.num_iter; }
    void view_constraints() const;

    // get the output metric
    Eigen::MatrixXd get_metric() const;

    void parameterize(bool use_high_precision=false, bool use_uniform_bc=false);

    // get the output parameterization
    std::tuple<
        Eigen::MatrixXd,
        Eigen::MatrixXi,
        Eigen::MatrixXd,
        Eigen::MatrixXi,
        std::vector<int>,
        std::vector<std::pair<int, int>>>
    get_parameterization();

    // get the refined field on the output refined mesh with parameterization
    // throws a std::runtime_error if the generator was constructed from target angles
    std::tuple<
        Eigen::MatrixXd,
        Eigen::VectorXd,
        Eigen::MatrixXd,
        Eigen::MatrixXi>
    get_refined_field();

    std::tuple<std::vector<FaceEdge>, std::vector<FaceEdge>> get_refined_features();

private:
    // build the cut mesh and metrics from the input, with constraints from the field if has_field
    // is true and from the target angles otherwise
    void initialize(
        MarkedMetricParameters marked_metric_params,
        Scalar regularization_factor,
        bool use_minimal_forest);

    // true if a double precision layout is not accurate enough (see high_precision_fallback)
    bool needs_high_precision(
        const Eigen::MatrixXd& V_l,
        const Eigen::MatrixXi& F_l,
        const Eigen::MatrixXd& uv_l,
        const Eigen::MatrixXi& FT_l) const;

    bool parameterized;

    // input
    Eigen::MatrixXd V;
    Eigen::MatrixXi F;
    std::vector<VertexEdge> feature_edges;
    std::vector<VertexEdge> hard_feature_edges;
    Eigen::MatrixXd reference_field;
    Eigen::VectorXd theta;
    Eigen::MatrixXd kappa;
    Eigen::MatrixXi period_jump;
    Eigen::MatrixXd target_angles;
    bool has_field; // true if constructed from a field, false if from target angles

    // cut mesh
    Eigen::MatrixXd V_cut;
    Eigen::MatrixXi F_cut;
    Eigen::VectorXi V_map;
    Eigen::MatrixXi F_is_hard_feature, F_is_feature;
    Eigen::MatrixXi F_is_soft_feature;

    DirichletPennerConeMetric embedding_metric;
    DirichletPennerConeMetric dirichlet_metric;
    std::vector<int> vtx_reindex;
    std::vector<int> face_reindex;
    VectorX rotation_form;
    std::vector<Scalar> Th_hat;

    // optimized metric
    DirichletPennerConeMetric opt_dirichlet_metric;
    VectorX opt_metric_coords;
    Holonomy::NewtonLog full_newton_log; // log of the last iteration of optimize_full

    // refined parameterization
    Eigen::MatrixXd V_r;
    Eigen::MatrixXi F_r;
    Eigen::MatrixXd uv_r;
    Eigen::MatrixXi FT_r;
    std::vector<int> fn_to_f_r;
    std::vector<std::pair<int, int>> endpoints_r;

    // refined feature edges
    std::vector<FaceEdge> feature_edges_r, misaligned_edges_r;

    // refined cross field
    Eigen::MatrixXd reference_field_r;
    Eigen::VectorXd theta_r;
    Eigen::MatrixXd kappa_r;
    Eigen::MatrixXi period_jump_r;
};


} // namespace Feature
} // namespace Penner