// This file is part of penner, a constrained parametrization library.
//
// Copyright (C) 2026 Ryan Capouellez <rjcapouellez@gmail.com>
//
// SPDX-License-Identifier: MIT
// Licensed under the MIT License: see the LICENSE file at the root of the repository.

#pragma once

#include "feature/dirichlet/dirichlet_penner_cone_metric.h"
#include "feature/feature/features.h"

/**
 * @brief Data structure with limited support to refine the faces and edges of a mesh for feature alignment.
 * 
 * Only intended for use with the limited mesh refinement needed for ensuring the validity
 * of the feature alignment problem, including refining faces with more than one feature edge,
 * and refining edges to ensure every facet component of the feature cut mesh has at least one adjacent
 * hard feature constraint
 * 
 */

namespace Penner {
namespace Feature {

class IntrinsicRefinementMesh
{
public:
    /**
     * @brief Construct a new Intrinsic Refinement Mesh object
     *
     * @param m: initial mesh for refinement
     *
     */
    IntrinsicRefinementMesh(const Mesh<Scalar>& m);

    virtual ~IntrinsicRefinementMesh() = default;

    /**
     * @brief Refine a given face by adding a new midpoint connected to all vertices.
     *
     * @param face_index: index of the face to refine
     * @return index of the new face midpoint
     */
    int refine_face(int face_index);

    /**
     * @brief Refined a given halfedge (and its pair) by adding a midpoint.
     *
     * @param halfedge_index: halfedge index of the edge to refine
     * @return index of the new edge midpoint
     */
    int refine_halfedge(int halfedge_index);

    /**
     * @brief Refine all faces with all vertices on the boundary.
     *
     */
    void refine_spanning_faces();

    /**
     * @brief Generate an embedding of the refined mesh from the original mesh embedding.
     *
     * Use average midpoint for refined faces and edges.
     *
     * WARNING: Currently assumes that refinement is simple, meaning only edges or faces
     * are refined (not both), and no edge or face is refined multiple times.
     *
     * @param V: original mesh vertices
     * @param vtx_reindex: reindexing of the halfedge mesh vertices
     * @return refined mesh vertices
     * @return refined mesh faces
     */
    std::tuple<Eigen::MatrixXd, Eigen::MatrixXi> generate_mesh(
        const Eigen::MatrixXd& V,
        const std::vector<int>& vtx_reindex) const;

    /**
     * @brief View the refined mesh
     *
     * @param V: original mesh vertices
     * @param vtx_reindex: reindexing of the halfedge mesh vertices
     */
    void view_refined_mesh(const Eigen::MatrixXd& V, const std::vector<int>& vtx_reindex) const;

    /**
     * @brief Get the mesh object
     *
     * @return reference to the mesh
     */
    Mesh<Scalar>& get_mesh() { return m_mesh; }
    const Mesh<Scalar>& get_mesh() const { return m_mesh; }

    /**
     * @brief Get the parent faces of the faces of the refined VF mesh.
     *
     * @return map from the faces of generate_mesh to the original mesh faces
     */
    std::vector<int> get_face_parent() const;

protected:
    int get_new_face();
    int get_new_vertex();
    std::pair<int, int> get_new_edge();
    int get_new_independent_vertex(int vi);
    int get_new_independent_vertex(int vi, int Rvi);

    Mesh<Scalar> m_mesh;
    std::map<int, std::pair<int, int>> m_endpoints;
    std::vector<int> m_face_parent;

private:
    virtual int refine_single_face(int face_index);
    virtual int refine_single_halfedge(int halfedge_index);
};

/**
 * @brief Refine all faces in a mesh with features that have more than one tagged feature edge.
 *
 * @param feature_finder: mesh with tagged features
 * @return refined vertex positions
 * @return refined face indices
 * @return refined feature edges
 * @return map from refined faces to parent faces
 */
std::tuple<Eigen::MatrixXd, Eigen::MatrixXi, std::vector<VertexEdge>, std::vector<int>> refine_corner_feature_faces(
    const FeatureFinder& feature_finder);

/**
 * @brief Refine halfedge to ensure all cut mesh feature components have one feature in the
 * feature forest (either spanning or minimal forest).
 * 
 * @param feature_finder: mesh with tagged features
 * @param use_minimal_forest: (optional) if true, use minimal feature forest instead of spanning tree
 * @return refined vertex positions
 * @return refined face indices
 * @return refined feature edges
 * @return refined feature forest edges (spanning or minimal)
 * @return map from refined faces to parent faces
 */
std::tuple<Eigen::MatrixXd, Eigen::MatrixXi, std::vector<VertexEdge>, std::vector<VertexEdge>, std::vector<int>>
refine_feature_components(const FeatureFinder& feature_finder, bool use_minimal_forest = false);

} // namespace Feature
} // namespace Penner