#include <igl/readOBJ.h>
#include "feature/interface.h"
#include "feature/core/io.h"
#include "feature/feature/error.h"
#include "field/frame_field.h"
#include "util/io.h"
#include "util.h"
#include "holonomy/core/viewer.h"
#include "feature/surgery/cut_metric_generator.h"
#include "util/vf_mesh.h"

#include <fstream>
#include <optional>
#include <stdexcept>

#include <CLI/CLI.hpp>
#include <nlohmann/json.hpp>
#include <igl/triangle_triangle_adjacency.h>
#include <igl/bounding_box_diagonal.h>
#include <igl/internal_angles.h>
#include <igl/doublearea.h>

#include "optimization/metric_optimization/uv_optimization.h"

#ifdef ENABLE_VISUALIZATION
#include "polyscope/surface_mesh.h"
#endif

using namespace Penner;
using namespace Penner::Field;
using namespace Penner::Optimization;
using namespace Penner::Holonomy;
using namespace Penner::Feature;

/**
 * @brief Parametrize a metric with only input features and cone locations. This will generally
 * not result in a seamless parametrization, and may fail if the features and cone placements
 * are incompatible.
 * 
 */

 Eigen::MatrixXi tag_cone_corners(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const Eigen::MatrixXd& uv,
    const Eigen::MatrixXi& FT,
    const std::vector<FaceEdge>& feature_face_edges
) {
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
    //Eigen::MatrixXi is_boundary = Eigen::MatrixXi::Zero(num_faces, 3);
    Eigen::VectorXi is_boundary = Eigen::VectorXi::Zero(num_vertices);
    for (int f = 0; f < num_faces; ++f) {
        for (int i = 0 ; i < 3; ++i)
        {
            int l = (i + 2) % 3;

            // mark feature edges
            if (is_feature(f, l))
            {
                //is_boundary(f, i) = 1;
                is_boundary(F(f, i)) = 1;
            }
            // union tips across edge otherwise
            else
            {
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
    for (int fijk = 0; fijk < num_faces; ++fijk)
    {
        for (int i = 0; i < 3; ++i)
        {
            int vi = set_index[3 * fijk + i];
            cone_angles[vi] += corner_angles(fijk, i);
        }
    }

    Eigen::MatrixXi vertex_indices(num_faces, 3);
    Eigen::MatrixXd halfedge_tip_angles = Eigen::MatrixXd::Zero(num_faces, 3);
    Eigen::MatrixXi is_cone = Eigen::MatrixXi::Zero(num_faces, 3);
    for (int f = 0; f < num_faces; ++f) {
        for (int i = 0 ; i < 3; ++i)
        {
            int h = 3 * f + i;
            int v = set_index[h];
            vertex_indices(f, i) = v;
            halfedge_tip_angles(f, i) += cone_angles[v];
        }
    }

    int num_uv_vertices = uv.rows();
    std::vector<bool> is_uv_cone(num_uv_vertices, false);
    Eigen::VectorXi is_uv_cone_mask = Eigen::VectorXi::Zero(num_uv_vertices);
    for (int f = 0; f < num_faces; ++f) {
        for (int i = 0 ; i < 3; ++i)
        {
            int v = F(f, i);
            int vt = FT(f, i);
            if ((!is_boundary[v]) && (!float_equal(halfedge_tip_angles(f, i), 2 * PI)))
            {
                is_cone(f, i) = 1;
                is_uv_cone[vt] = true;
                is_uv_cone_mask[vt] = 1;
            }
            else if ((is_boundary[v]) && (!float_equal(halfedge_tip_angles(f, i), PI)))
            {
                is_cone(f, i) = 1;
                is_uv_cone[vt] = true;
                is_uv_cone_mask[vt] = 1;
            }
        }
    }

#ifdef ENABLE_VISUALIZATION
    bool show_uv_cones = false;
    if (show_uv_cones)
    {
        polyscope::init();

        // closed mesh
        std::string mesh_handle = "mesh";
        polyscope::registerSurfaceMesh(mesh_handle, V, F);
        polyscope::getSurfaceMesh(mesh_handle)
            ->addHalfedgeScalarQuantity(
                "vertex indices",
                vertex_indices.transpose().reshaped())
            ->setEnabled(true);
        polyscope::getSurfaceMesh(mesh_handle)
            ->addHalfedgeScalarQuantity(
                "3D vertex indices",
                F.transpose().reshaped());
        polyscope::getSurfaceMesh(mesh_handle)
            ->addHalfedgeScalarQuantity(
                "cone angles",
                halfedge_tip_angles.transpose().reshaped());
        polyscope::getSurfaceMesh(mesh_handle)
            ->addVertexScalarQuantity(
                "is boundary",
                is_boundary.transpose().reshaped())
            ->setColorMap("coolwarm");
        polyscope::getSurfaceMesh(mesh_handle)
            ->addHalfedgeScalarQuantity(
                "is cone",
                is_cone.transpose().reshaped())
            ->setColorMap("coolwarm");

        // cut mesh along seams
        Eigen::MatrixXd V_cut;
        cut_mesh_along_parametrization_seams(V, F, uv, FT, V_cut);
        mesh_handle = "cut mesh";
        polyscope::registerSurfaceMesh(mesh_handle, V_cut, FT);
        polyscope::getSurfaceMesh(mesh_handle)
            ->addVertexScalarQuantity(
                "is uv cone",
                is_uv_cone_mask.transpose().reshaped())
            ->setEnabled(true);

        polyscope::show();
    }
#endif

    return is_cone;
}

// number of inverted (negative or NaN area) uv triangles, and the largest difference between the
// uv lengths of the two sides of a seam edge (NaN if a uv coordinate is NaN)
std::tuple<int, double> check_layout(const Eigen::MatrixXd& uv, const Eigen::MatrixXi& FT, const Eigen::MatrixXi& F)
{
    Eigen::VectorXd double_area;
    igl::doublearea(uv, FT, double_area);
    int num_inverted = 0;
    for (int fi = 0; fi < double_area.size(); ++fi) {
        if (!(double_area[fi] >= 0)) ++num_inverted;
    }

    auto [uv_length_error, uv_angle_error, uv_length, uv_angle] =
        Holonomy::compute_seamless_error(F, uv, FT);
    double max_length_error = 0.;
    for (int i = 0; i < uv_length_error.size(); ++i) {
        double error = (double)(uv_length_error[i]);
        if (!(error <= max_length_error)) max_length_error = error; // NaN propagates
        if (std::isnan(max_length_error)) break;
    }
    return std::make_tuple(num_inverted, max_length_error);
}

int main(int argc, char* argv[])
{
    spdlog::set_level(spdlog::level::info);

    // Get command line arguments
    CLI::App app{"Generate a feature aligned parametrization."};
    std::string mesh = "";
    std::string input_dir = "./";
    std::string output_dir = "./";
    std::string target_angle_dir = "";
    std::filesystem::path current_dir = std::filesystem::path(__FILE__).parent_path();
    std::filesystem::path input_json = current_dir / "symdir.json";
    bool use_uniform_bc = false;
    bool optimize = false;
    MarkedMetricParameters marked_metric_params;

    // Newton parameters: the defaults of this tool, which the command line options override
    NewtonParameters alg_params;
    alg_params.max_itr = 100;
    alg_params.error_eps = 1e-10;
    alg_params.solver = "ldlt";
    alg_params.do_reduction = true;
    spdlog::level::level_enum log_level = spdlog::level::info;

    // IO Parameters
    bool use_existing_field = false;
    bool collapse_cones = false;
    bool show_field = false;
    bool show_parameterization = false;
    double angle_tolerance = 1e-10;
    bool use_zero_fallback = true;
    bool use_free_cones = true;
    bool use_high_precision_fallback = true;
    double length_error_threshold = 1e-10;
    app.add_option("--name", mesh, "Mesh name (without obj suffix, e.g., fandisk)")->required();
    app.add_option("-i,--input", input_dir, "Input directory")->check(CLI::ExistingDirectory)->required();
    app.add_option("-o,--output", output_dir, "Output directory");
    auto* target_angle_option = app.add_option(
        "--target_angle_dir",
        target_angle_dir,
        "Directory of target angles, used instead of generating a cross field. <name>_target_angles "
        "has a line per mesh face with, for each corner, the target angle (radians) of the whole "
        "sector between feature or boundary edges containing it. By default, only the flat "
        "angles are constrained: use --no_free_cones to constrain them all")
        ->check(CLI::ExistingDirectory);
    app.add_flag("--collapse_cones", collapse_cones, "collapse cones to avoid nearby cones")
        ->excludes(target_angle_option);
    app.add_flag(
        "--use_free_cones,!--no_free_cones",
        use_free_cones,
        "Leave the angles of cones free, i.e., only constrain flat target angles (default: on)");
    app.add_flag("--use_uniform_bc", use_uniform_bc, "Use uniform barycentric coordinates");
    app.add_flag("--optimize", optimize, "Optimize uv coordinates");
    app.add_flag("--show_field", show_field, "Show field constraints")
        ->excludes(target_angle_option);
    app.add_flag("--show_parameterization", show_parameterization, "Show aligned parameterization");
    app.add_flag(
        "--error_log",
        alg_params.error_log,
        "Write per-iteration Newton logs (iteration_*_log.csv) to the output directory");
    app.add_option(
           "--angle_tolerance",
           angle_tolerance,
           "Largest cone angle error (radians) counted as correct, ignoring free cones")
        ->check(CLI::NonNegativeNumber);
    app.add_flag(
        "--zero_fallback,!--no_zero_fallback",
        use_zero_fallback,
        "If cone angles are still wrong after the optimization, rerun it from zero metric "
        "coordinates (default: on)");
    app.add_flag(
        "--high_precision_fallback",
        use_high_precision_fallback,
        "Redo the layout in high precision (needs MPFR) if the double precision layout has "
        "inverted triangles or seam length errors above --length_error_threshold");
    app.add_option(
           "--length_error_threshold",
           length_error_threshold,
           "Largest difference between the uv lengths of the two sides of a seam edge accepted "
           "by --high_precision_fallback")
        ->check(CLI::NonNegativeNumber);
    app.add_option("--log_level", log_level, "Level of logging")
        ->transform(CLI::CheckedTransformer(log_level_map, CLI::ignore_case));

    add_newton_parameters(app, alg_params);

    CLI11_PARSE(app, argc, argv);
    spdlog::set_level(log_level);
    std::filesystem::create_directory(output_dir);

    // create filepaths for input data
    std::string mesh_filename = join_path(input_dir, mesh + ".obj");
    std::string feature_filename = join_path(input_dir, mesh + "_features");

    // Get input mesh
    Eigen::MatrixXd V, uv, N;
    Eigen::MatrixXi F, FT, FN;
    spdlog::info("optimizing mesh at {}", mesh_filename);
    igl::readOBJ(mesh_filename, V, uv, N, F, FT, FN);

    // check if valid input
    if (V.rows() < 0)
    {
        spdlog::error("cannot parametrize empty mesh");
        return 1;
    }

    // Get features and field or target angles
    bool use_target_angles = !target_angle_dir.empty();
    Eigen::MatrixXd target_angles;
    std::vector<VertexEdge> feature_edges, hard_feature_edges;
    Eigen::MatrixXd reference_field;
    Eigen::VectorXd theta;
    Eigen::MatrixXd kappa;
    Eigen::MatrixXi period_jump;
    spdlog::info("loading feature edges");
    feature_edges = load_feature_edges(feature_filename);
    hard_feature_edges = feature_edges;
    FeatureFinder feature_finder(V, F);
    feature_finder.mark_features(feature_edges);
    auto[V_cut, F_cut, V_map, F_is_feature] = feature_finder.generate_feature_cut_mesh();
    if (use_target_angles)
    {
        std::string target_angle_filename = join_path(target_angle_dir, mesh + "_target_angles");
        spdlog::info("loading target angles from {}", target_angle_filename);
        target_angles = read_matrix(target_angle_filename);
        if (target_angles.rows() == 0) {
            spdlog::error("failed to read target angles from {}", target_angle_filename);
            return 1;
        }
    }
    else
    {
        std::tie(reference_field, theta, kappa, period_jump) = generate_refined_feature_field(V_cut, F_cut, V_map);
    }

    // collapse cones to prevent nearby cones
    if (collapse_cones)
    {
        // get halfedge metric
        MarkedMetricParameters field_metric_params = marked_metric_params;
        field_metric_params.use_log_length = true;
        CutMetricGenerator cut_metric_generator(V_cut, F_cut, field_metric_params, {});
        cut_metric_generator.set_fields(F_cut, reference_field, theta, kappa, period_jump);
        MarkedPennerConeMetric marked_metric;
        std::vector<int> vtx_reindex;
        std::vector<int> face_reindex;
        VectorX rotation_form;
        std::vector<Scalar> Th_hat;
        std::tie(marked_metric, vtx_reindex, face_reindex, rotation_form, Th_hat) = cut_metric_generator.get_union_metric(field_metric_params);

        // initialize field
        Penner::Field::IntrinsicNRosyField field_generator;
        field_generator.initialize(marked_metric);
        field_generator.set_field(marked_metric, vtx_reindex, F_cut, face_reindex, theta, kappa, period_jump);

        // collapse cones and get new field
        Eigen::VectorXi reference_corner(reference_field.rows());
        field_generator.collapse_nearby_cones(marked_metric);
        field_generator.get_field(marked_metric, vtx_reindex, F_cut, face_reindex, reference_corner, theta, kappa, period_jump);
    }
    if (show_field) view_cross_field(V, F, reference_field, theta, kappa, period_jump);

    // get optimized metric
    spdlog::info("projecting to feature constraints");
    alg_params.output_dir = output_dir;

    // Free cone configuration
    // TODO migrate some of this code to AlignedMetricGenerator
    marked_metric_params.use_free_cones = use_free_cones;
    marked_metric_params.max_boundary_constraints = 0;
    marked_metric_params.max_loop_constraints = 0;
    if (false) marked_metric_params.use_log_length = true;

    // build the metric from the target angles or the field
    std::optional<AlignedMetricGenerator> generator;
    try {
        if (use_target_angles) {
            generator.emplace(
                V,
                F,
                feature_edges,
                hard_feature_edges,
                target_angles,
                marked_metric_params);
        } else {
            generator.emplace(
                V,
                F,
                feature_edges,
                hard_feature_edges,
                reference_field,
                theta,
                kappa,
                period_jump,
                marked_metric_params);
        }
    } catch (const std::runtime_error& error) {
        spdlog::error("failed to build the metric: {}", error.what());
        return 1;
    }
    AlignedMetricGenerator& aligned_metric_generator = *generator;

    // run iterations of fully optimized method
    aligned_metric_generator.is_axis_aligned = false;
    aligned_metric_generator.optimize_full(alg_params);
    int num_unsatisfied_cones = aligned_metric_generator.count_unsatisfied_cone_angles(angle_tolerance);
    int first_num_iterations = aligned_metric_generator.get_num_newton_iterations();
    int first_num_unsatisfied_cones = num_unsatisfied_cones;

    // fallback: if the optimization did not converge, rerun it from zero metric coordinates and
    // use that result
    bool used_zero_fallback = false;
    if (use_zero_fallback && (num_unsatisfied_cones > 0)) {
        spdlog::warn(
            "{} constrained cone angles differ from their targets by more than {} after {} "
            "iterations; rerunning from zero metric coordinates",
            num_unsatisfied_cones,
            angle_tolerance,
            first_num_iterations);
        aligned_metric_generator.reset_to_zero_coordinates();
        aligned_metric_generator.optimize_full(alg_params);
        num_unsatisfied_cones = aligned_metric_generator.count_unsatisfied_cone_angles(angle_tolerance);
        used_zero_fallback = true;
    }
    if (num_unsatisfied_cones > 0) {
        spdlog::warn(
            "{} constrained cone angles differ from their targets by more than {}",
            num_unsatisfied_cones,
            angle_tolerance);
    } else {
        spdlog::info("all constrained cone angles are within {} of their targets", angle_tolerance);
    }

    // write the cone check to a json log now, so that it is there even if a later stage fails
    nlohmann::json log;
    log["mesh"] = mesh;
    log["angle_tolerance"] = angle_tolerance;
    log["num_cone_failures"] = num_unsatisfied_cones;
    log["num_iterations"] = aligned_metric_generator.get_num_newton_iterations();
    log["zero_fallback"] = used_zero_fallback;
    log["first_num_iterations"] = first_num_iterations;
    log["first_num_cone_failures"] = first_num_unsatisfied_cones;
    std::string log_filename = join_path(output_dir, mesh + "_log.json");
    auto write_log = [&]() {
        std::ofstream log_file(log_filename);
        log_file << log.dump(4) << std::endl;
    };
    write_log();

    // parametrize in double precision, and optionally redo the layout in high precision if it has
    // inverted triangles or inconsistent seam lengths
    aligned_metric_generator.high_precision_fallback = use_high_precision_fallback;
    aligned_metric_generator.length_error_threshold = length_error_threshold;
    aligned_metric_generator.parameterize(false, use_uniform_bc);
    bool used_high_precision = aligned_metric_generator.used_high_precision;
    int num_inverted;
    double max_length_error;
    {
        auto [V_l, F_l, uv_l, FT_l, fn_to_f_l, endpoints_l] = aligned_metric_generator.get_parameterization();
        std::tie(num_inverted, max_length_error) = check_layout(uv_l, FT_l, F_l);
    }
    if ((num_inverted > 0) || !(max_length_error <= length_error_threshold)) {
        spdlog::warn(
            "{} layout has {} inverted triangles and seam length error {}",
            used_high_precision ? "high precision" : "double precision",
            num_inverted,
            max_length_error);
    }
    log["high_precision_layout"] = used_high_precision;
    log["num_inverted_triangles"] = num_inverted;
    log["max_seam_length_error"] = std::isnan(max_length_error) ? nlohmann::json(nullptr)
                                                                : nlohmann::json(max_length_error);
    write_log();
    auto [V_r, F_r, uv_r, FT_r, fn_to_f_r, endpoints_r] = aligned_metric_generator.get_parameterization();
    auto [feature_face_edges, misaligned_edges] = aligned_metric_generator.get_refined_features();
    auto feature_edges_r = compute_face_edge_endpoints(feature_face_edges, F_r);
    auto misaligned_edges_r = compute_face_edge_endpoints(misaligned_edges, F_r);

    // with free cones, the parametrization does not prune misaligned features
    // (is_axis_aligned is false), so feature_edges_r holds all the feature edges, as edges of the
    // refined mesh: the input feature_edges are not, wherever the refinement split an edge

    // Optionally optimize parameterization 
    if (optimize)
    {
#if USE_UV_OPTIMIZATION
        std::ifstream js_in(input_json);
        nlohmann::json config = nlohmann::json::parse(js_in);
        config["model"] = mesh;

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

        // get field directions; without a field, use zeros, as the field is ignored below
        Eigen::MatrixXd Du = Eigen::MatrixXd::Zero(F_r.rows(), 3);
        Eigen::MatrixXd Dv = Eigen::MatrixXd::Zero(F_r.rows(), 3);
        if (!use_target_angles)
        {
            auto [reference_field_r, theta_r, kappa_r, period_jump_r] = aligned_metric_generator.get_refined_field();
            std::tie(Du, Dv) = comb_frame_field(V_r, F_r, uv_r, FT_r, reference_field_r, theta_r, period_jump_r);
        }
        SymDir::Parameters uv_param = SymDir::read_parameters(config);
        uv_param.alignment_weight = 0.; // ignore field for free cones
        uv_param.fix_boundary = true; // fix boundary if using free cones
        uv_r = optimize_aligned_parameterization(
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
        spdlog::warn("uv optimization disabled");
#endif
    }

    if (show_parameterization) view_seamless_parameterization(V_r, F_r, uv_r, FT_r, "refined mesh", true);

    std::string output_filename = join_path(output_dir, mesh+"_opt.obj");
    write_obj_with_uv(output_filename, V_r, F_r, uv_r, FT_r);
    write_mesh_edges(output_filename, feature_edges_r);
    output_filename = join_path(output_dir, mesh+"_fn_to_f");
    write_vector(fn_to_f_r, output_filename);

    // get uv cone vertices
    Eigen::MatrixXi is_cone_corner = tag_cone_corners(V_r, F_r, uv_r, FT_r, feature_face_edges);
    output_filename = join_path(output_dir, mesh+"_uv_cone_corners");
    write_integer_matrix(is_cone_corner, output_filename, " ");
}
