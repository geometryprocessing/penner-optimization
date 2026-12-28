// Command line tools as library functions.
//
// Each tool reads its inputs from disk, runs one processing step and writes its
// outputs, exactly like the executable of the same name in apps/. The
// executables only parse their arguments into the options struct and call the
// function, and the Python bindings (penner.tools) call the same function with
// the same options, so both produce the same files.
//
// Each tool also has an in-memory version (at the end of this file): the same
// step on arrays, returning what the tool writes instead of writing files. The
// file tool reads its inputs, calls the same code and writes what it returns.
//
// Errors are reported by throwing std::runtime_error.
#pragma once

#include "util/common.h"

#include <Eigen/Core>

#include <optional>
#include <string>
#include <vector>

namespace Penner {
namespace Tools {

/// Options for generate_field: smooth cross field for a closed mesh.
struct GenerateFieldOptions
{
    std::string mesh; ///< mesh file, relative to input_dir
    std::string input_dir = "./";
    std::string output_dir = "./";
    /// "intrinsic": intrinsic frame field, writes <mesh>.obj and <mesh>.ffield.
    /// "nrosy": libigl N-RoSy field, writes <mesh>.obj, <mesh>.rosy, <mesh>_Th_hat (cone angles)
    /// and <mesh>_kappa_hat (rotation form), as consumed by parametrize_seamless.
    std::string method = "intrinsic";
    /// mixed-integer solver of the field: "polysolve" (MIT), or "comiso" in builds with
    /// PENNER_WITH_GPL
    std::string field_solver = "polysolve";
    /// polysolve linear solver of the "polysolve" field solver, e.g. Eigen::AccelerateLDLT
    std::string field_linear_solver = "Eigen::SimplicialLDLT";
    bool is_stl = false; ///< read an STL mesh and merge duplicate vertices
    std::string log_level = "debug";
};

/// Generate a cross field (see GenerateFieldOptions). The output name keeps the
/// directory part of options.mesh, so `--mesh ./a.obj` overwrites ./a.obj.
void generate_field(const GenerateFieldOptions& options);

/// Options for parametrize_seamless: seamless parametrization with prescribed
/// cones and rotation form.
struct ParametrizeSeamlessOptions
{
    std::string mesh; ///< input mesh file
    std::string cones; ///< cone angles (one per vertex); computed from the field if empty
    std::string field; ///< rotation form, .ffield or .rosy file; generated if empty
    std::string output_dir = "./";
    std::string json; ///< uv optimization settings (--optimize); built-in defaults if empty
    bool remove_loop_constraints = false;
    int max_itr = 500;
    double error_eps = 0.;
    // Newton linear solver: "ldlt" (Eigen) or "cholmod" (needs SuiteSparse). The
    // earlier parametrize_seamless app always used ldlt, whatever the build; cholmod's
    // supernodal factorization is GPL and its BLAS calls are not bitwise reproducible
    std::string solver = "ldlt";
    bool use_initial_zero = false;
    bool use_free_cones = false;
    bool optimize = false; ///< symmetric Dirichlet uv optimization (needs USE_UV_OPTIMIZATION)
    double max_triangle_quality = 0.;
    bool use_delaunay = false;
    bool fit_field = false;
    std::string field_solver = "polysolve"; ///< mixed-integer solver of a generated field, as in generate_field
    std::string field_linear_solver = "Eigen::SimplicialLDLT"; ///< its linear solver, as in generate_field
    bool write_overlay = false; ///< also write <mesh>_overlay.obj
    bool write_field = true; ///< also write <mesh>.ffield on the output mesh
    std::string output_suffix = "_param"; ///< output mesh is <mesh><suffix>.obj
    bool show_parameterization = false;
    bool show_field = false;
    std::string log_level = "info";
};

/// Writes <mesh><output_suffix>.obj (mesh with uv), <mesh>_fn_to_f_para (input
/// face of each output face), optimized_metric_coords and, if enabled,
/// <mesh>.ffield and <mesh>_overlay.obj.
void parametrize_seamless(const ParametrizeSeamlessOptions& options);

/// Options for generate_aligned_field: refine a mesh along sharp features and
/// generate a feature-aligned cross field.
struct GenerateAlignedFieldOptions
{
    std::string mesh; ///< input mesh file
    std::string output_dir = "./";
    double dihedral_angle = 60.; ///< feature dihedral angle in degrees; negative for no features
    bool collapse_cones = false; ///< collapse nearby cones
    bool move_cones = false; ///< move nearby cones apart (before and, with collapse_cones, after collapsing)
    std::string field_solver = "polysolve"; ///< mixed-integer solver of the field, as in generate_field
    std::string field_linear_solver = "Eigen::SimplicialLDLT"; ///< its linear solver, as in generate_field
    bool view = false;
    std::string log_level = "info";
};

/// Writes <mesh>.obj (refined mesh), <mesh>_features, <mesh>_hard_features,
/// <mesh>.ffield and <mesh>_fn_to_f_field (input face of each refined face).
void generate_aligned_field(const GenerateAlignedFieldOptions& options);

/// Options for parameterize_aligned: feature-aligned seamless parametrization.
struct ParameterizeAlignedOptions
{
    std::string name; ///< mesh name, read from <input_dir>/<name>.obj
    std::string input_dir = "./";
    std::string output_dir = "./";
    std::string json; ///< uv optimization settings (--optimize); built-in defaults if empty
    bool use_existing_field = false; ///< read <name>.ffield and feature files from input_dir
    double dihedral_angle = 60.; ///< feature angle when the field is generated here
    std::string field_solver = "polysolve"; ///< mixed-integer solver of a generated field, as in generate_field
    std::string field_linear_solver = "Eigen::SimplicialLDLT"; ///< its linear solver, as in generate_field
    bool use_uniform_bc = false;
    bool use_free_cones = false;
    bool optimize = false; ///< symmetric Dirichlet uv optimization (needs USE_UV_OPTIMIZATION)
    bool show_field = false;
    bool show_parameterization = false;
    int full_itr = 100; ///< Newton iterations with all (possibly unsatisfiable) constraints
    // Newton parameters for the relaxed solve (and, except max_itr, the full one)
    int max_itr = 500;
    double error_eps = 1e-10;
    std::string solver = "ldlt";
    bool do_reduction = true;
    bool reset_lambda = true;
    double bound_norm_thres = 1e-10;
    int checkpoint_frequency = 0;
    bool error_log = false; ///< write per-iteration Newton logs (iteration_*_log.csv) to output_dir
    /// if the metric optimization does not converge (error above error_eps), rerun it from zero
    /// metric coordinates with greedily pruned hard features, and use that result
    bool zero_fallback = true;
    std::string log_level = "info";
};

/// Writes <name>_opt.obj (mesh with uv and feature lines), <name>.ffield,
/// <name>_fn_to_f (face of the input mesh), <name>_fn_to_f_para (face of the
/// mesh before feature refinement; same as _fn_to_f with use_existing_field)
/// and <name>_uv_cone_corners.
void parameterize_aligned(const ParameterizeAlignedOptions& options);

// In-memory versions of the tools.
//
// Each takes the mesh, and the other inputs the file tool reads, as arrays, and returns the
// contents of the files the tool writes with the same options; it writes no files. The options
// struct is the tool's; the options that name files (the mesh, input and output directories,
// input files, output names) and is_stl, use_existing_field and checkpoint_frequency are not
// used. The log level applies during the call, and the previous level is restored after it.
//
// The values are those the tool's files give back when read: the files hold doubles with 17
// significant digits, which read back exactly, except frame field files (.ffield), which hold
// directions and angles with 17 decimal places. The frame fields returned here are rounded in
// the same way, so that passing one on (e.g. to parameterize_aligned) gives the results of the
// file tools.

/// A frame field, as a .ffield file holds it (see Field::load_frame_field): a reference direction
/// per face (#F x 3), the angle of the cross from it (#F), the rotation of the reference
/// directions across each face corner's opposite edge (#F x 3) and the period jumps (#F x 3).
struct FrameField
{
    Eigen::MatrixXd reference_field;
    Eigen::VectorXd theta;
    Eigen::MatrixXd kappa;
    Eigen::MatrixXi period_jump;
};

/// Outputs of generate_field: the mesh (<mesh>.obj) and, for method "intrinsic", frame_field
/// (<mesh>.ffield), or for "nrosy", rosy_field (<mesh>.rosy), kappa_hat and Th_hat.
struct GenerateFieldResult
{
    Eigen::MatrixXd V;
    Eigen::MatrixXi F;
    FrameField frame_field;
    Eigen::MatrixXd rosy_field; ///< one 3D direction per face
    VectorX kappa_hat; ///< rotation form: one angle per halfedge, 3 per face (<mesh>_kappa_hat)
    std::vector<Scalar> Th_hat; ///< cone angle per vertex (<mesh>_Th_hat)
    /// the problems the tool appends to <output_dir>/error_mesh_list, without the mesh name
    /// ("has boundary", "has inconsistent cones")
    std::vector<std::string> warnings;
};

/// generate_field on the mesh V, F (#V x 3 positions, #F x 3 triangles).
GenerateFieldResult generate_field(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const GenerateFieldOptions& options);

/// The field and cone angles of parametrize_seamless, as its --field and --cones files give them.
struct SeamlessFieldInput
{
    /// none: generate a frame field (as with no --field, or with fit_field); frame_field: a .ffield
    /// file; rosy_field: a .rosy file; rotation_form: a file of rotation form angles (_kappa_hat)
    enum class Kind { none, frame_field, rosy_field, rotation_form };
    Kind kind = Kind::none;
    FrameField frame_field;
    Eigen::MatrixXd rosy_field; ///< one 3D direction per face
    VectorX rotation_form; ///< one angle per halfedge, 3 per face
    /// cone angle per vertex (--cones); computed from the field when unset; not used with a
    /// frame field
    std::optional<std::vector<Scalar>> Th_hat;
};

/// Outputs of parametrize_seamless: the parametrized mesh (<mesh><output_suffix>.obj), the input
/// face of each of its faces (<mesh>_fn_to_f_para), the optimized metric coordinates
/// (optimized_metric_coords), and, if the tool writes them, the field on the parametrized mesh
/// (<mesh>.ffield; with write_field, unless the field is a rotation form) and the overlay mesh
/// (<mesh>_overlay.obj; with write_overlay).
struct ParametrizeSeamlessResult
{
    Eigen::MatrixXd V;
    Eigen::MatrixXi F;
    Eigen::MatrixXd uv;
    Eigen::MatrixXi FT;
    std::vector<int> fn_to_f;
    VectorX metric_coords;
    std::optional<FrameField> frame_field;
    bool has_overlay = false;
    Eigen::MatrixXd V_overlay;
    Eigen::MatrixXi F_overlay;
    Eigen::MatrixXd uv_overlay;
    Eigen::MatrixXi FT_overlay;
};

/// parametrize_seamless on the mesh V, F with the given field.
ParametrizeSeamlessResult parametrize_seamless(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const SeamlessFieldInput& field,
    const ParametrizeSeamlessOptions& options);

/// Outputs of generate_aligned_field: the refined mesh (<mesh>.obj), its feature edges
/// (<mesh>_features) and hard feature edges (<mesh>_hard_features) as #E x 2 vertex pairs, the
/// aligned field (<mesh>.ffield) and the input face of each refined face (<mesh>_fn_to_f_field).
/// The feature edges and field are what parameterize_aligned takes as existing ones.
struct GenerateAlignedFieldResult
{
    Eigen::MatrixXd V;
    Eigen::MatrixXi F;
    Eigen::MatrixXi feature_edges;
    Eigen::MatrixXi hard_feature_edges;
    FrameField frame_field;
    std::vector<int> fn_to_f;
};

/// generate_aligned_field on the mesh V, F.
GenerateAlignedFieldResult generate_aligned_field(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const GenerateAlignedFieldOptions& options);

/// Feature edges and a field for parameterize_aligned, as it reads them with use_existing_field.
struct AlignedFieldInput
{
    Eigen::MatrixXi feature_edges; ///< #E x 2 vertex pairs (<name>_features)
    Eigen::MatrixXi hard_feature_edges; ///< (<name>_hard_features)
    FrameField frame_field; ///< (<name>.ffield)
};

/// Outputs of parameterize_aligned: the parametrized mesh (<name>_opt.obj), its feature edges as
/// #E x 2 vertex pairs (the "l" lines of <name>_opt.obj), the field on it (<name>.ffield), the face
/// of the mesh V, F of each of its faces (<name>_fn_to_f), the face of the mesh before feature
/// refinement (<name>_fn_to_f_para; the same as fn_to_f with an existing field) and the corners
/// at uv cones (<name>_uv_cone_corners, #F x 3, 1 at a cone).
struct ParameterizeAlignedResult
{
    Eigen::MatrixXd V;
    Eigen::MatrixXi F;
    Eigen::MatrixXd uv;
    Eigen::MatrixXi FT;
    Eigen::MatrixXi feature_edges;
    FrameField frame_field;
    std::vector<int> fn_to_f;
    std::vector<int> fn_to_f_para;
    Eigen::MatrixXi uv_cone_corners;
};

/// parameterize_aligned on the mesh V, F: with the given feature edges and field (as with
/// use_existing_field), or, without them, with features and a field generated here (as without).
ParameterizeAlignedResult parameterize_aligned(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const std::optional<AlignedFieldInput>& field,
    const ParameterizeAlignedOptions& options);

} // namespace Tools
} // namespace Penner
