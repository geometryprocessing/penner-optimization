// Command line tools as library functions.
//
// Each tool reads its inputs from disk, runs one processing step and writes its
// outputs, exactly like the executable of the same name in apps/. The
// executables only parse their arguments into the options struct and call the
// function, and the Python bindings (penner.tools) call the same function with
// the same options, so both produce the same files.
//
// Errors are reported by throwing std::runtime_error.
#pragma once

#include <string>

namespace Penner {
namespace Tools {

/// Options for generate_field: smooth cross field for a closed mesh.
struct GenerateFieldOptions
{
    std::string mesh; ///< mesh file, relative to input_dir
    std::string input_dir = "./";
    std::string output_dir = "./";
    /// "intrinsic": intrinsic frame field, writes <mesh>.obj and <mesh>.ffield.
    /// "nrosy": libigl N-RoSy field, writes <mesh>.obj, <mesh>_Th_hat (cone angles)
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
    bool optimize = false; ///< symmetric Dirichlet uv optimization (needs USE_UV_OPTIMIZATION; closed meshes only)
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
    bool optimize = false; ///< symmetric Dirichlet uv optimization (needs USE_UV_OPTIMIZATION; closed meshes only)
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
    std::string log_level = "info";
};

/// Writes <name>_opt.obj (mesh with uv and feature lines), <name>.ffield,
/// <name>_fn_to_f (face of the input mesh), <name>_fn_to_f_para (face of the
/// mesh before feature refinement; same as _fn_to_f with use_existing_field)
/// and <name>_uv_cone_corners.
void parameterize_aligned(const ParameterizeAlignedOptions& options);

} // namespace Tools
} // namespace Penner
