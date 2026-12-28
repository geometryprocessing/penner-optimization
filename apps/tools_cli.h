// Command line options for the tools in tools/tools.h. Every long option is
// also accepted under the options struct field name (e.g. --output_dir), which
// is the keyword argument name in penner.tools.
#pragma once

#include "tools/tools.h"

#include <CLI/CLI.hpp>
#include <spdlog/spdlog.h>

#include <exception>
#include <functional>

namespace Penner {
namespace Tools {

inline CLI::Option* add_log_level_option(CLI::App& app, std::string& log_level)
{
    return app.add_option("--log_level", log_level, "Level of logging")
        ->check(CLI::IsMember({"trace", "debug", "info", "warn", "error", "critical", "off"}));
}

inline void add_options(CLI::App& app, GenerateFieldOptions& o)
{
    app.add_option("--mesh", o.mesh, "Mesh file, relative to the input directory")->required();
    app.add_option("-i,--input,--input_dir", o.input_dir, "Input directory")
        ->check(CLI::ExistingDirectory)
        ->required();
    app.add_option("-o,--output,--output_dir", o.output_dir, "Output directory (created if missing)");
    app.add_option(
           "--method",
           o.method,
           "intrinsic: frame field (.ffield); nrosy: libigl N-RoSy field (.rosy, _Th_hat, _kappa_hat)")
        ->check(CLI::IsMember({"intrinsic", "nrosy"}));
    app.add_option(
           "--field_solver",
           o.field_solver,
           "Mixed-integer solver of the field: polysolve, or comiso (needs PENNER_WITH_GPL)")
        ->check(CLI::IsMember({"polysolve", "comiso"}));
    app.add_option(
        "--field_linear_solver",
        o.field_linear_solver,
        "Linear solver of the polysolve field solver (e.g. Eigen::AccelerateLDLT)");
    app.add_flag("--is_stl", o.is_stl, "Input is an stl mesh");
    add_log_level_option(app, o.log_level);
}

inline void add_options(CLI::App& app, ParametrizeSeamlessOptions& o)
{
    app.add_option("--mesh", o.mesh, "Mesh filepath")->check(CLI::ExistingFile)->required();
    app.add_option("--cones", o.cones, "Cone angle filepath")->check(CLI::ExistingFile);
    app.add_option("--field", o.field, "Rotation form, .ffield or .rosy field")
        ->check(CLI::ExistingFile);
    app.add_option("-o,--output,--output_dir", o.output_dir, "Output directory (created if missing)");
    app.add_option("--json", o.json, "JSON settings for uv optimization");
    app.add_flag(
        "--remove_loop_constraints",
        o.remove_loop_constraints,
        "Remove homology basis loop holonomy constraints");
    app.add_option("--max_itr", o.max_itr, "Upper bound for newton iterations")
        ->check(CLI::NonNegativeNumber);
    app.add_option("--error_eps", o.error_eps, "Error convergence threshold")
        ->check(CLI::NonNegativeNumber);
    app.add_option(
           "--solver",
           o.solver,
           "Newton linear solver (cholmod needs PENNER_WITH_GPL)")
        ->check(CLI::IsMember({"ldlt", "cholmod"}));
    app.add_flag("--use_initial_zero", o.use_initial_zero, "Use zero coordinates");
    app.add_flag("--use_free_cones", o.use_free_cones, "Let cones have free angles");
    app.add_flag("--optimize", o.optimize, "Optimize uv map for distortion and field alignment");
    app.add_option(
           "--max_triangle_quality",
           o.max_triangle_quality,
           "Maximum allowed triangle quality (0 for unbounded)")
        ->check(CLI::NonNegativeNumber);
    app.add_flag("--use_delaunay", o.use_delaunay, "Use Delaunay connectivity");
    app.add_flag("--fit_field", o.fit_field, "Fit new cross field");
    app.add_option(
           "--field_solver",
           o.field_solver,
           "Mixed-integer solver of the field: polysolve, or comiso (needs PENNER_WITH_GPL)")
        ->check(CLI::IsMember({"polysolve", "comiso"}));
    app.add_option(
        "--field_linear_solver",
        o.field_linear_solver,
        "Linear solver of the polysolve field solver (e.g. Eigen::AccelerateLDLT)");
    app.add_flag("--write_overlay", o.write_overlay, "Save full overlay without simplification");
    app.add_flag(
        "--write_field,!--no_write_field",
        o.write_field,
        "Write the frame field on the output mesh (if the input has one)");
    app.add_option("--output_suffix", o.output_suffix, "Output mesh is <mesh><suffix>.obj");
    app.add_flag("--show_parameterization", o.show_parameterization, "Show final paramaterization");
    app.add_flag("--show_field", o.show_field, "Show guiding cross field");
    add_log_level_option(app, o.log_level);
}

inline void add_options(CLI::App& app, GenerateAlignedFieldOptions& o)
{
    app.add_option("--mesh", o.mesh, "Input mesh")->check(CLI::ExistingFile)->required();
    app.add_option("-o,--output,--output_dir", o.output_dir, "Output directory (created if missing)");
    app.add_option(
        "--dihedral_angle",
        o.dihedral_angle,
        "Feature dihedral angle in degrees (negative for no features)");
    app.add_flag("--collapse_cones", o.collapse_cones, "Collapse nearby cones");
    app.add_flag(
        "--move_cones",
        o.move_cones,
        "Move nearby cones apart (before and, with --collapse_cones, after collapsing)");
    app.add_option(
           "--field_solver",
           o.field_solver,
           "Mixed-integer solver of the field: polysolve, or comiso (needs PENNER_WITH_GPL)")
        ->check(CLI::IsMember({"polysolve", "comiso"}));
    app.add_option(
        "--field_linear_solver",
        o.field_linear_solver,
        "Linear solver of the polysolve field solver (e.g. Eigen::AccelerateLDLT)");
    app.add_flag("--view", o.view, "Open viewer to show field");
    add_log_level_option(app, o.log_level);
}

inline void add_options(CLI::App& app, ParameterizeAlignedOptions& o)
{
    app.add_option("--name", o.name, "Mesh name (without obj suffix, e.g., fandisk)")->required();
    app.add_option("-i,--input,--input_dir", o.input_dir, "Input directory")
        ->check(CLI::ExistingDirectory)
        ->required();
    app.add_option("-o,--output,--output_dir", o.output_dir, "Output directory (created if missing)");
    app.add_option("--json", o.json, "JSON settings for uv optimization");
    app.add_flag(
        "--use_existing_field",
        o.use_existing_field,
        "Use precomputed field and features at the input directory");
    app.add_option(
        "--dihedral_angle",
        o.dihedral_angle,
        "Feature dihedral angle in degrees when generating the field");
    app.add_option(
           "--field_solver",
           o.field_solver,
           "Mixed-integer solver of the field: polysolve, or comiso (needs PENNER_WITH_GPL)")
        ->check(CLI::IsMember({"polysolve", "comiso"}));
    app.add_option(
        "--field_linear_solver",
        o.field_linear_solver,
        "Linear solver of the polysolve field solver (e.g. Eigen::AccelerateLDLT)");
    app.add_flag("--use_uniform_bc", o.use_uniform_bc, "Use uniform barycentric coordinates");
    app.add_flag(
        "--use_free_cones",
        o.use_free_cones,
        "Use free cones and remove holonomy constraints");
    app.add_flag("--optimize", o.optimize, "Optimize uv coordinates");
    app.add_flag("--show_field", o.show_field, "Show field constraints");
    app.add_flag("--show_parameterization", o.show_parameterization, "Show aligned parameterization");
    app.add_option(
           "--full_itr",
           o.full_itr,
           "Newton iterations with all (potentially unsatisfiable) constraints")
        ->check(CLI::NonNegativeNumber);
    app.add_option("--max_itr", o.max_itr, "Newton iterations of the relaxed optimization")
        ->check(CLI::NonNegativeNumber);
    app.add_flag(
        "--zero_fallback,!--no_zero_fallback",
        o.zero_fallback,
        "If the metric optimization does not converge, rerun it from zero metric coordinates "
        "with greedily pruned hard features (default: on)");
    app.add_option("--error_eps", o.error_eps, "Error convergence threshold")
        ->check(CLI::NonNegativeNumber);
    app.add_option("--solver", o.solver, "Solver to use for linear systems");
    app.add_flag(
        "--do_reduction,!--no_do_reduction",
        o.do_reduction,
        "Reduce line step size to bounded range for stability");
    app.add_flag(
        "--reset_lambda,!--no_reset_lambda",
        o.reset_lambda,
        "Start with lambda = lambda0 for each newton iteration");
    app.add_option(
           "--bound_norm_thres",
           o.bound_norm_thres,
           "Line step threshold to stop bounding the error norm")
        ->check(CLI::Number);
    app.add_option(
           "--checkpoint_frequency",
           o.checkpoint_frequency,
           "Number of iterations to wait between checkpoints (nonpositive for never)")
        ->check(CLI::Number);
    app.add_flag(
        "--error_log",
        o.error_log,
        "Write per-iteration Newton logs (iteration_*_log.csv) to the output directory");
    add_log_level_option(app, o.log_level);
}

/// Parse the command line into Options and run the tool; returns the exit code.
template <typename Options>
int run_tool_main(
    const std::string& description,
    void (*tool)(const Options&),
    int argc,
    char* argv[])
{
    CLI::App app{description};
    Options options;
    add_options(app, options);
    CLI11_PARSE(app, argc, argv);
    try {
        tool(options);
    } catch (const std::exception& e) {
        spdlog::error("{}", e.what());
        return 1;
    }
    return 0;
}

} // namespace Tools
} // namespace Penner
