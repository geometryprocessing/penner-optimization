#include "tools/pybind.h"

#ifdef PYBIND
#ifndef MULTIPRECISION

#include "tools/tools.h"

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

namespace py = pybind11;

namespace Penner {
namespace Tools {

namespace {

// Build an options struct from keyword arguments; the keywords are the field
// names, which are also the long command line option names.
template <typename Options>
Options options_from_kwargs(const py::dict& kwargs)
{
    py::object options = py::cast(Options());
    for (auto item : kwargs) {
        std::string key = py::str(item.first);
        if (!py::hasattr(options, key.c_str())) {
            throw py::type_error("unexpected keyword argument '" + key + "'");
        }
        py::setattr(options, key.c_str(), item.second);
    }
    return options.cast<Options>();
}

template <typename Options>
void add_tool(
    py::module& m,
    const char* name,
    void (*tool)(const Options&),
    const char* doc)
{
    m.def(
        name,
        [tool](const Options& options) {
            py::gil_scoped_release release;
            tool(options);
        },
        py::arg("options"),
        doc);
    m.def(
        name,
        [tool](const py::kwargs& kwargs) {
            Options options = options_from_kwargs<Options>(kwargs);
            py::gil_scoped_release release;
            tool(options);
        },
        doc);
}

// list the option names of a bound options class
template <typename Class>
void add_field_list(Class& cls, std::vector<std::string> names)
{
    cls.def_property_readonly_static("fields", [names](py::object) { return names; });
}

// The options of an in-memory tool from its keyword arguments: the file tool's options, except
// those that name files (and the others the in-memory tools do not use).
template <typename Options>
Options array_options_from_kwargs(const py::dict& kwargs, const std::vector<std::string>& unused)
{
    for (auto item : kwargs) {
        std::string key = py::str(item.first);
        if (std::find(unused.begin(), unused.end(), key) != unused.end()) {
            throw py::type_error(
                "'" + key + "' is an option of the file tool only; the in-memory tool takes and "
                "returns arrays");
        }
    }
    return options_from_kwargs<Options>(kwargs);
}

// A mutable copy of keyword arguments, from which the array arguments are taken.
py::dict copy_kwargs(const py::kwargs& kwargs)
{
    py::dict copy;
    for (auto item : kwargs) copy[item.first] = item.second;
    return copy;
}

// Removes the keyword argument `name`; nothing if it is absent or None.
std::optional<py::object> take(py::dict& kwargs, const char* name)
{
    if (!kwargs.contains(name)) return std::nullopt;
    py::object value = kwargs[name];
    PyDict_DelItemString(kwargs.ptr(), name);
    if (value.is_none()) return std::nullopt;
    return value;
}

template <typename T>
T take_as(py::dict& kwargs, const char* name)
{
    std::optional<py::object> value = take(kwargs, name);
    try {
        return value->cast<T>();
    } catch (const py::cast_error&) {
        throw py::type_error(std::string("could not convert ") + name + " to an array");
    }
}

const char* const FRAME_FIELD_KEYS[] = {"reference_field", "theta", "kappa", "period_jump"};

// The frame field given as the keyword arguments reference_field, theta, kappa and period_jump
// (all four or none).
std::optional<FrameField> take_frame_field(py::dict& kwargs)
{
    int given = 0;
    for (const char* key : FRAME_FIELD_KEYS) {
        given += (kwargs.contains(key) && !kwargs[key].is_none());
    }
    if (given == 0) {
        for (const char* key : FRAME_FIELD_KEYS) take(kwargs, key);
        return std::nullopt;
    }
    if (given != 4) {
        throw py::type_error("a frame field is reference_field, theta, kappa and period_jump: give all four");
    }
    FrameField field;
    field.reference_field = take_as<Eigen::MatrixXd>(kwargs, "reference_field");
    field.theta = take_as<Eigen::VectorXd>(kwargs, "theta");
    field.kappa = take_as<Eigen::MatrixXd>(kwargs, "kappa");
    field.period_jump = take_as<Eigen::MatrixXi>(kwargs, "period_jump");
    return field;
}

template <typename T>
py::array_t<T> to_array(const std::vector<T>& values)
{
    return py::array_t<T>(values.size(), values.data());
}

void add_frame_field(py::dict& out, FrameField& field)
{
    out["reference_field"] = py::cast(std::move(field.reference_field));
    out["theta"] = py::cast(std::move(field.theta));
    out["kappa"] = py::cast(std::move(field.kappa));
    out["period_jump"] = py::cast(std::move(field.period_jump));
}

py::dict generate_field_arrays(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const py::kwargs& kwargs)
{
    GenerateFieldOptions options = array_options_from_kwargs<GenerateFieldOptions>(
        kwargs,
        {"mesh", "input_dir", "output_dir", "is_stl"});
    GenerateFieldResult result;
    {
        py::gil_scoped_release release;
        result = generate_field(V, F, options);
    }
    py::dict out;
    out["V"] = py::cast(std::move(result.V));
    out["F"] = py::cast(std::move(result.F));
    if (options.method == "intrinsic") {
        add_frame_field(out, result.frame_field);
    } else {
        out["rosy_field"] = py::cast(std::move(result.rosy_field));
        out["kappa_hat"] = py::cast(std::move(result.kappa_hat));
        out["Th_hat"] = to_array(result.Th_hat);
    }
    out["warnings"] = py::cast(result.warnings);
    return out;
}

py::dict parametrize_seamless_arrays(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const py::kwargs& kwargs)
{
    using Kind = SeamlessFieldInput::Kind;
    py::dict remaining = copy_kwargs(kwargs);
    SeamlessFieldInput input;
    std::optional<FrameField> frame_field = take_frame_field(remaining);
    bool has_rosy_field = remaining.contains("rosy_field") && !remaining["rosy_field"].is_none();
    bool has_kappa_hat = remaining.contains("kappa_hat") && !remaining["kappa_hat"].is_none();
    if (int(frame_field.has_value()) + int(has_rosy_field) + int(has_kappa_hat) > 1) {
        throw py::type_error(
            "give one field: a frame field (reference_field, theta, kappa, period_jump), "
            "rosy_field or kappa_hat");
    }
    if (frame_field) {
        input.kind = Kind::frame_field;
        input.frame_field = *frame_field;
    } else if (has_rosy_field) {
        input.kind = Kind::rosy_field;
        input.rosy_field = take_as<Eigen::MatrixXd>(remaining, "rosy_field");
    } else if (has_kappa_hat) {
        input.kind = Kind::rotation_form;
        input.rotation_form = take_as<Eigen::VectorXd>(remaining, "kappa_hat");
    }
    take(remaining, "rosy_field");
    take(remaining, "kappa_hat");
    if (remaining.contains("Th_hat") && !remaining["Th_hat"].is_none()) {
        if (input.kind != Kind::rosy_field && input.kind != Kind::rotation_form) {
            throw py::type_error("Th_hat (cone angles) goes with rosy_field or kappa_hat");
        }
        Eigen::VectorXd Th_hat = take_as<Eigen::VectorXd>(remaining, "Th_hat");
        input.Th_hat = std::vector<Scalar>(Th_hat.data(), Th_hat.data() + Th_hat.size());
    }
    take(remaining, "Th_hat");
    ParametrizeSeamlessOptions options = array_options_from_kwargs<ParametrizeSeamlessOptions>(
        remaining,
        {"mesh", "cones", "field", "output_dir", "output_suffix"});

    ParametrizeSeamlessResult result;
    {
        py::gil_scoped_release release;
        result = parametrize_seamless(V, F, input, options);
    }
    py::dict out;
    out["V"] = py::cast(std::move(result.V));
    out["F"] = py::cast(std::move(result.F));
    out["uv"] = py::cast(std::move(result.uv));
    out["FT"] = py::cast(std::move(result.FT));
    out["fn_to_f_para"] = to_array(result.fn_to_f);
    out["optimized_metric_coords"] = py::cast(std::move(result.metric_coords));
    if (result.frame_field) add_frame_field(out, *result.frame_field);
    if (result.has_overlay) {
        out["V_overlay"] = py::cast(std::move(result.V_overlay));
        out["F_overlay"] = py::cast(std::move(result.F_overlay));
        out["uv_overlay"] = py::cast(std::move(result.uv_overlay));
        out["FT_overlay"] = py::cast(std::move(result.FT_overlay));
    }
    return out;
}

py::dict generate_aligned_field_arrays(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const py::kwargs& kwargs)
{
    GenerateAlignedFieldOptions options =
        array_options_from_kwargs<GenerateAlignedFieldOptions>(kwargs, {"mesh", "output_dir"});
    GenerateAlignedFieldResult result;
    {
        py::gil_scoped_release release;
        result = generate_aligned_field(V, F, options);
    }
    py::dict out;
    out["V"] = py::cast(std::move(result.V));
    out["F"] = py::cast(std::move(result.F));
    out["feature_edges"] = py::cast(std::move(result.feature_edges));
    out["hard_feature_edges"] = py::cast(std::move(result.hard_feature_edges));
    add_frame_field(out, result.frame_field);
    out["fn_to_f_field"] = to_array(result.fn_to_f);
    return out;
}

py::dict parameterize_aligned_arrays(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const py::kwargs& kwargs)
{
    py::dict remaining = copy_kwargs(kwargs);
    std::optional<FrameField> frame_field = take_frame_field(remaining);
    bool has_features = remaining.contains("feature_edges") && !remaining["feature_edges"].is_none();
    bool has_hard_features =
        remaining.contains("hard_feature_edges") && !remaining["hard_feature_edges"].is_none();
    std::optional<AlignedFieldInput> input;
    if (frame_field || has_features || has_hard_features) {
        if (!(frame_field && has_features && has_hard_features)) {
            throw py::type_error(
                "an existing field is feature_edges, hard_feature_edges and a frame field "
                "(reference_field, theta, kappa, period_jump): give all of them, or none to "
                "generate them");
        }
        input.emplace();
        input->feature_edges = take_as<Eigen::MatrixXi>(remaining, "feature_edges");
        input->hard_feature_edges = take_as<Eigen::MatrixXi>(remaining, "hard_feature_edges");
        input->frame_field = *frame_field;
    }
    take(remaining, "feature_edges");
    take(remaining, "hard_feature_edges");
    ParameterizeAlignedOptions options = array_options_from_kwargs<ParameterizeAlignedOptions>(
        remaining,
        {"name", "input_dir", "output_dir", "use_existing_field", "checkpoint_frequency"});

    ParameterizeAlignedResult result;
    {
        py::gil_scoped_release release;
        result = parameterize_aligned(V, F, input, options);
    }
    py::dict out;
    out["V"] = py::cast(std::move(result.V));
    out["F"] = py::cast(std::move(result.F));
    out["uv"] = py::cast(std::move(result.uv));
    out["FT"] = py::cast(std::move(result.FT));
    out["feature_edges"] = py::cast(std::move(result.feature_edges));
    add_frame_field(out, result.frame_field);
    out["fn_to_f"] = to_array(result.fn_to_f);
    out["fn_to_f_para"] = to_array(result.fn_to_f_para);
    out["uv_cone_corners"] = py::cast(std::move(result.uv_cone_corners));
    return out;
}

// what the doc strings of the in-memory tools share
#define PENNER_ARRAYS_NOTE                                                                       \
    "Nothing is written to disk, and the input arrays are not modified. log_level applies "     \
    "during the call. Arrays are float64 (positions, uv coordinates, angles, directions) or "   \
    "int32 (indices, period jumps). The values are those the tool's files give back: frame "    \
    "fields are rounded to the 17 decimal places of a .ffield file, so that passing one on "    \
    "gives the results of the file tools."

} // namespace

void init_tools_pybind(py::module& m)
{
    py::module tools = m.def_submodule(
        "tools",
        "Command line tools as functions. Each takes keyword arguments named like the "
        "long command line options (or an options object) and writes the same files as "
        "the executable of the same name.");

#define PENNER_FIELD(Struct, name) .def_readwrite(#name, &Struct::name)

    auto generate_field_options =
        py::class_<GenerateFieldOptions>(tools, "GenerateFieldOptions")
            .def(py::init<>())
            PENNER_FIELD(GenerateFieldOptions, mesh)
            PENNER_FIELD(GenerateFieldOptions, input_dir)
            PENNER_FIELD(GenerateFieldOptions, output_dir)
            PENNER_FIELD(GenerateFieldOptions, method)
            PENNER_FIELD(GenerateFieldOptions, field_solver)
            PENNER_FIELD(GenerateFieldOptions, field_linear_solver)
            PENNER_FIELD(GenerateFieldOptions, is_stl)
            PENNER_FIELD(GenerateFieldOptions, log_level);
    add_field_list(
        generate_field_options,
        {"mesh", "input_dir", "output_dir", "method", "field_solver", "field_linear_solver",
         "is_stl", "log_level"});

    auto parametrize_seamless_options =
        py::class_<ParametrizeSeamlessOptions>(tools, "ParametrizeSeamlessOptions")
            .def(py::init<>())
            PENNER_FIELD(ParametrizeSeamlessOptions, mesh)
            PENNER_FIELD(ParametrizeSeamlessOptions, cones)
            PENNER_FIELD(ParametrizeSeamlessOptions, field)
            PENNER_FIELD(ParametrizeSeamlessOptions, output_dir)
            PENNER_FIELD(ParametrizeSeamlessOptions, json)
            PENNER_FIELD(ParametrizeSeamlessOptions, remove_loop_constraints)
            PENNER_FIELD(ParametrizeSeamlessOptions, max_itr)
            PENNER_FIELD(ParametrizeSeamlessOptions, error_eps)
            PENNER_FIELD(ParametrizeSeamlessOptions, solver)
            PENNER_FIELD(ParametrizeSeamlessOptions, use_initial_zero)
            PENNER_FIELD(ParametrizeSeamlessOptions, use_free_cones)
            PENNER_FIELD(ParametrizeSeamlessOptions, optimize)
            PENNER_FIELD(ParametrizeSeamlessOptions, max_triangle_quality)
            PENNER_FIELD(ParametrizeSeamlessOptions, use_delaunay)
            PENNER_FIELD(ParametrizeSeamlessOptions, fit_field)
            PENNER_FIELD(ParametrizeSeamlessOptions, field_solver)
            PENNER_FIELD(ParametrizeSeamlessOptions, field_linear_solver)
            PENNER_FIELD(ParametrizeSeamlessOptions, write_overlay)
            PENNER_FIELD(ParametrizeSeamlessOptions, write_field)
            PENNER_FIELD(ParametrizeSeamlessOptions, output_suffix)
            PENNER_FIELD(ParametrizeSeamlessOptions, show_parameterization)
            PENNER_FIELD(ParametrizeSeamlessOptions, show_field)
            PENNER_FIELD(ParametrizeSeamlessOptions, log_level);
    add_field_list(
        parametrize_seamless_options,
        {"mesh", "cones", "field", "output_dir", "json", "remove_loop_constraints", "max_itr",
         "error_eps", "solver", "use_initial_zero", "use_free_cones", "optimize", "max_triangle_quality",
         "use_delaunay", "fit_field", "field_solver", "field_linear_solver", "write_overlay",
         "write_field", "output_suffix",
         "show_parameterization", "show_field", "log_level"});

    auto generate_aligned_field_options =
        py::class_<GenerateAlignedFieldOptions>(tools, "GenerateAlignedFieldOptions")
            .def(py::init<>())
            PENNER_FIELD(GenerateAlignedFieldOptions, mesh)
            PENNER_FIELD(GenerateAlignedFieldOptions, output_dir)
            PENNER_FIELD(GenerateAlignedFieldOptions, dihedral_angle)
            PENNER_FIELD(GenerateAlignedFieldOptions, collapse_cones)
            PENNER_FIELD(GenerateAlignedFieldOptions, move_cones)
            PENNER_FIELD(GenerateAlignedFieldOptions, field_solver)
            PENNER_FIELD(GenerateAlignedFieldOptions, field_linear_solver)
            PENNER_FIELD(GenerateAlignedFieldOptions, view)
            PENNER_FIELD(GenerateAlignedFieldOptions, log_level);
    add_field_list(
        generate_aligned_field_options,
        {"mesh", "output_dir", "dihedral_angle", "collapse_cones", "move_cones", "field_solver",
         "field_linear_solver", "view", "log_level"});

    auto parameterize_aligned_options =
        py::class_<ParameterizeAlignedOptions>(tools, "ParameterizeAlignedOptions")
            .def(py::init<>())
            PENNER_FIELD(ParameterizeAlignedOptions, name)
            PENNER_FIELD(ParameterizeAlignedOptions, input_dir)
            PENNER_FIELD(ParameterizeAlignedOptions, output_dir)
            PENNER_FIELD(ParameterizeAlignedOptions, json)
            PENNER_FIELD(ParameterizeAlignedOptions, use_existing_field)
            PENNER_FIELD(ParameterizeAlignedOptions, dihedral_angle)
            PENNER_FIELD(ParameterizeAlignedOptions, field_solver)
            PENNER_FIELD(ParameterizeAlignedOptions, field_linear_solver)
            PENNER_FIELD(ParameterizeAlignedOptions, use_uniform_bc)
            PENNER_FIELD(ParameterizeAlignedOptions, use_free_cones)
            PENNER_FIELD(ParameterizeAlignedOptions, optimize)
            PENNER_FIELD(ParameterizeAlignedOptions, show_field)
            PENNER_FIELD(ParameterizeAlignedOptions, show_parameterization)
            PENNER_FIELD(ParameterizeAlignedOptions, full_itr)
            PENNER_FIELD(ParameterizeAlignedOptions, max_itr)
            PENNER_FIELD(ParameterizeAlignedOptions, error_eps)
            PENNER_FIELD(ParameterizeAlignedOptions, solver)
            PENNER_FIELD(ParameterizeAlignedOptions, do_reduction)
            PENNER_FIELD(ParameterizeAlignedOptions, reset_lambda)
            PENNER_FIELD(ParameterizeAlignedOptions, bound_norm_thres)
            PENNER_FIELD(ParameterizeAlignedOptions, checkpoint_frequency)
            PENNER_FIELD(ParameterizeAlignedOptions, error_log)
            PENNER_FIELD(ParameterizeAlignedOptions, zero_fallback)
            PENNER_FIELD(ParameterizeAlignedOptions, log_level);
    add_field_list(
        parameterize_aligned_options,
        {"name", "input_dir", "output_dir", "json", "use_existing_field", "dihedral_angle",
         "field_solver", "field_linear_solver", "use_uniform_bc", "use_free_cones", "optimize", "show_field", "show_parameterization",
         "full_itr", "max_itr", "error_eps", "solver", "do_reduction", "reset_lambda",
         "bound_norm_thres", "checkpoint_frequency", "error_log", "zero_fallback", "log_level"});

#undef PENNER_FIELD

    add_tool<GenerateFieldOptions>(
        tools,
        "generate_field",
        &generate_field,
        "Generate a cross field for a closed mesh (see the generate_field executable).");
    add_tool<ParametrizeSeamlessOptions>(
        tools,
        "parametrize_seamless",
        &parametrize_seamless,
        "Seamless parametrization with prescribed cones and rotation form.");
    add_tool<GenerateAlignedFieldOptions>(
        tools,
        "generate_aligned_field",
        &generate_aligned_field,
        "Refine a mesh along features and generate a feature-aligned cross field.");
    add_tool<ParameterizeAlignedOptions>(
        tools,
        "parameterize_aligned",
        &parameterize_aligned,
        "Feature-aligned seamless parametrization.");

    // the in-memory tools: arrays in, a dict of arrays out
    tools.def(
        "generate_field_arrays",
        &generate_field_arrays,
        py::arg("V"),
        py::arg("F"),
        "generate_field on arrays: a cross field for the closed mesh V (#V x 3), F (#F x 3).\n\n"
        "Options (keywords): method, field_solver, field_linear_solver and log_level, as for "
        "generate_field.\n\n"
        "Returns a dict with the contents of the files the tool writes:\n"
        "  V, F: the mesh (<mesh>.obj);\n"
        "  method 'nrosy': rosy_field (#F x 3, <mesh>.rosy), kappa_hat (3 #F, the rotation form, "
        "<mesh>_kappa_hat) and Th_hat (#V, the cone angles, <mesh>_Th_hat);\n"
        "  method 'intrinsic': reference_field, theta, kappa, period_jump (<mesh>.ffield);\n"
        "  warnings: the problems the tool records in error_mesh_list, e.g. 'has boundary'.\n\n"
        PENNER_ARRAYS_NOTE);
    tools.def(
        "parametrize_seamless_arrays",
        &parametrize_seamless_arrays,
        py::arg("V"),
        py::arg("F"),
        "parametrize_seamless on arrays: a seamless parametrization of the mesh V, F.\n\n"
        "The field (keywords), as the tool's --field file gives it: a frame field "
        "(reference_field, theta, kappa, period_jump; a .ffield), rosy_field (#F x 3; a .rosy) or "
        "kappa_hat (a rotation form, 3 #F angles); none, or fit_field=True, to generate a frame "
        "field. Th_hat (#V cone angles; the --cones file) may go with rosy_field or kappa_hat; "
        "the field's cones otherwise. The outputs of generate_field_arrays are these inputs.\n\n"
        "Options (keywords): those of parametrize_seamless but mesh, cones, field, output_dir and "
        "output_suffix.\n\n"
        "Returns a dict:\n"
        "  V, F, uv, FT: the parametrized mesh (<mesh><output_suffix>.obj);\n"
        "  fn_to_f_para: the input face of each face (<mesh>_fn_to_f_para);\n"
        "  optimized_metric_coords: the optimized metric coordinates;\n"
        "  with write_field (the default), unless the field is kappa_hat: reference_field, theta, "
        "kappa, period_jump, the field on the parametrized mesh (<mesh>.ffield);\n"
        "  with write_overlay: V_overlay, F_overlay, uv_overlay, FT_overlay (<mesh>_overlay.obj)."
        "\n\n" PENNER_ARRAYS_NOTE);
    tools.def(
        "generate_aligned_field_arrays",
        &generate_aligned_field_arrays,
        py::arg("V"),
        py::arg("F"),
        "generate_aligned_field on arrays: refine the mesh V, F along its features and generate "
        "a feature-aligned cross field.\n\n"
        "Options (keywords): those of generate_aligned_field but mesh and output_dir.\n\n"
        "Returns a dict:\n"
        "  V, F: the refined mesh (<mesh>.obj);\n"
        "  feature_edges, hard_feature_edges: #E x 2 vertex pairs (<mesh>_features, "
        "<mesh>_hard_features);\n"
        "  reference_field, theta, kappa, period_jump: the field (<mesh>.ffield);\n"
        "  fn_to_f_field: the input face of each refined face (<mesh>_fn_to_f_field).\n"
        "V, F, the feature edges and the field are what parameterize_aligned_arrays takes.\n\n"
        PENNER_ARRAYS_NOTE);
    tools.def(
        "parameterize_aligned_arrays",
        &parameterize_aligned_arrays,
        py::arg("V"),
        py::arg("F"),
        "parameterize_aligned on arrays: a feature-aligned seamless parametrization of the mesh "
        "V, F.\n\n"
        "An existing field (keywords; as with use_existing_field): feature_edges and "
        "hard_feature_edges (#E x 2 vertex pairs) and a frame field (reference_field, theta, "
        "kappa, period_jump), as generate_aligned_field_arrays returns them with the refined "
        "mesh. Without them, the features and field are generated (dihedral_angle, "
        "field_solver).\n\n"
        "Options (keywords): those of parameterize_aligned but name, input_dir, output_dir, "
        "use_existing_field and checkpoint_frequency.\n\n"
        "Returns a dict:\n"
        "  V, F, uv, FT: the parametrized mesh (<name>_opt.obj);\n"
        "  feature_edges: its feature edges, #E x 2 vertex pairs (the 'l' lines of "
        "<name>_opt.obj);\n"
        "  reference_field, theta, kappa, period_jump: the field on it (<name>.ffield);\n"
        "  fn_to_f: the face of V, F of each face (<name>_fn_to_f);\n"
        "  fn_to_f_para: the face of the mesh before feature refinement (<name>_fn_to_f_para; "
        "fn_to_f with an existing field);\n"
        "  uv_cone_corners: #F x 3, 1 at the corners at uv cones (<name>_uv_cone_corners).\n\n"
        PENNER_ARRAYS_NOTE);
#undef PENNER_ARRAYS_NOTE
}

} // namespace Tools
} // namespace Penner

#endif
#endif
