#include "tools/pybind.h"

#ifdef PYBIND
#ifndef MULTIPRECISION

#include "tools/tools.h"

#include <pybind11/stl.h>

#include <string>

namespace py = pybind11;

namespace Penner {
namespace Tools {

namespace {

// Build an options struct from keyword arguments; the keywords are the field
// names, which are also the long command line option names.
template <typename Options>
Options options_from_kwargs(const py::kwargs& kwargs)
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
            PENNER_FIELD(ParameterizeAlignedOptions, log_level);
    add_field_list(
        parameterize_aligned_options,
        {"name", "input_dir", "output_dir", "json", "use_existing_field", "dihedral_angle",
         "field_solver", "field_linear_solver", "use_uniform_bc", "use_free_cones", "optimize", "show_field", "show_parameterization",
         "full_itr", "max_itr", "error_eps", "solver", "do_reduction", "reset_lambda",
         "bound_norm_thres", "checkpoint_frequency", "log_level"});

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
}

} // namespace Tools
} // namespace Penner

#endif
#endif
