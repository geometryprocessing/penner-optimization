# Modules

The library is a set of CMake libraries, one per module, each with its headers in
`include/<module>/<module>/` and its sources in `src/<module>/`. `PENNER_LIBS` selects the modules
to build; the ones they depend on come with them.

![The modules, what each builds on, and their licenses](../assets/img/module-map.svg)

| Module | Namespace | What it does | Paper |
|---|---|---|---|
| Core: Util, Metric, Parametrization | `Penner` | Halfedge meshes with intrinsic metrics in Penner coordinates, their angles and constraints, conformal projection, layout, overlay refinement. | Metric Optimization |
| Field | `Penner::Field` | Cross fields: generation (rounded with polysolve's mixed-integer solver, or CoMISo) and file I/O. | Seamless |
| Optimization | `Penner::Optimization` | Metric optimization with cone constraints: energies, projection, the optimization loop; and the uv optimization's interface. | Metric Optimization |
| Holonomy | `Penner::Holonomy` | Dual loops, homology bases, rotation forms, cones, holonomy constraints, the Newton solver: seamless parametrization. | Seamless |
| Feature | `Penner::Feature` | Feature detection, refinement, aligned fields, alignment constraints and their relaxation. | Feature-Aligned |
| Resolution | `Penner::Resolution` | A hierarchical method for large meshes (`parametrize_scalable`), quad quality measures. Needs `USE_UV_OPTIMIZATION`. | |
| Tools | `Penner::Tools` | The command line tools as functions, called by the executables and by `penner.tools`, and their in-memory versions (`penner.tools.<tool>_arrays`). | |

Two libraries come from the papers' earlier repositories:

- `src/cid`, **Conformal Ideal Delaunay** (MIT): overlay meshes, Ideal Delaunay flips, layout and
  conformal maps. The core builds on it.
- `src/uv`, the **symmetric Dirichlet** uv optimization (MIT): only with `USE_UV_OPTIMIZATION`,
  since it solves with SuiteSparse's GPL modules.

The dashed boxes are only built with `PENNER_WITH_GPL=ON`: the GPL code, and the uv
optimization, which solves with SuiteSparse
([installation](../getting-started/installation.md#build-options),
[license](../about/license.md)).

## The Python module and the tools

`penner` is one module built from all the modules' bindings (`src/pybind.cpp` and
`src/<module>/pybind.cpp`); `penner.tools` holds the tools. The executables in `apps/` parse
their command line into the tools' options (`apps/tools_cli.h`) and call the same functions.

| Tool | Module | |
|---|---|---|
| `generate_field`, `parametrize_seamless` | Tools (Field, Holonomy) | [Seamless tutorial](../tutorials/seamless.md) |
| `generate_aligned_field`, `parameterize_aligned` | Tools (Feature) | [Feature-aligned tutorial](../tutorials/feature-aligned.md) |
| `optimize_metric` | Optimization, Field | Metric optimization with cone constraints |
| `symmetric_dirichlet` | `src/uv` | uv optimization of a seamless parametrization |
| `parametrize_scalable` | Resolution | The hierarchical method for large meshes |

The [tools reference](../reference/tools.md) lists the options of the first four, and the
[Python functions](../reference/python-functions.md) page every binding, by module.
