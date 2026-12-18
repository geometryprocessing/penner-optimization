# Penner

Penner computes **seamless parametrizations** of triangle meshes: uv coordinates whose
checkerboard continues across every cut, up to a quarter turn, with cones of prescribed angles
and, optionally, **aligned to the mesh's sharp features**. It works with the mesh's metric in
**Penner coordinates**, where the constraints of a parametrization can be solved for robustly
by Newton's method, and refines the mesh where the result needs it.

<div>
<penner-viewer example="knob_aligned"></penner-viewer>
</div>

The left view is the input: the features found on the surface (green) and a cross field
aligned to them, with its singularities (spheres). The right view is the output: the
checkerboard of its uv coordinates, its seams (orange) and its cones. Drag to rotate; click
the viewer, then scroll to zoom (or pinch); the menu switches to the uv layout. More in the [gallery](gallery/index.md).

## What is in the repository

The code of four papers, brought together in one library with a Python module and command line
tools ([citing](about/citing.md)):

- **Conformal Ideal Delaunay** (SIGGRAPH Asia 2021): discrete conformal maps with prescribed
  cone angles, through Ideal Delaunay flips (`src/cid`).
- **Metric Optimization in Penner Coordinates** (SIGGRAPH Asia 2023): approximately isometric
  metrics with cone constraints.
- **Seamless Parametrization in Penner Coordinates** (SIGGRAPH 2024): constraints on the
  holonomy of a cross field, which make the parametrization seamless.
- **Feature-Aligned Parametrization in Penner Coordinates** (SIGGRAPH 2025): the features become
  isolines of the parametrization.

## Where to go

<div class="grid cards" markdown>

- **[Getting started](getting-started/index.md)**: build the library, install the Python
  module, run a first parametrization.
- **[Concepts](concepts/index.md)**: Penner coordinates, cones and holonomy, cross fields,
  seamless and feature-aligned constraints, the overlay, and the modules.
- **[Tutorials](tutorials/index.md)**: seamless and feature-aligned parametrization, in Python
  and on the command line.
- **[Reference](reference/index.md)**: every option of the tools, the Python API, and the C++
  API.

</div>

!!! note "Two builds"
    The default build contains no GPL code; it runs the tutorials, with cross fields rounded by
    polysolve's mixed-integer solver (MIT). `PENNER_WITH_GPL=ON` adds CoMISo, SuiteSparse, the uv
    optimization and MPFR ([installation](getting-started/installation.md#build-options)).
