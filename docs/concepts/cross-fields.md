# Cross fields

A **cross field** assigns to each face four directions, a quarter turn apart. A smooth cross field, aligned with the surface's curvature or with its features, is the guide the parametrization follows.

## Period jumps and singularities

Across an edge, a cross can be matched to its neighbors in four ways. The **period jump** says which: direction \(k\) on one side continues as direction \(k + p\) (mod 4) on the other. Going around a vertex, the crosses may rotate by a number of quarter turns, in which case the vertex is a **singularity** of the field.

![A cross field: two faces with their period jump, and singularities of index +1/4 and -1/4](../assets/img/cross-field.svg)

## What the parametrization takes from the field

- the **cone angles**, from its singularities ([cones](cones-and-holonomy.md));
- the **holonomy** of the homology basis loops, from the field's turning along them;

These are the field's "holonomy signature". The field's directions themselves are not constraints: the parametrization follows its topology, not its exact directions. The uv optimization (`parametrize_seamless --optimize`) then improves the alignment.

## The field generators

| Tool | Field | Files |
|---|---|---|
| `generate_field --method intrinsic` | Smooth, aligned with the principal curvature directions. | `.ffield` |
| `generate_field --method nrosy` | libigl's N-RoSy field. | `.rosy`, `_Th_hat`, `_kappa_hat` |
| `generate_aligned_field` | Aligned with the features, which act as a boundary. | `.ffield` |
TODO: Scalable field

Each finds the field's angles and its integer period jumps together, a mixed-integer problem, with [polysolve](https://github.com/polyfem/polysolve)'s mixed-integer solver (MIT): the greedy rounding of Bommes et al., "Practical Mixed-Integer Optimization for Geometry Processing". The intrinsic and aligned fields round the jumps so that no cone gets too small. `--field_linear_solver` picks the linear solver it factorizes with (default `Eigen::SimplicialLDLT`); in builds with `PENNER_WITH_GPL=ON`, `--field_solver comiso` rounds with CoMISo instead ([installation](../getting-started/installation.md#build-options)). A field
can also come from elsewhere, as a `.ffield` file ([files](../getting-started/files.md#cross-fields)).

## In the code

- `include/field/field/frame_field.h`, `intrinsic_field.h`: the field and its generation;
