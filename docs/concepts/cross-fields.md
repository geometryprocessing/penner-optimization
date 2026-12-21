# Cross fields

A **cross field** assigns to each face four directions, a quarter turn apart. It is what a
seamless parametrization looks like locally: its isolines, the lines of the checkerboard, run
along the cross's directions. A smooth cross field, aligned with the surface's curvature or with
its features, is the guide the parametrization follows.

## Period jumps and singularities

Across an edge, a cross can be matched to its neighbour's in four ways. The **period jump** says
which: direction \(k\) on one side continues as direction \(k + p\) (mod 4) on the other. Going
around a vertex, the crosses turn by the vertex's curvature plus the period jumps' quarter turns;
when the total is not a full turn, the vertex is a **singularity** of the field, with index
\(\pm 1/4\), \(\pm 1/2\), ...: a cone of angle \(2\pi(1 - \text{index})\) for the parametrization.

![A cross field: two faces with their period jump, and singularities of index +1/4 and -1/4](../assets/img/cross-field.svg)

## What the parametrization takes from the field

- the **cone angles**, from its singularities ([cones](cones-and-holonomy.md));
- the **holonomy** of the homology basis loops, from the field's turning along them;
- the **rotation form**: for each edge, the rotation of the field across it (`kappa`, plus the
  period jump). It tells the parametrization how its directions turn from triangle to
  triangle.

These are the field's "holonomy signature". The field's directions themselves are not
constraints: the parametrization follows its topology, not its exact directions. The uv
optimization (`parametrize_seamless --optimize`) then improves the alignment.

## The field generators

| Tool | Field | Files |
|---|---|---|
| `generate_field --method intrinsic` | Smooth, aligned with the principal curvature directions. | `.ffield` |
| `generate_field --method nrosy` | libigl's N-RoSy field. | `.rosy`, `_Th_hat`, `_kappa_hat` |
| `generate_aligned_field` | Aligned with the features, which act as a boundary. | `.ffield` |

Each finds the field's angles and its integer period jumps together, a mixed-integer problem,
with [polysolve](https://github.com/polyfem/polysolve)'s mixed-integer solver (MIT): the greedy
rounding of Bommes et al., "Practical Mixed-Integer Optimization for Geometry Processing". The
intrinsic and aligned fields round the jumps so that no cone gets too small.
`--field_linear_solver` picks the linear solver it factorizes with (default
`Eigen::SimplicialLDLT`); in builds with `PENNER_WITH_GPL=ON`, `--field_solver comiso` rounds
with CoMISo instead ([installation](../getting-started/installation.md#build-options)). A field
can also come from elsewhere, as a `.ffield` file ([files](../getting-started/files.md#cross-fields)).

<div>
<penner-viewer example="knot1_seamless" hide="checker"></penner-viewer>
</div>

The knot's field, a cross on a sample of the faces: on the input (left) and carried over to the
output mesh (right). It has no singularity: the knot is a torus. Turn the checkerboard on to
compare the field with the parametrization's isolines.

## In the code

- `include/field/field/frame_field.h`, `intrinsic_field.h`: the field and its generation;
  `src/field/mixed_integer.h`: the polysolve mixed-integer solve and its cone rounding;
  `comiso.h`: the CoMISo interface (GPL).
- In Python: `penner.generate_frame_field(V, F, penner.FieldParameters())` returns
  `reference_field, theta, kappa, period_jump`; `penner.load_frame_field`,
  `penner.write_frame_field` read and write `.ffield` files.
