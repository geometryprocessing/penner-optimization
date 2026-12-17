# Seamless parametrization

To lay a closed surface out in the plane, it has to be cut open: along the cuts, the **seams**,
each edge has two copies in the layout, one on each side. The parametrization is **seamless**
when the two copies of every seam edge differ by a rotation by a multiple of \(\pi/2\) and a
translation:

\[
u' = R^k\, u + t, \qquad R = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix},\ k \in \{0, 1, 2, 3\} .
\]

Then any square grid continues across the seam: its lines change direction by a quarter turn and
are shifted, but keep their spacing and meet at right angles.

![Across a seam, the two charts differ by a quarter turn and a translation](../assets/img/seamless-transition.svg)

The translations are not integers: the result is seamless, not an integer-grid map.

## From the constraints to the transitions

The layout of a flat metric is determined up to a rigid motion; what makes it seamless is the
rotation part of its transitions. Along a path from one copy of a seam edge to the other, the
transition's rotation is the path's holonomy, minus the turning the field prescribes. So if
the metric has

- the cone angles of the field's singularities, at every vertex, and
- the field's holonomy around each homology basis loop,

every closed path has the holonomy of the field, every transition rotates by a multiple of
\(\pi/2\), and the layout is seamless ([cones and holonomy](cones-and-holonomy.md)).
Edge lengths match across seams by construction: both copies are laid out from the same
metric.

## Newton's method

The constraints are \(|V| + 2g\) equations in the \(|E|\) Penner coordinates, about three times
as many unknowns: \(F(\lambda) = 0\), where \(F\) is the difference between the metric's
angles and holonomies and their targets. `parametrize_seamless` solves it with Newton's method:
each step is the least-norm solution of the linearized system, so the metric moves as little as
possible, and a line search halves the step until the error decreases. Edges are flipped to keep
the triangulation Delaunay. It stops when the largest angle error is below `--error_eps`, or
after `--max_itr` iterations.

![Newton's method on two meshes: the largest angle error per iteration](../assets/img/newton-convergence.svg)

The convergence on the genus 3 surface and on Big Guy of the [gallery](../gallery/index.md),
from `iteration_data_log.csv`. While the line search takes half steps, the error halves at
every iteration; the first full step brings it down to rounding error (iteration 26 on the genus 3
surface, 80 on Big Guy, after a plateau).

<div>
<penner-viewer example="bigguy_seamless" layout="3d-uv"></penner-viewer>
</div>

Big Guy's parametrization and its uv layout. In the gallery's runs, the largest mismatch between
the two copies of a seam edge is below \(10^{-7}\), in length (log ratio) and in angle (distance
of the rotation to a multiple of \(\pi/2\)), and no triangle is flipped.

## Options that change what is constrained

| Option | Effect |
|---|---|
| `--remove_loop_constraints` | No homology loop constraints: only the cones are prescribed. On a surface of genus > 0, the result is not seamless in general. |
| `--use_free_cones` | The cones' angles are free: no cone constraints. |
| `--use_initial_zero` | Start from zero Penner coordinates (every edge of length 1, every triangle equilateral) instead of the mesh's metric. |
| `--optimize` | After the parametrization, optimize the uv coordinates for the symmetric Dirichlet energy, keeping them seamless (`USE_UV_OPTIMIZATION`). |
