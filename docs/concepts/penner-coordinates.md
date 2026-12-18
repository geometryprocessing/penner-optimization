# Intrinsic metrics and Penner coordinates

## Metrics as edge lengths

A triangle mesh whose edges have lengths \(\ell_e\) is a surface on its own, whatever its
embedding: every triangle can be drawn from its three lengths, as long as they satisfy the
triangle inequality. Such an assignment is a **discrete metric**. The embedding gives one (the
edges' lengths in space); a parametrization is another, one that is flat: around every vertex
other than a cone the triangles' angles add up to a full turn, so that they can be laid out in
the plane without overlap or gap.

Penner's methods compute that second metric. The mesh's connectivity stays fixed while they
work, but the metric is **intrinsic**: it is not tied to the triangulation the mesh came with.
The same metric can be described on another triangulation of the same vertices, whose edges
are geodesics of the metric, and the methods change triangulation as they go, by **flips**.

## Penner coordinates

The coordinates of a metric are its logarithmic edge lengths,

\[
\lambda_e = 2 \log \ell_e ,
\]

the **Penner coordinates**, after Robert Penner's lambda lengths of decorated hyperbolic
surfaces, whose theory the method builds on. When an edge \(e\) is flipped, in the quadrilateral of
its two triangles with sides \(a, b, c, d\), the new diagonal \(e'\) gets its length from the
**Ptolemy relation**:

\[
\ell_e \, \ell_{e'} = \ell_a \, \ell_c + \ell_b \, \ell_d .
\]

![An edge flip and the Ptolemy relation](../assets/img/ptolemy-flip.svg)

The Penner coordinates of the input mesh's own metric are \(2 \log \ell_e\) on its Delaunay
triangulation; on the input triangulation, the methods get them by flipping to the Delaunay
triangulation and back with Ptolemy flips.

What makes these coordinates useful is that **every** vector \(\lambda \in \mathbb{R}^E\) is a
valid metric: there are no triangle inequalities to keep. When the lengths of some triangle
violate them, Ptolemy flips to the (ideal) Delaunay triangulation of the metric produce lengths
that satisfy them; the angles, and their derivatives with respect to \(\lambda\), are computed
there. A constraint on angles is then a system of equations in
\(\mathbb{R}^E\) without inequality constraints, and Newton's method can solve it robustly,
flipping edges as it goes.

Changing \(\lambda_{ij}\) by \(u_i + u_j\), with one value \(u_i\) per vertex, is a discrete
**conformal** change of the metric. The Conformal Ideal Delaunay method solves for the \(u\)
that give prescribed cone angles; the Metric Optimization method moves in all of
\(\mathbb{R}^E\), to keep the metric close to the original, with the shear coordinates
complementing the conformal ones.

<div>
<penner-viewer example="knot1_seamless" layout="uv" show="edges" zoom="5"></penner-viewer>
</div>

The middle of the knot's uv layout, with the triangles' edges: each triangle is drawn from the
lengths the metric gives it, next to the one before. Scroll out to see the whole strip, the knot
cut open along one seam.

## In the code

- `Penner::DifferentiableConeMetric`, `Penner::PennerConeMetric` (`include/metric`): a halfedge
  mesh with Penner coordinates, its flips and its angles, and their derivatives.
- `Penner::Holonomy::MarkedPennerConeMetric` (`include/holonomy`): the same with the dual loops
  whose holonomy is constrained ([cones and holonomy](cones-and-holonomy.md)).
- `optimized_metric_coords` (`parametrize_seamless`): the final metric's coordinates.
- In Python: `penner.generate_cone_metric`, `penner.optimize_metric`,
  `penner.parametrize_metric` ([Python API](../python-api.md#metrics)).
