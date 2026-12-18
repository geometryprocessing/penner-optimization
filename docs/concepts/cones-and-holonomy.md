# Cones and holonomy

## Cone angles

The **angle** \(\Theta_v\) at a vertex is the sum of the triangles' angles there. Where it is
\(2\pi\), the vertex's neighbourhood can be flattened without distortion; elsewhere the vertex is
a **cone**, and the surface is curved there, with curvature \(2\pi - \Theta_v\).

![Cones of angle 3π/2, 2π and 5π/2](../assets/img/cone-angles.svg)

A closed surface cannot be flat everywhere, unless it is a torus: by the discrete Gauss–Bonnet
theorem, the curvatures add up to \(2\pi \chi\), where \(\chi = 2 - 2g\) is the Euler
characteristic of a surface of genus \(g\):

\[
\sum_v \left(2\pi - \Theta_v\right) = 2\pi\,\chi .
\]

A parametrization concentrates all the curvature at a few cones, and is flat everywhere else.
The **target angles** \(\hat\Theta_v\) (`_Th_hat` in the files) are part of the input: the
first constraint of every method is \(\Theta_v(\lambda) = \hat\Theta_v\) at every vertex.

For a **seamless** parametrization, the cone angles are multiples of \(\pi/2\): \(\pi\) (index
+1/4 of a cross field), \(3\pi/2\), \(5\pi/2\) (index −1/4) and so on. The viewers color cones
by their angle:

| Angle | π/2 | π | 3π/2 | 5π/2 | 3π | 7π/2 | other |
|---|---|---|---|---|---|---|---|
| Color | dark red | red | light red | light blue | blue | dark blue | purple |

## Holonomy

Cone angles are not enough. Carry a vector along a closed path on the flattened surface,
keeping it parallel: when it comes back, it has turned by an angle, the path's **holonomy**.
Around a single cone the holonomy is the cone's curvature, \(2\pi - \Theta_v\):

![A vector carried around a cone of angle 3π/2 comes back turned by π/2](../assets/img/holonomy.svg)

On a surface of genus \(g\), \(2g\) loops are not the boundary of any region (a basis of its
homology), and their holonomy is not fixed by the cones. A seamless parametrization needs it to
be a multiple of \(\pi/2\) too, and the right multiple: the one a [cross field](cross-fields.md)
prescribes. The Seamless Parametrization method adds one constraint per basis loop, and solves
for cone and loop holonomies together: the **holonomy signature** of the field.

<div>
<penner-viewer example="genus3_seamless" hide="field"></penner-viewer>
</div>

A genus 3 surface: 26 cones of the field (left), and the parametrization's cones (right), at
the same vertices and with the same angles. Its six basis loops have the field's holonomy too,
which is what lets the checkerboard close up around each handle.

## In the code

- `Penner::Holonomy::MarkedPennerConeMetric`: a metric with its dual loops (the basis loops)
  and their holonomy constraints.
- `parametrize_seamless --remove_loop_constraints`: drop the loop constraints (the result is then
  not seamless in general); `--use_free_cones`: do not constrain the cones' angles.
- In Python: `penner.compute_frame_field_cones(V, F, kappa, period_jump)` gives the cone
  angles of a field.
