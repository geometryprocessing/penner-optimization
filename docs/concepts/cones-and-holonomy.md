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

A parametrization concentrates all the curvature at a few cones, and is flat everywhere else. For a **seamless** parametrization, the cone angles are multiples of \(\pi/2\): \(\pi\) (index +1/4 of a cross field), \(3\pi/2\), \(5\pi/2\) (index −1/4) and so on.

## Holonomy

Cone angles are not enough. Carry a vector along a closed path on the flattened surface, keeping it parallel: when it comes back, it has turned by an angle, the path's **holonomy**. Around a single cone the holonomy is the cone's curvature, \(2\pi - \Theta_v\):

![A vector carried around a cone of angle 3π/2 comes back turned by π/2](../assets/img/holonomy.svg)

On a surface of positive genus \(g\), there are loops that are not the boundary of any region, and their holonomy is not fixed by the cones. A seamless parametrization needs the holonomy for these loops to also be a multiple of \(\pi/2\) too. It is sufficient to ensure that this condition holds on a homology basis of \(2g\) loops. Target holonomy angles can be inferred from a [cross-field](cross-fields.md). The Seamless Parametrization methods add one constraint per basis loop, and solves for cone and loop holonomies together: the **holonomy signature** of the field.

## In the code

- `Penner::Holonomy::MarkedPennerConeMetric`: a metric with its dual loops (the basis loops) and their holonomy constraints.
