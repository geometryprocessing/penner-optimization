# Overlay and refinement

Newton's method flips edges as it goes, so the final metric lives on a different triangulation
of the same vertices than the input: its edges are geodesics of the new metric, which cross the
input's edges. Neither triangulation alone can carry the parametrization: the input's edges are
not straight in the new metric, and the new triangles do not follow the input's faces.

## The common refinement

The **overlay** of the two triangulations is their common refinement: it has the vertices of
both and the intersections of their edges, and each of its faces is a polygon that lies in one
triangle of each. Each of its faces lies in a triangle of the new metric, so the overlay can be
laid out in the plane; and in a triangle of the input, so it can be placed on the input
surface.

![The input triangulation, the triangulation of the final metric, and their common refinement](../assets/img/overlay.svg)

The output mesh is the overlay, triangulated:

- the vertices it adds lie on input edges, at the crossings (red), never inside a face;
- every output face lies inside one input face: `fn_to_f` gives it, and the added vertices
  are interpolated between the endpoints of the edge they lie on (`endpoints` in the API).

Where the final metric needs few flips, the output is close to the input: the knot's output has
the same 7,680 triangles, Big Guy's 13,726 instead of 13,568.

## Refinement for valid layouts

A layout of the overlay can have **flipped** (inverted) triangles where the overlay's polygons
are thin, and rounding errors in the intersection points add more. The parametrization step
refines the overlay where needed so that the layout has none; `parameterize_aligned` can
recompute an inaccurate overlay layout in high precision (MPFR,
`USE_MULTIPRECISION_OVERLAY`), and so can `parametrize_features` with
`--high_precision_fallback`. None of the gallery's results has a flipped triangle.

<div>
<penner-viewer example="dino1_aligned" show="edges" hide="checker,field"></penner-viewer>
</div>

dino1 before and after its feature-aligned parametrization, with the triangles' edges. The input
(left) is already the mesh refined along the features (1,512 triangles); the parametrization
adds the overlay's vertices on its edges (1,624 triangles). Turn the checkerboard on to see the
parametrization.

## In the code

- `src/cid/conformal_ideal_delaunay/OverlayMesh.hh`: the overlay mesh, built while flipping.
- `include/parametrization/parametrization/refinement.h` (`Penner::RefinementMesh`): the
  refinement of the overlay into a mesh without flipped triangles.
- `parametrize_seamless --write_overlay`: also write the overlay, `<mesh>_overlay.obj`.
