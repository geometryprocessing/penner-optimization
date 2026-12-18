# Feature alignment

Sharp edges, creases and corners of a model are **features**: a parametrization that follows
them has one of its coordinates constant along each feature edge, so that the edge is an isoline
of the checkerboard. Quad meshes and spline surfaces built from it then keep the features
sharp.

## Finding the features

`generate_aligned_field` marks an edge as a feature when its two faces' normals differ by more than
`--dihedral_angle` degrees (60 by default; a negative value marks none). It then prunes the
result: it removes small connected components of the feature graph and short isolated chains,
which are usually noise. The features are written as `<mesh>_features`
([files](../getting-started/files.md#features)).

## Refining for the field

A cross field aligned to the features must have one of its directions along every feature edge
of a face. A face with two feature edges at an angle that is not a multiple of \(\pi/2\) cannot
have such a field, so the mesh is first **refined**: faces are split until none has two feature
edges, and feature edges are split so that every component of the features has an edge in the
spanning forest (below). The field is then computed on the surface cut open along the features,
which act as a boundary its directions follow; around a feature vertex it may turn by any angle.
The refined mesh, its features and the field are `generate_aligned_field`'s outputs.
`--collapse_cones` and `--move_cones` merge or separate cones that end up too close to each
other.

## Hard and soft constraints

Each feature edge adds a constraint: the parametrization's direction along it must be one of the
field's. Together with the seamless constraints these can be **infeasible**: a closed loop of
features, for example, constrains the holonomy along the loop. So the features are split:

- the **hard** features, a spanning forest of the feature graph (no cycles): they are aligned
  when Newton's method converges;
- the **soft** features, the edges that close cycles: their alignment is maximized, not
  guaranteed.

`parameterize_aligned` first runs Newton's method on all the constraints (`--full_itr`
iterations), then relaxes the constraints of the soft features that are not met and optimizes
again (`--max_itr`), aligning as many as it can. The output OBJ lists the aligned features as
`l` lines.

On the [gallery's](../gallery/index.md) examples, all the features of the knob (615), the teapot
(22), Big Guy (12), dino1 (226) and the shark (265) are aligned.

<div>
<penner-viewer example="teapot_aligned"></penner-viewer>
</div>

The teapot's features (green), two short loops of sharp edges. The field (left) follows them;
in the parametrization (right) both are isolines of the checkerboard.

## Meshes with boundary

A mesh with boundary is handled as its double: two copies glued along the boundary, one with
the opposite orientation, which is closed and symmetric. The features are found on the input
copy and mirrored to the other one; the boundary edges are not features, but the field is
aligned to them and so is the parametrization, like the hard features: each boundary edge is an
isoline. The refinement keeps the double symmetric, and the outputs describe only the input
copy.

The symmetric Dirichlet uv optimization (`--optimize`) keeps this: a boundary edge has no seam
constraint, and keeps its direction instead. In a seamless parametrization of the double, the
transition across the boundary is a quarter turn, so every boundary edge is along an axis or a
diagonal; with a field aligned to the boundary, as `generate_aligned_field` and the intrinsic
method of `generate_field` compute, along an axis. The optimization keeps each boundary edge on
its axis, like a hard feature, or on its diagonal; an edge at another angle, as with
`--use_free_cones`, keeps that angle.

## In the code

- `Penner::Feature::FeatureFinder` (`include/feature/feature/feature/features.h`): the
  dihedral angle test and the pruning.
- `Penner::Feature::AlignedMetricGenerator` (`include/feature/feature/interface.h`): the
  metric with seamless and alignment constraints, and its full and relaxed optimizations.
- In Python: `penner.generate_feature_aligned_frame_field` and
  `penner.generate_feature_aligned_parameterization` ([Python API](../python-api.md#feature-aligned-parametrization)).
