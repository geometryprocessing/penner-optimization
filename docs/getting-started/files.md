# Files

The tools communicate through files in a few plain text formats. Indices are 0-based, except in
OBJ files.

## Input meshes

A triangle mesh in OBJ format (`v` and `f` lines; `generate_field --is_stl` also reads STL). The
parametrization tools expect a **closed, manifold, connected** surface; texture coordinates in the
input are ignored.

## Cross fields

`<mesh>.ffield`, written by `generate_field --method intrinsic`, `generate_aligned_field` and
the parametrization tools, read by `parametrize_seamless --field` and `parameterize_aligned
--use_existing_field`. The first line is the number of faces; then one line per face:

```text
d_x d_y d_z  theta  kappa_0 kappa_1 kappa_2  pj_0 pj_1 pj_2
```

- `d`: a reference direction in the face's plane;
- `theta`: the angle from `d` to the first direction of the cross, counterclockwise;
- `kappa_i`: the rotation of the reference directions across the face's `i`-th edge;
- `pj_i`: the period jump across that edge, an integer: the cross's direction `k` continues as
  direction `k + pj_i` (mod 4) on the other side.

Together these determine the field's singularities and its rotation across every edge
([cross fields](../concepts/cross-fields.md)). In Python: `penner.load_frame_field(path)` and
`penner.write_frame_field(path, reference_field, theta, kappa, period_jump)`.

`generate_field --method nrosy` writes three files. To optimize UVs with the same field
and cone targets, pass `--field mesh.rosy --cones mesh_Th_hat` to
`parametrize_seamless`. Penner checks that the cone targets agree with the field.
With `--use_free_cones`, UV optimization preserves the solved seam rotations
even when they differ from quarter turns.

- `<mesh>.rosy` stores the face count and symmetry order (4) on separate lines,
  followed by one 3D direction per face in mesh order.

- `<mesh>_Th_hat`: the cone angle at each vertex, one number per line, in radians (2π at a
  regular vertex);
- `<mesh>_kappa_hat`: the rotation form, one number per halfedge (three per face, in face
  order).

## Features

`<mesh>_features` and `<mesh>_hard_features`, written by `generate_aligned_field`: one edge per
line, its two vertex indices, `v0 v1`. The hard features are a subset of the features, the ones
the parametrization must align ([feature alignment](../concepts/feature-alignment.md)); the file
lists each of them twice, once per orientation.

## Outputs

| File | Written by | Contents |
|---|---|---|
| `<mesh>_param.obj` (`--output_suffix`) | `parametrize_seamless` | The output mesh with uv coordinates: `v`, `vt`, `f v/vt`. |
| `<name>_opt.obj` | `parameterize_aligned` | The same, plus the aligned feature edges as `l v0 v1` lines. |
| `<mesh>.ffield` | both | The field, carried over to the output mesh. |
| `<mesh>_fn_to_f_para`, `<name>_fn_to_f` | both | For each output face, the input face it lies in (one per line). |
| `<mesh>_fn_to_f_field` | `generate_aligned_field` | For each face of the refined mesh, the face of the original one. |
| `<name>_uv_cone_corners` | `parameterize_aligned` | Three flags per face: whether each corner is at a cone. |
| `optimized_metric_coords` | `parametrize_seamless` | The final metric: one coordinate per edge. |
| `iteration_*_log.csv`, `metric_status_log.csv` | both | Newton's iterations: error, step size, timings; flips. |

The output mesh is a refinement of the input: the vertices it adds lie on input edges, and every
output face lies in one input face ([overlay and refinement](../concepts/overlay-and-refinement.md)).
The `fn_to_f` files carry attributes of the input over to the output.

!!! warning "Files the tools overwrite"
    - `generate_field` writes `<output_dir>/<mesh>.obj`, where `<mesh>` is `--mesh` as given:
      with the same input and output directory, it overwrites its input with a copy.
      `--mesh ./a.obj` overwrites `./a.obj`.
    - `parametrize_seamless` writes `<mesh>.ffield` in its output directory: when the input
      field is there under that name, it is replaced by the field on the output mesh. Write to
      another directory, or pass `--no_write_field` (`write_field=False`).

    See [troubleshooting](troubleshooting.md#overwritten-inputs).
