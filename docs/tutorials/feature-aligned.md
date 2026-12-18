# Feature-aligned parametrization

This tutorial parametrizes a mesh with sharp edges so that they become isolines of the
parametrization: the features are found, the mesh refined along them, a cross field aligned to
them computed, and then the parametrization ([concepts](../concepts/feature-alignment.md)). The
mesh is `data/organic/knob.obj`, a hexagonal knob with 615 sharp edges.

<div>
<penner-viewer example="knob_aligned"></penner-viewer>
</div>

## 1. Features and an aligned field

`generate_aligned_field` marks the edges whose dihedral angle is above `dihedral_angle` degrees,
refines the mesh so that a cross field can follow them, and computes that field:

=== "Python"

    ```python
    import penner

    penner.tools.generate_aligned_field(mesh="data/organic/knob.obj", output_dir="knob/field",
                                        dihedral_angle=60, log_level="warn")
    ```

=== "Command line"

    ```bash
    generate_aligned_field --mesh data/organic/knob.obj --output_dir knob/field \
        --dihedral_angle 60 --log_level warn
    ```

It creates `knob/field` and writes there the refined mesh, `knob.obj` (7,657 vertices instead
of 6,908), its features `knob_features` and the hard ones `knob_hard_features`
([format](../getting-started/files.md#features)), the field `knob.ffield`, and `knob_fn_to_f_field`,
the input face of each refined face. `--mesh` is a path here, and the refined mesh keeps its
name: an output directory equal to the mesh's own directory replaces the input.

## 2. The parametrization

`parameterize_aligned` reads the four files of a name from its input directory
(`use_existing_field`) and solves for a metric with the seamless and the alignment
constraints:

=== "Python"

    ```python
    penner.tools.parameterize_aligned(name="knob", input_dir="knob/field",
                                      output_dir="knob/param", use_existing_field=True,
                                      log_level="warn")
    ```

=== "Command line"

    ```bash
    parameterize_aligned --name knob --input_dir knob/field --output_dir knob/param \
        --use_existing_field --log_level warn
    ```

It writes `knob/param/knob_opt.obj`, the parametrized mesh, with the aligned features as `l`
lines, and the field on it, the face maps and the cone corners
([outputs](../getting-started/files.md#outputs)). All 615 features are aligned; at the `info`
log level, the tool says so: `615 aligned and 0 misaligned edges`.

Without `use_existing_field`, `parameterize_aligned` finds the features and computes the field
itself, with the same `dihedral_angle`, and writes nothing of them.

## The whole pipeline

=== "Python"

    ```python
    --8<-- "docs/examples/python/aligned.py:run"
    ```

    ```console
    $ python docs/examples/python/aligned.py data/organic/teapot.obj teapot
    teapot/param/teapot_opt.obj
    ```

=== "Command line"

    ```bash
    --8<-- "docs/examples/cli/aligned.sh:run"
    ```

    ```console
    $ docs/examples/cli/aligned.sh data/organic/teapot.obj teapot
    teapot/param/teapot_opt.obj
    ```

About a second on the knob, three on the teapot, nine on Big Guy. As for the seamless pipeline,
the two versions write the same files, byte for byte.

<div>
<penner-viewer example="bigguy_aligned" hide="field"></penner-viewer>
</div>

Big Guy has few sharp edges: 12, and the parametrization aligns all of them. Like every result
of the Penner coordinate methods, it satisfies its constraints but is not optimized for
distortion: the checkerboard's squares are stretched in places. `--optimize` (with
`USE_UV_OPTIMIZATION`) optimizes the uv coordinates afterwards for the symmetric Dirichlet
energy; on Big Guy, the 90th percentile of the triangles' anisotropy (the ratio of the
parametrization's two stretches) goes from 4.2 to 2.9.

## Options

| Option | Tool | Effect |
|---|---|---|
| `dihedral_angle` | both | The feature threshold, in degrees; negative: no features, a seamless parametrization of the refined mesh. |
| `collapse_cones`, `move_cones` | `generate_aligned_field` | Merge, or move apart, cones that are too close. |
| `full_itr`, `max_itr` | `parameterize_aligned` | Iterations with all the constraints, then of the relaxation of the soft features ([hard and soft](../concepts/feature-alignment.md#hard-and-soft-constraints)). |
| `error_eps`, `solver` | `parameterize_aligned` | Newton's stopping threshold and linear solver. |
| `optimize` | `parameterize_aligned` | The symmetric Dirichlet uv optimization afterwards. |

Every option: [`generate_aligned_field`](../reference/tools.md#generate_aligned_field),
[`parameterize_aligned`](../reference/tools.md#parameterize_aligned).
