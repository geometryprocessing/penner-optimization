# Seamless parametrization

This tutorial parametrizes a closed mesh so that its checkerboard is continuous across the
seams: a smooth cross field first, then a parametrization with the field's cones and holonomy
([concepts](../concepts/seamless.md)). The mesh is `tests/data/organic/knot1.obj`; the same
function parametrizes the genus 3 surface and Big Guy of the [gallery](../gallery/index.md).

<div>
<penner-viewer example="knot1_seamless"></penner-viewer>
</div>

## 1. A cross field

`generate_field` computes a smooth cross field, aligned with the principal curvature
directions, and writes it next to a copy of the mesh:

=== "Python"

    ```python
    from pathlib import Path
    import penner

    Path("knot1").mkdir(exist_ok=True)
    penner.tools.generate_field(mesh="knot1.obj", input_dir="tests/data/organic",
                                output_dir="knot1", method="intrinsic", log_level="warn")
    ```

=== "Command line"

    ```bash
    mkdir -p knot1
    generate_field --mesh knot1.obj --input_dir tests/data/organic --output_dir knot1 \
        --method intrinsic --log_level warn
    ```

It writes `knot1/knot1.obj` and `knot1/knot1.ffield`, the field
([format](../getting-started/files.md#cross-fields)). Two things to know:

- `--mesh` is relative to `--input_dir`, and the copy keeps its name: with the same input and
  output directory, the copy replaces the input.
- The output directory must exist. The command line tool checks it; the Python function only
  logs `IOError: writeOBJ() could not open ...` and returns without writing anything.

The field's singularities are the parametrization's future cones: the knot, a torus, has none
(`Trivial torus seen`); the genus 3 surface gets 26.

## 2. The parametrization

`parametrize_seamless` reads the mesh and the field, derives the cone angles and the holonomy of
the homology loops from the field, and solves for a metric with them by Newton's method
([concepts](../concepts/seamless.md#newtons-method)):

=== "Python"

    ```python
    penner.tools.parametrize_seamless(mesh="knot1/knot1.obj", field="knot1/knot1.ffield",
                                      output_dir="knot1/param", log_level="warn")
    ```

=== "Command line"

    ```bash
    parametrize_seamless --mesh knot1/knot1.obj --field knot1/knot1.ffield \
        --output_dir knot1/param --log_level warn
    ```

It writes `knot1/param/knot1_param.obj`, the parametrized mesh, with the field on it as
`knot1.ffield` and the map to the input's faces ([outputs](../getting-started/files.md#outputs)).
A separate output directory keeps the input field: `parametrize_seamless` writes
`<mesh>.ffield` into its output directory.

## The whole pipeline

The tutorial's script, `docs/examples/python/seamless.py`, wraps both steps in a function:

=== "Python"

    ```python
    --8<-- "docs/examples/python/seamless.py:run"
    ```

    ```console
    $ python docs/examples/python/seamless.py tests/data/organic/genus3.obj genus3
    genus3/param/genus3_param.obj
    ```

=== "Command line"

    ```bash
    --8<-- "docs/examples/cli/seamless.sh:run"
    ```

    ```console
    $ docs/examples/cli/seamless.sh tests/data/organic/genus3.obj genus3
    genus3/param/genus3_param.obj
    ```

On the knot it takes under a second, on the genus 3 surface (13,312 triangles) about three. The
two versions write the same files, byte for byte, and so do repeated runs, apart from the
timings in the logs.

<div>
<penner-viewer example="genus3_seamless" layout="3d-uv"></penner-viewer>
</div>

## Checking the result

`iteration_data_log.csv` has one line per Newton iteration; its `max_error` column is the largest
angle error, in radians. On the genus 3 surface it falls below \(10^{-14}\) at iteration 26
([convergence plot](../concepts/seamless.md#newtons-method)).
The output OBJ has `vt` coordinates and `f v/vt v/vt v/vt` faces: an edge whose two faces use
different `vt` indices is on a seam. The [Python API](../python-api.md#checking-a-parametrization)
page shows how to check that the two sides of every seam match up to a quarter turn.

## Options

| Option | Effect |
|---|---|
| `generate_field --method nrosy` | CoMISo's N-RoSy field instead, written as cone angles (`_Th_hat`) and a rotation form (`_kappa_hat`); pass them as `parametrize_seamless --cones ... --field ...`. |
| `--optimize` | Optimize the uv coordinates for the symmetric Dirichlet energy afterwards, keeping them seamless. |
| `--error_eps`, `--max_itr` | Newton's stopping criteria. |
| `--solver cholmod` | SuiteSparse's solver instead of Eigen's LDLT; results are not reproducible bit for bit. |
| `--write_overlay` | Also write the overlay mesh ([overlay](../concepts/overlay-and-refinement.md)). |

Every option: [`generate_field`](../reference/tools.md#generate_field),
[`parametrize_seamless`](../reference/tools.md#parametrize_seamless).
