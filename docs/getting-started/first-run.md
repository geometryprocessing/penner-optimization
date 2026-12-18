# First run

A seamless parametrization of `tests/data/organic/knot1.obj`, a knotted tube of 7,680
triangles, in two steps: a smooth cross field, then a parametrization that follows it. It needs a
build with `PENNER_WITH_GPL=ON` ([installation](installation.md)) and takes about a second.

=== "Python"

    ```python
    --8<-- "docs/examples/python/seamless.py:run"

    --8<-- "docs/examples/python/seamless.py:call"
    ```

    with `mesh = Path("tests/data/organic/knot1.obj")` and `out = Path("knot1")`; or, from the
    repository root, `python docs/examples/python/seamless.py`.

=== "Command line"

    ```bash
    mesh=tests/data/organic/knot1.obj name=knot1 out=knot1
    --8<-- "docs/examples/cli/seamless.sh:run"
    ```

    or, from the repository root, `docs/examples/cli/seamless.sh`.

Both write the same files, byte for byte:

```text
knot1/
├── knot1.obj, knot1.ffield        the mesh and its cross field
└── param/
    ├── knot1_param.obj            the mesh with uv coordinates
    ├── knot1.ffield               the field on that mesh
    ├── knot1_fn_to_f_para         for each face, the input face it lies in
    ├── optimized_metric_coords    the final metric
    └── *_log.csv                  Newton's iterations
```

The console shows CoMISo's statistics (it prints them at every log level) and a warning,
`Trivial torus seen`: the knot is a torus, and its field has no singularity.

## The result

<div>
<penner-viewer example="knot1_seamless"></penner-viewer>
</div>

On the left, the cross field. On the right, the checkerboard of `knot1_param.obj`'s uv
coordinates: square, of the same size everywhere, and continuous across the seam (orange) up to a
quarter turn. That is what *seamless* means ([concepts](../concepts/seamless.md)). The menu's
*Surface + UV* shows the uv layout next to the surface: the knot is cut open into a strip.

`knot1_param.obj` is a plain OBJ with `vt` coordinates and `f v/vt` faces, which any tool that
reads OBJ textures shows. Here it has the input's 7,680 triangles; in general the output is a
refinement of the input ([overlay and refinement](../concepts/overlay-and-refinement.md)).

## Next

- The [seamless tutorial](../tutorials/seamless.md) explains each step and its options.
- The [feature-aligned tutorial](../tutorials/feature-aligned.md) keeps sharp edges as
  isolines.
- [Files](files.md) describes what the tools read and write.
