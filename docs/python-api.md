# Python API

The `penner` module has two layers:

- **`penner.tools`**: the command line tools as functions. They read and write files, and give
  the same results as the executables.
- **the in-memory API**: the steps of the pipelines as functions on NumPy arrays, without files.

Install it with `pip install .` (or `pip install -Ccmake.define.PENNER_WITH_GPL=ON .` for the GPL parts)
([installation](getting-started/installation.md)). [Python functions](reference/python-functions.md)
lists every function and class of the module.

## What the build has

```python
import penner

penner.features
# {'comiso': True, 'suitesparse': True, 'uv_optimization': True, 'mpfr': True, 'hdf5': True,
#  'field': True, 'gpl': True}
```

| Key | Needed by |
|---|---|
| `field` | Field generation: `generate_field`, `generate_aligned_field`, `generate_frame_field`, ...; true in every build. |
| `comiso` | CoMISo as the fields' mixed-integer solver (`field_solver="comiso"`, `FieldParameters.mixed_integer_solver`). |
| `suitesparse` | The `cholmod` solver. |
| `uv_optimization` | `optimize=True`, `optimize_seamless_parameterization`, `optimize_aligned_parameterization`. |
| `mpfr` | The high precision fallback of the overlay. |
| `hdf5` | `.h5` meshes. |
| `gpl` | True when any of the GPL parts above is in. |

## The tools

```python
penner.tools.generate_field(mesh="knot1.obj", input_dir="tests/data/organic",
                            output_dir="knot1", log_level="warn")
```

Each tool takes its options as keyword arguments, named like the long command line options
(`--input_dir` is `input_dir`); flags are booleans, and a negated flag such as
`--no_write_field` is `write_field=False`. An unknown keyword raises a `TypeError`. The options
can also be an object:

```python
options = penner.tools.ParametrizeSeamlessOptions()
options.mesh = "knot1/knot1.obj"
options.field = "knot1/knot1.ffield"
options.output_dir = "knot1/param"
penner.tools.parametrize_seamless(options)

penner.tools.ParametrizeSeamlessOptions.fields  # the option names
```

| Function | Options class | Tutorial |
|---|---|---|
| `generate_field` | `GenerateFieldOptions` | [Seamless](tutorials/seamless.md) |
| `parametrize_seamless` | `ParametrizeSeamlessOptions` | [Seamless](tutorials/seamless.md) |
| `generate_aligned_field` | `GenerateAlignedFieldOptions` | [Feature-aligned](tutorials/feature-aligned.md) |
| `parameterize_aligned` | `ParameterizeAlignedOptions` | [Feature-aligned](tutorials/feature-aligned.md) |

The [tools reference](reference/tools.md) lists every option with its default. The functions
release the GIL while they run. Errors are raised as
`RuntimeError`, with two exceptions: a missing feature file ends the process, and an output
directory that does not exist only logs an `IOError`
([troubleshooting](getting-started/troubleshooting.md)).

## The in-memory API

Meshes are a pair of arrays: `V`, the vertex positions (\(\#V \times 3\), `float64`), and `F`, the
triangles (\(\#F \times 3\), `int32`, 0-based). Read them with any library, or with a few lines:

```python
--8<-- "docs/examples/python/in_memory.py:read"
```

The examples of this section are in `docs/examples/python/in_memory.py`, which runs them all:

```console
$ python docs/examples/python/in_memory.py tests/data/organic/genus3.obj data/organic/knob.obj
seamless: 13312 -> 13314 faces, 26 cones
aligned: 615 features (608 hard), 615 aligned, 0 not
metric: 13312 -> 13322 faces
```

### Seamless parametrization

```python
--8<-- "docs/examples/python/in_memory.py:seamless"
```

`penner.parametrize_seamless(V, F, field_params, alg_params)` does both steps in one call, and
returns `V_r, F_r, uv_r, FT_r, Du, Dv`: the parametrization, and the field's directions on the
refined faces, which the uv optimization (`penner.optimize_seamless_parameterization`) takes.
Its settings, `penner.SymDirParameters()`, are by default those the tools' `--optimize` uses
(`apps/symdir.json`). Every field can be set, or `penner.load_parameters(path)` reads them from
a json file.

On the genus 3 surface, `seamless.obj` is byte for byte the file the tools write; the
[seamless tutorial](tutorials/seamless.md) explains the steps.

### Feature-aligned parametrization

```python
--8<-- "docs/examples/python/in_memory.py:aligned"
```

`penner.parametrize_aligned(V, F, field_params, alg_params)` does both steps in one call. The
result has the connectivity of the tools' (`parameterize_aligned`), and its uv coordinates agree
to about \(10^{-11}\): the tools read the refined mesh and the field back from text files, and
iterate with their own Newton settings (`full_itr`, `error_eps`, ...).

### Metrics

The core of the library: a metric with prescribed cone angles, optimized to stay close to the
mesh's own ([Penner coordinates](concepts/penner-coordinates.md)).

```python
--8<-- "docs/examples/python/in_memory.py:metric"
```

The cones come from a cross field, but nothing constrains the holonomy of the homology loops:
the result is a parametrization with those cones, not a seamless one
([cones and holonomy](concepts/cones-and-holonomy.md)).

### Fields and files

| Function | |
|---|---|
| `penner.load_frame_field(path)` | Read a `.ffield`: `reference_field, theta, kappa, period_jump`. |
| `penner.write_frame_field(path, reference_field, theta, kappa, period_jump)` | Write one. |
| `penner.compute_frame_field_cones(V, F, kappa, period_jump)` | The field's cone angle at each vertex. |
| `penner.write_obj_with_uv(path, V, F, uv, FT)` | Write a mesh with uv coordinates. |
| `penner.load_feature_edges(path)` | Read a feature file: a list of vertex pairs. |

With `ENABLE_VISUALIZATION=ON`, `penner.view_seamless_parameterization` and
`penner.view_cross_field` open polyscope viewers.

## Checking a parametrization

Whether an output is seamless can be checked from the OBJ alone: across every seam, the uv
vectors of an edge's two copies must differ by a rotation by a multiple of \(\pi/2\).

```python
--8<-- "docs/examples/python/check.py:check"
```

```console
$ python docs/examples/python/check.py knot1/param/knot1_param.obj
185 seam edges, largest rotation error 5.74e-12 radians
```

On the metric of the previous section, it finds rotation errors up to 0.64 radians: that
parametrization is not seamless.
