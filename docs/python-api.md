# Python API

The `penner` module has two layers:

- **`penner.tools`**: the command line tools as functions. They read and write files, and give
  the same results as the executables. Each also has an in-memory version, `<tool>_arrays`,
  that takes and returns arrays and gives the same results, bit for bit.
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

### The tools on arrays

`penner.tools.generate_field_arrays`, `parametrize_seamless_arrays`,
`generate_aligned_field_arrays` and `parameterize_aligned_arrays` run the tools on a mesh given as
arrays, `V` (\(\#V \times 3\)) and `F` (\(\#F \times 3\)), and return a dict with the contents
of the files the tool would write; nothing is written to disk. They run the same code as the tools
(the file tools read their inputs, call it, and write what it returns), with the tool's keyword
options, except those that name files: `mesh`, `input_dir`, `output_dir`, `name`, the field and
cone files, `output_suffix`, `is_stl`, `use_existing_field` and `checkpoint_frequency`.
`log_level` applies during the call only.

```python
V, F = read_obj("tests/data/organic/dino1.obj")  # see below

field = penner.tools.generate_field_arrays(V, F, method="nrosy", log_level="warn")
param = penner.tools.parametrize_seamless_arrays(
    V, F, rosy_field=field["rosy_field"], Th_hat=field["Th_hat"], error_eps=1e-12,
    use_initial_zero=True, use_free_cones=True, remove_loop_constraints=True,
    write_field=False, log_level="warn")
param["V"], param["F"], param["uv"], param["FT"], param["fn_to_f_para"]

aligned = penner.tools.generate_aligned_field_arrays(V, F, collapse_cones=True, move_cones=True)
inputs = {k: aligned[k] for k in ["feature_edges", "hard_feature_edges", "reference_field",
                                   "theta", "kappa", "period_jump"]}
param = penner.tools.parameterize_aligned_arrays(aligned["V"], aligned["F"], **inputs)
```

| Function | Inputs, besides `V`, `F` | Returns (the file it stands for) |
|---|---|---|
| `generate_field_arrays` | | `V`, `F` (`<mesh>.obj`); with `method="nrosy"`: `rosy_field` (`.rosy`), `kappa_hat` (`_kappa_hat`), `Th_hat` (`_Th_hat`); with `"intrinsic"`: `reference_field`, `theta`, `kappa`, `period_jump` (`.ffield`); `warnings` (`error_mesh_list`) |
| `parametrize_seamless_arrays` | one field: `rosy_field`, `kappa_hat` or a frame field (`reference_field`, `theta`, `kappa`, `period_jump`), or none to generate one; `Th_hat`, with `rosy_field` or `kappa_hat` | `V`, `F`, `uv`, `FT` (`<mesh>_param.obj`), `fn_to_f_para`, `optimized_metric_coords`; the frame field on the output mesh (`.ffield`), with `write_field` and no `kappa_hat`; `V_overlay`, `F_overlay`, `uv_overlay`, `FT_overlay` with `write_overlay` |
| `generate_aligned_field_arrays` | | `V`, `F` (the refined mesh), `feature_edges`, `hard_feature_edges`, the frame field, `fn_to_f_field` |
| `parameterize_aligned_arrays` | `feature_edges`, `hard_feature_edges` and a frame field, or none to generate them | `V`, `F`, `uv`, `FT` (`<name>_opt.obj`), `feature_edges` (its `l` lines), the frame field, `fn_to_f`, `fn_to_f_para`, `uv_cone_corners` |

Positions, uv coordinates, angles and directions are `float64`; indices and period jumps
`int32`. The input arrays are not modified. The values are those the tool's files give back when
read: the files hold doubles with 17 significant digits, which read back exactly, but a `.ffield`
file holds its directions and angles with 17 decimal places, and the frame fields returned are
rounded in the same way. Passing the outputs of one function to the next (the field of
`generate_aligned_field_arrays` to `parameterize_aligned_arrays`, say) thus gives the results
of the file tools run one after the other.

`optimize=True` needs a build with the uv optimization (`penner.features["uv_optimization"]`);
without it, the call fails at once with a `RuntimeError`.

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

## Prescribed feature chains

Install with `pip install ".[chains]"` to use the optional Python module
`penner_chains` with SciPy. It calls the existing Penner field and array
functions on a closed, consistently oriented triangle mesh. The ordinary
`penner.tools` functions keep their defaults.

```python
from penner_chains import parameterize

# V and F are the arrays from cylinder() in tests/python/test_chains.py.
field, result = parameterize(V, F, [[13, 25, 37], [37, 38, 39]])
# Require the same four edges to continue straight through vertex 37 as well.
field, result = parameterize(V, F, [[13, 25, 37, 38, 39]], strict=True)
uv, FT = result["uv"], result["FT"]

# Alternatively, group detected features by their turns in 3D.
field, result = parameterize(V, F, "auto", turn=60)
print(result["chain_report"]["exceptions"])
```

Each explicit path lists zero-based mesh vertices in order. Paths may share
vertices. Every undirected edge must exist and occur only once. Repeat the
first vertex at the end to include the closing edge and constrain the turn
at the start. Explicit paths bypass detection and pruning. An empty list
selects no features. The solver subdivides an isolated single edge so the
cut has two sides.

With `"auto"`, Penner marks features at a 60° dihedral threshold and applies
`prune_small_components(4)` and `prune_small_features(5)`. At each junction
the solver pairs the straightest compatible rays first. At degree four
only opposite rays in surface order can pair. Higher degrees end each path.
Automatic grouping reuses the native field and forest. The only field array
the correction can modify is `period_jump`. Explicit paths are never regrouped. A turn of 0° goes
straight ahead. Turns above `turn` split a path. A path returning to its
start at a sharp corner retains its closing edge and leaves that corner
free. Its index appears in `open_loops`.

The solver cuts along the features and assigns angles in quarter turns to
the resulting sectors. A straight continuation needs 180° on each side.
A T-junction can use 180°, 90°, 90°. Each integer change to an interior
period jump transfers a quarter turn between its endpoints. A minimum-cost
flow adjusts these jumps before the metric solve and can introduce cones.
Cone collapse and movement default to off. Pass `collapse=True` to enable both.
Other solver options such as `optimize=True, json=...` go to
`penner.tools.parameterize_aligned_arrays`. The wrapper disables reduction
and inherits Penner's iteration limits (100 full, 500 relaxed).

The field uses every feature edge. Penner's spanning forest selects the
hard constraints across all paths. Edges outside the forest remain soft
so the relaxed solve can release one edge per independent cycle. For
example, the 12-edge cylinder rim has 11 hard edges. All 12 edges and
all 12 turns still participate in the final audit.

Both modes require both UV copies of every feature edge to follow a U or V
axis. The axis can change across a seam. The final audit sums UV triangle
angles on each side of every requested continuation, including across seams.
Every requested join must be straight on both sides by default, within
1e-6 radians after UV optimization. Set `strict=False` to allow bends. For example,
pairing adjacent rays at a four-way junction leaves three sectors competing
for 180°. Inspect `result["chain_report"]["exceptions"]` for chain indices,
vertices, neighbors and measured angles in degrees. With `strict=True`,
incompatible or infeasible constraints and failed straightness checks raise
`ValueError`. Either mode can fail if Penner cannot produce a valid map.

`field["input_chains"]` uses the original vertex IDs. Each returned dictionary
has `feature_chains` on its own mesh after subdivision. `field["fn_to_f_field"]`
maps field faces to input faces. For the field alone use
`penner_chains.generate_field(V, F, chains)`.
