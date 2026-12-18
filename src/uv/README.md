# Symmetric Dirichlet Optimization

An implementation of uv-coordinate based optimization for the symmetric Dirichlet energy.

### Overview

This method takes as input a cut mesh with a uv-parametrization and edge tags marking edges where seamless constraints should be imposed. The edge markings are a list of the form
```
#seamless-edges
vi0 vj0 vj1 vi1
...
```
Each line is the vertex pairing for edge $e_{ij}$ in faces $f_{ijk}$ and $f_{jil}$, with vertices `vi0` and `vj0` in face $f_{ijk}$ and vertices `vj1` and `vi1` in face $f_{jil}$. The mesh must be stored as `<indput-dir>/<model>_init.obj` and the edge correspondence stored in `<input-dir>/EE/<model>_EE.txt`.

Note that the current input data structure is not optimal or standard, and it requires a particular bookkeeping scheme that is cumbersome exposes too much implementation. It would be better to define separate face matrices for the 3D embedding and uv-coordinates and then infer seamless edges are those cut in the parametric domain but not in the embedding.

## Installation

This module is part of the [penner repository](../../README.md). It is MIT licensed, like the rest of the repository, except `include/autodiff_jakob.h` (LGPL-2.1). It solves with SuiteSparse's GPL modules (SPQR, UMFPACK, CHOLMOD), so it is built only when `USE_UV_OPTIMIZATION` is on, which needs `-DPENNER_WITH_GPL=ON` and the HDF5 C++ library:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPENNER_WITH_GPL=ON
cmake --build build --parallel 8
```

## Usage

The core method is `build/bin/symmetric_dirichlet`. This executable takes the following arguments:

|flag | description|
| --- | --- |
|`--input` | directory containing meshes and edge markings|
|`--model` | mesh name|
|`--output` | (optional) output directory|
|`--json` | (optional) path to configuration json|

The viewer method `bin/view_mesh` takes the same input and model arguments and opens a Polyscope viewer. This viewer should be modified to add seamless edge viewing.
