# Feature-Aligned Parametrization in Penner Coordinates

<strong>Ryan Capouellez<sup>1</sup>, Rodrigo Singh<sup>1</sup>, Martin Heistermann<sup>2</sup>, David Bommes<sup>2</sup>, Denis Zorin<sup>1</sup></strong>

<small><sup>1</sup>New York University, <sup>2</sup>University of Bern</small>

An implementation of [Feature-Aligned Parametrization in Penner Coordinates](https://dl.acm.org/doi/10.1145/3731216).

![Challenging parametrizations](media/teaser.jpg)

### Overview

This method generates an approximately isometric seamless parameterization of an input `obj` mesh that is aligned to a provided feature set. Retriangulation is often necessary to satisfy these constraints, so the initial mesh is intrinsically refined to produce an output mesh with a compatible parameterization.

## Installation

This code is now part of the [penner repository](../../README.md), together with the code of the other Penner coordinate papers. Build it from the repository root:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPENNER_WITH_GPL=ON
cmake --build build --parallel 8
```

The executables below are in `build/bin`. `PENNER_WITH_GPL=ON` builds the cross field generation, which uses CoMISo (GPL); see the main README.

## Usage

The core parameterization method is `build/bin/parameterize_aligned`. Its main arguments:

|flag | description| default|
| --- | --- | --- |
|`--name` | name of the mesh (without `.obj` suffix) | required|
|`--input_dir` (`--input`, `-i`) | input directory with the mesh | required|
|`--output_dir` (`--output`, `-o`) | output directory for the parameterized mesh | `./`|
|`--use_existing_field` | use the field and features that `generate_aligned_field` wrote to the input directory, instead of generating them | `false`|
|`--show_parameterization` | open a viewer with the parameterization (needs `-DENABLE_VISUALIZATION=ON`) | `false`|

`build/bin/parameterize_aligned --help` lists the others. The input mesh must be at `<input_dir>/<name>.obj`, and it must be a manifold surface with a single connected component.

`build/bin/generate_aligned_field` runs the first step on its own: it finds the features, refines the mesh along them and generates a feature-aligned cross field. Both tools are also Python functions, `penner.tools.generate_aligned_field` and `penner.tools.parameterize_aligned`, with the same options as keyword arguments.

### Library

Penner coordinates are global coordinates on the space of metrics on meshes with a fixed vertex set and topology, but varying connectivity, making it homeomorphic to the Euclidean space of dimension equal to the number of edges in the mesh, without any additional constraints imposed.

These coordinates underly the recent advances in parametrization with cone and holonomy angle constraints. To engender future work in this direction, we provide an independent library containing the data structures and methods for Penner coordinates at the [penner repository](../../README.md).

## Citation

```
@article{capouellez:2024:feature,
author = {Capouellez, Ryan and Singh, Rodrigo and Heistermann, Martin and Bommes, David and Zorin, Denis},
title = {Feature-Aligned Parametrization in Penner Coordinates},
year = {2025},
issue_date = {August 2025},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
volume = {44},
number = {4},
issn = {0730-0301},
url = {https://doi.org/10.1145/3731216},
doi = {10.1145/3731216},
journal = {ACM Trans. Graph.},
month = jul,
articleno = {110},
numpages = {21},
}
```
