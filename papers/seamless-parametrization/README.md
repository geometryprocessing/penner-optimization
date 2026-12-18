# Seamless Parametrization in Penner Coordinates

<strong>Ryan Capouellez<sup>1</sup>, Denis Zorin<sup>1</sup></strong>

<small><sup>1</sup>New York University</small>

An implementation of [Seamless Parametrization in Penner Coordinates](https://dl.acm.org/doi/10.1145/3658202).

![Challenging parametrizations](media/teaser.jpg)

### Overview

This method generates an approximately isometric seamless parameterization of an input `obj` mesh with parametric cone angle and holonomy signature constraints. Retriangulation is often necessary to satisfy these constraints, so the initial mesh is intrinsically refined to produce an output mesh with a compatible parameterization.

## Installation

This code is now part of the [penner repository](../../README.md), together with the code of the other Penner coordinate papers. Build it from the repository root:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPENNER_WITH_GPL=ON
cmake --build build --parallel 8
```

The executables below are in `build/bin`. `PENNER_WITH_GPL=ON` builds the cross field generation, which uses CoMISo (GPL); see the main README.

## Usage

The core parameterization method is `build/bin/parametrize_seamless`. Its main arguments:

|flag | description| default|
| --- | --- | --- |
|`--mesh` | Mesh filepath| required|
|`--field` | Cross field: rotation form, `.ffield` or `.rosy` file| generated|
|`--cones` | Target cone filepath | computed from the field|
|`--output_dir` (`--output`, `-o`) | Output directory| `./`|
|`--remove_loop_constraints` | Remove the holonomy constraints of the homology basis loops| `false`|
|`--max_itr` | Maximum number of Newton iterations| `500`|
|`--error_eps` | Error convergence threshold| `0`|
|`--max_triangle_quality` | Regularize initial metric until quality measure below value (`0` for no regularization) | `0`|
|`--use_delaunay` | Perform Newton in Delaunay connectivity | `false`|
|`--fit_field` | Fit new cross field instead of using cones and field from file| `false`|
|`--optimize` | Optimize the uv map for distortion and field alignment (needs the uv optimization, see the main README) | `false`|
|`--output_suffix` | The output mesh is `<mesh><suffix>.obj` | `_param`|

`build/bin/parametrize_seamless --help` lists the others. The tool is also the Python function `penner.tools.parametrize_seamless`, with the same options as keyword arguments.

The input mesh must be a manifold surface with a single connected component. The input cone and field files can be generated with `build/bin/generate_field --method nrosy`, or they can generated algorithmically at runtime with the `--fit_field` flag. `.ffield` and `.rosy` field formats are also supported. The output is a refined mesh with a parameterization and a file of metric coordinate values.

## Figure Reproduction

Scripts to generate the figures of the paper are included in `figures`.

These scripts come unchanged from the paper's repository and have not been run against this repository: paths to executables and Python modules may need adjusting.

![Some example figures](media/myles-examples.jpg)

The models (with cone and field data) and cameras used in [Seamless Parametrization in Penner Coordinates](https://dl.acm.org/doi/10.1145/3658202) necessary for these scripts will be available soon;  `closed-myles`, `thingi10k-tetwild` and `cameras` must be copied to `data/closed-Myles`, `data/thingi10k-tetwild`, and `data/cameras` respectively.

A Conda environment must be activated (before compiling the code) with
```
conda env create -f environment.yml
conda activate curvature-metric
```
The figure bash scripts can then be run independently or in batch with
```
bash fig-all.sh
```

Note that most bash scripts generate an output directory with a JSON file specifying parameters for the parameterization and rendering pipeline python script `scripts/_pipeline.py`. Such JSON files can also be used for general batch parameterization and analysis.

### Library

Penner coordinates are global coordinates on the space of metrics on meshes with a fixed vertex set and topology, but varying connectivity, making it homeomorphic to the Euclidean space of dimension equal to the number of edges in the mesh, without any additional constraints imposed.

These coordinates underly the recent advances in parametrization with cone and holonomy angle constraints. To engender future work in this direction, we provide an independent library containing the data structures and methods for Penner coordinates at the [penner repository](../../README.md).

## Citation

```
@article{capouellez:2023:seamless,
author = {Capouellez, Ryan and Zorin, Denis},
title = {Seamless Parametrization in Penner Coordinates},
year = {2024},
issue_date = {July 2024},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
volume = {43},
number = {4},
issn = {0730-0301},
url = {https://doi.org/10.1145/3658202},
doi = {10.1145/3658202},
journal = {ACM Trans. Graph.},
month = {jul},
articleno = {61},
numpages = {13},
keywords = {parametrization, seamless, discrete metrics, cone metrics, conformal, intrinsic triangulation, penner coordinates}
}
```
