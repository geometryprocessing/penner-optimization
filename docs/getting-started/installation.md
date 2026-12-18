# Installation

The build downloads most of its dependencies with CMake (Eigen, libigl, spdlog, CLI11, pybind11,
geometry-central, polysolve and, with `PENNER_WITH_GPL=ON`, CoMISo and SuiteSparse). It needs:

- a C++20 compiler and CMake 3.25 or newer;
- for the Python module, Python 3.9 or newer;
- optionally, HDF5 with its C++ interface (for `.h5` meshes and the uv optimization), and MPFR
  with GMP (for the high precision fallback of `parameterize_aligned`);
- with `PENNER_WITH_GPL=ON`, BLAS and LAPACK (SuiteSparse).

=== "Ubuntu"

    ```bash
    sudo apt-get install ninja-build libhdf5-dev libmpfr-dev libgmp-dev libopenblas-dev liblapack-dev
    ```

=== "macOS (Homebrew)"

    ```bash
    brew install ninja hdf5 mpfr
    ```

=== "Windows"

    CI builds on Windows with OpenBLAS, HDF5, MPFR and GMP from conda-forge; the environment is
    `scripts/ci/windows-environment.yml`.

## Python module and tools (pip)

From a clone of the repository:

```bash
git clone https://github.com/geometryprocessing/penner-optimization.git
cd penner-optimization
pip install -Ccmake.define.PENNER_WITH_GPL=ON .
```

This builds the `penner` module and the command line tools once, with scikit-build-core, and
installs both into the environment: the module into `site-packages`, the tools next to the
environment's `python`. Pass other [build options](#build-options) the same way,
`-Ccmake.define.<option>=<value>`. The pip build skips the viewers and the C++ tests.

Check what the build has:

```console
$ python -c "import penner; print(penner.features)"
{'comiso': True, 'suitesparse': True, 'uv_optimization': True, 'mpfr': True, 'hdf5': True, 'field': True, 'gpl': True}
```

`gpl` is true when any of the GPL parts is in. `field` is true in every build: the field
generators round their fields with polysolve's mixed-integer solver (MIT). Without `comiso`,
`field_solver="comiso"` (`--field_solver comiso`) is an error that names `PENNER_WITH_GPL`.

## C++ build (CMake)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPENNER_WITH_GPL=ON
cmake --build build --parallel 8
```

The executables are in `build/bin`. The Python module is written next to the helper packages in
`py/`: `PYTHONPATH=py python -c "import penner"`. Add `-G Ninja` for a faster build, and set
`CPM_SOURCE_CACHE` to a directory to share the downloaded dependencies between build
directories.

`scripts/ci/build_and_test.sh [build-dir] [cmake options]` configures, builds and runs what CI
runs: the C++ tests (`ctest`) and the Python tests (`pytest tests/python`), which also check that
the command line tools and `penner.tools` give byte-identical outputs.

## Build options

| Option | Default | Effect |
|---|---|---|
| `PENNER_WITH_GPL` | `OFF` | Build the parts that use GPL code: CoMISo (a second field solver), SuiteSparse (CHOLMOD), the uv optimization (`src/uv`, which solves with SuiteSparse) and the MPFR fallback. Off, the build contains no GPL code, and generates cross fields with polysolve's mixed-integer solver (MIT). |
| `USE_COMISO` | with `PENNER_WITH_GPL` | CoMISo's mixed-integer rounding, a second field solver for comparison (`--field_solver comiso`). |
| `USE_SUITESPARSE` | with `PENNER_WITH_GPL` | SuiteSparse CHOLMOD, for `--solver cholmod`. |
| `USE_UV_OPTIMIZATION` | with `PENNER_WITH_GPL` | The symmetric Dirichlet uv optimization (`--optimize`, `symmetric_dirichlet`) and the `Resolution` module. Needs HDF5. |
| `USE_MULTIPRECISION_OVERLAY` | `AUTO` | Recompute an overlay parametrization in high precision (MPFR) when the double precision one is inaccurate. `AUTO`: when MPFR is found and `PENNER_WITH_GPL` is on. |
| `USE_MULTIPRECISION` | `OFF` | High precision floating point everywhere (slow). Needs `PENNER_WITH_GPL`. |
| `USE_PYBIND` | `ON` | Build the Python module. |
| `ENABLE_VISUALIZATION` | `OFF` | Build the polyscope viewers (`--show_parameterization`, `view_*`). |
| `BUILD_CURVATURE_METRIC_TESTS` | `ON` | Build the C++ tests (off in the pip build). |
| `CHECK_VALIDITY` | `ON` | Check pre- and post-conditions (off in the pip build). |
| `PENNER_LIBS` | all | The modules to build, from `Field;Optimization;Holonomy;Feature;Resolution;Tools` ([modules](../concepts/modules.md)). |

`USE_COMISO`, `USE_SUITESPARSE` and `USE_UV_OPTIMIZATION` cannot be turned on without
`PENNER_WITH_GPL`; with it, each can be turned off. Which [license](../about/license.md) a
build is under depends on this switch.

## This documentation

The site is built with MkDocs from `docs/` (`mkdocs.yml`), from the repository root:

```bash
pip install -r docs/requirements.txt
mkdocs serve                     # http://127.0.0.1:8000
```

The viewers show the gallery's assets, which are generated, not committed. With the `penner`
module installed (`PENNER_WITH_GPL=ON`):

```bash
pip install -r docs/tools/requirements.txt
python docs/tools/build_gallery.py            # docs/gallery/assets/, about a minute
python docs/tools/build_gallery.py --posters  # and the posters (needs: playwright install chromium)
```

The viewer's source is `docs/viewer` (three.js); `npm install && npm run build` there rebuilds
`docs/assets/viewer/penner-viewer.min.js`. The figures come from `docs/tools/figures.py`, and
the C++ reference from Doxygen (`docs/Doxyfile.in`).
