# License

The code is [MIT](https://github.com/geometryprocessing/penner-optimization/blob/main/LICENSE): the library,
its modules, the command line tools, the Python module, the scripts and this documentation. A file
without a license header is MIT too.

A few files come from other projects and keep their own license; their headers say which:

| File | From | License | Built |
|---|---|---|---|
| `include/field/field/comiso.h`, the CoMISo interface | derived from CoMISo's `MISolver` | [GPL-3.0](https://github.com/geometryprocessing/penner-optimization/blob/main/LICENSE.GPL) | with `PENNER_WITH_GPL` |
| `src/cid/util/mpreal.h`, the MPFR C++ wrapper | Pavel Holoborodko | GPL | with `PENNER_WITH_GPL` and MPFR |
| `src/field/libigl/nrosy.*` | libigl | [MPL-2.0](https://github.com/geometryprocessing/penner-optimization/blob/main/LICENSE.MPL2) | always |
| `src/uv/include/autodiff_jakob.h` | Wenzel Jakob | LGPL-2.1 | with `USE_UV_OPTIMIZATION` |
| `cmake/eigen.cmake`, `cmake/boost.cmake` | Adobe | Apache-2.0 | build scripts |
| `cmake/patches/*.patch` | changes to libigl and Directional | the patched project's | build scripts |

`src/cid`, Conformal Ideal Delaunay, is MIT with its own copyright notice
([`src/cid/LICENSE`](https://github.com/geometryprocessing/penner-optimization/blob/main/src/cid/LICENSE)).

The dependencies the build downloads have their own licenses. The GPL ones are only built with
[`PENNER_WITH_GPL`](../getting-started/installation.md#build-options) on: CoMISo, a second
mixed-integer solver for the cross fields, and SuiteSparse's CHOLMOD supernodal module, SPQR and
UMFPACK, which the `cholmod` Newton solver and the uv optimization (`src/uv`) use. The cross
fields are rounded by [polysolve](https://github.com/polyfem/polysolve)'s mixed-integer solver
(MIT) in every build.

So:

- **the default build** (`PENNER_WITH_GPL=OFF`) contains no GPL code. It generates cross fields
  and parametrizes; it has no CoMISo, `cholmod` solver, uv optimization or MPFR fallback;
- **the full build** (`PENNER_WITH_GPL=ON`), which the tutorials and the gallery use, includes
  GPL code, and is distributed under the GPL as a whole.

`penner.features["gpl"]` says which build a Python module comes from.

The documentation's viewer bundles [three.js](https://threejs.org) (MIT); its license is in
`docs/assets/viewer/penner-viewer.min.js.LEGAL.txt`.
