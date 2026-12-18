# Troubleshooting

## "Penner was built without CoMISo"

The build has no field generation: `PENNER_WITH_GPL` was off. Rebuild with
`-DPENNER_WITH_GPL=ON` (CMake) or `pip install -Ccmake.define.PENNER_WITH_GPL=ON .`, and check
`penner.features["comiso"]` ([installation](installation.md#build-options)). A build without it
can still parametrize with a field read from a file.

## "The cholmod solver needs a build with PENNER_WITH_GPL=ON"

`--solver cholmod` (`solver = "cholmod"`) uses SuiteSparse, which only the GPL build has. The
default solver, `ldlt`, needs nothing more: it is the default of the tools and of
`penner.NewtonParameters`, in every build.

Prefer `ldlt`. On the feature-aligned constraints CHOLMOD's factorization can fail ("matrix not
positive definite"): on the knob, 551 of the 615 features are left misaligned, after half a
minute, where `ldlt` aligns them all in a second. And `ldlt`'s results are reproducible: the same
input gives byte-identical files, run after run and between the tool and `penner.tools`.
CHOLMOD's are not guaranteed to be (its BLAS calls are not bitwise reproducible).

## Overwritten inputs

- `generate_field` writes a copy of its mesh as `<output_dir>/<mesh>`, with `<mesh>` as given:
  with the input directory as the output directory, it rewrites its input. Give it a copy, or
  another output directory.
- `parametrize_seamless` writes `<mesh>.ffield` into its output directory, which replaces an
  input field of that name there. Use another output directory, or `--no_write_field`.
- `generate_aligned_field` refines the mesh: with `--output_dir` the mesh's own directory, the
  refined mesh replaces the input under the same name.

## "no feature edge file ..."

`parameterize_aligned --use_existing_field` reads `<name>_features`, `<name>_hard_features` and
`<name>.ffield` from the input directory: run `generate_aligned_field` into that directory first.
A missing input file is an error (a `RuntimeError` in Python) that names it.

## Too much output

`generate_field` logs at the `debug` level by default, the other tools at `info`: pass
`--log_level warn` (`log_level="warn"`). CoMISo prints its solver statistics whatever the level.

## Warnings that are harmless

- `Trivial torus seen`: a genus 1 surface whose field has no singularity, such as
  `knot1.obj`.
- `Gauss-Bonnet error ...` at the `info` level: the cone angles' sum, checked against the
  surface's Euler characteristic; errors of order 1e-10 are rounding.

## The viewers show "Could not load the mesh"

The gallery's assets are generated, not committed: run `python docs/tools/build_gallery.py`
with the `penner` module installed ([installation](installation.md#this-documentation)).
