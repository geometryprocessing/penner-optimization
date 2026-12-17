# Tutorials

Each tutorial runs a pipeline on a mesh of the repository, first in Python, then with the
command line tools; both write the same files. The code shown is included from runnable
scripts, which the [gallery](../gallery/index.md) also runs:

| Tutorial | Python | Command line |
|---|---|---|
| [Seamless parametrization](seamless.md) | `docs/examples/python/seamless.py` | `docs/examples/cli/seamless.sh` |
| [Feature-aligned parametrization](feature-aligned.md) | `docs/examples/python/aligned.py` | `docs/examples/cli/aligned.sh` |

Run them from the repository root, with the `penner` module and tools installed with
`PENNER_WITH_GPL=ON` ([installation](../getting-started/installation.md)). Each takes a few
seconds.

The [Python API](../python-api.md) shows the same pipelines on arrays in memory, without files.

<div>
<penner-viewer example="knob_aligned" layout="3d-uv"></penner-viewer>
</div>
