"""Feature-aligned seamless parametrization (docs/tutorials/feature-aligned.md).

    python docs/examples/python/aligned.py [mesh.obj] [output directory]

Defaults: data/organic/knob.obj, written to ./knob. The gallery (docs/tools/build_gallery.py)
runs the same function on its meshes.
"""

import sys

# --8<-- [start:run]
from pathlib import Path

import penner


def aligned(mesh, out, dihedral_angle=60.0):
    """Parametrize `mesh`, a closed, manifold and connected triangle mesh, aligned to its sharp
    edges: those whose faces' normals differ by more than `dihedral_angle` degrees. Returns the
    refined mesh with its uv coordinates and its feature edges, out/param/<name>_opt.obj."""
    mesh, out = Path(mesh), Path(out)
    name = mesh.stem

    # 1. The features, the mesh refined along them (out/field/<name>.obj, with the features
    #    <name>_features and <name>_hard_features) and a cross field aligned to them
    #    (out/field/<name>.ffield).
    penner.tools.generate_aligned_field(mesh=str(mesh), output_dir=str(out / "field"),
                                        dihedral_angle=dihedral_angle, log_level="warn")

    # 2. The parametrization of the refined mesh with that field and those features.
    penner.tools.parameterize_aligned(name=name, input_dir=str(out / "field"),
                                      output_dir=str(out / "param"), use_existing_field=True,
                                      log_level="warn")
    return out / "param" / f"{name}_opt.obj"
# --8<-- [end:run]


if __name__ == "__main__":
    mesh = Path(sys.argv[1] if len(sys.argv) > 1 else "data/organic/knob.obj")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else mesh.stem)
    # --8<-- [start:call]
    result = aligned(mesh, out)
    print(result)
    # --8<-- [end:call]
