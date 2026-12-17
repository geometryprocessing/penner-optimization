"""Seamless parametrization of a closed mesh (docs/tutorials/seamless.md).

    python docs/examples/python/seamless.py [mesh.obj] [output directory]

Defaults: tests/data/organic/knot1.obj, written to ./knot1. The gallery
(docs/tools/build_gallery.py) runs the same function on its meshes.
"""

import sys

# --8<-- [start:run]
from pathlib import Path

import penner


def seamless(mesh, out):
    """Parametrize `mesh`, a closed, manifold and connected triangle mesh. Returns the refined
    mesh with its uv coordinates, out/param/<name>_param.obj."""
    mesh, out = Path(mesh), Path(out)
    name = mesh.stem
    out.mkdir(parents=True, exist_ok=True)

    # 1. A smooth cross field, out/<name>.ffield, next to a copy of the mesh, out/<name>.obj.
    penner.tools.generate_field(mesh=mesh.name, input_dir=str(mesh.parent), output_dir=str(out),
                                method="intrinsic", log_level="warn")

    # 2. A parametrization with the field's cones and holonomy, in a directory of its own:
    #    it also writes the field on the refined mesh, as <name>.ffield.
    penner.tools.parametrize_seamless(mesh=str(out / f"{name}.obj"),
                                      field=str(out / f"{name}.ffield"),
                                      output_dir=str(out / "param"), log_level="warn")
    return out / "param" / f"{name}_param.obj"
# --8<-- [end:run]


if __name__ == "__main__":
    mesh = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/data/organic/knot1.obj")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else mesh.stem)
    # --8<-- [start:call]
    result = seamless(mesh, out)
    print(result)
    # --8<-- [end:call]
