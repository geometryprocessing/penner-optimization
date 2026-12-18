"""The gallery's pipelines (docs/gallery/examples.yaml, `pipeline: <function>`).

Each function runs the functions of a tutorial's example (docs/examples/python) on a mesh, in a
scratch directory `work`, so the gallery shows exactly what the page does, and returns the files
to show: {"input": view, "output": view}. A view names

    mesh      an OBJ file, with uv coordinates or not
    field     a .ffield on that mesh: its crosses, and with `cones: field` its singularities
    cones     "uv" (the uv coordinates' angle at each vertex), "field", or a file of target
              angles, one per vertex
    features  a file of feature edges (vertex pairs) or "obj" (the OBJ's line elements)

Called by docs/tools/build_gallery.py.
"""

import importlib.util
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "python"


def example(name):
    """docs/examples/python/<name>.py, as a module."""
    spec = importlib.util.spec_from_file_location(f"example_{name}", EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def seamless(mesh, work, options):
    """The seamless tutorial: a curvature-aligned field, then its parametrization."""
    name = mesh.stem
    result = example("seamless").seamless(mesh, work, **options)
    return {
        "input": {"mesh": work / f"{name}.obj", "field": work / f"{name}.ffield", "cones": "field"},
        "output": {"mesh": result, "field": work / "param" / f"{name}.ffield", "cones": "uv"},
    }


def aligned(mesh, work, options):
    """The feature-aligned tutorial: the features and an aligned field, then the
    parametrization."""
    name = mesh.stem
    result = example("aligned").aligned(mesh, work, **options)
    field = work / "field"
    return {
        "input": {"mesh": field / f"{name}.obj", "field": field / f"{name}.ffield", "cones": "field",
                  "features": field / f"{name}_features"},
        "output": {"mesh": result, "field": work / "param" / f"{name}.ffield", "cones": "uv",
                   "features": "obj"},
    }

