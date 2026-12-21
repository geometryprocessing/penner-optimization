"""The in-memory tools (penner.tools.<tool>_arrays) and the file tools run the same code: the
arrays they return must be, bit for bit, what reading the files the tools write gives.

Meshes: tests/data/organic.
"""
import shutil
from pathlib import Path

import numpy as np
import pytest

penner = pytest.importorskip("penner")

DATA = Path(__file__).resolve().parents[1] / "data" / "organic"
MESHES = ["dino1", "shark"]


# ---------------------------------------------------------------------------------------------
# Reading the tools' files

def read_obj(path):
    """Positions, triangles, uv coordinates, uv triangles and "l" lines of an OBJ file."""
    V, F, UV, FT, L = [], [], [], [], []
    for line in open(path):
        tokens = line.split()
        if not tokens:
            continue
        if tokens[0] == "v":
            V.append([float(x) for x in tokens[1:4]])
        elif tokens[0] == "vt":
            UV.append([float(x) for x in tokens[1:3]])
        elif tokens[0] == "f":
            corners = [c.split("/") for c in tokens[1:4]]
            F.append([int(c[0]) - 1 for c in corners])
            if len(corners[0]) > 1 and corners[0][1]:
                FT.append([int(c[1]) - 1 for c in corners])
        elif tokens[0] == "l":
            L.append([int(tokens[1]) - 1, int(tokens[2]) - 1])
    as_int = lambda rows, columns: np.array(rows, dtype=np.int32).reshape(-1, columns)
    return (np.array(V, dtype=np.float64).reshape(-1, 3), as_int(F, 3),
            np.array(UV, dtype=np.float64).reshape(-1, 2), as_int(FT, 3), as_int(L, 2))


def read_values(path, dtype=np.float64):
    convert = float if dtype == np.float64 else int
    return np.array([convert(x) for x in Path(path).read_text().split()], dtype=dtype)


def read_rosy(path):
    count, order, *rows = Path(path).read_text().splitlines()
    assert order == "4"
    field = np.array([[float(x) for x in row.split()] for row in rows], dtype=np.float64)
    return field.reshape(int(count), 3)


def read_edges(path):
    rows = [line.split() for line in Path(path).read_text().splitlines() if line.strip()]
    return np.array(rows, dtype=np.int32).reshape(-1, 2)


def read_frame_field(path):
    return dict(zip(["reference_field", "theta", "kappa", "period_jump"],
                    penner.load_frame_field(str(path))))


# ---------------------------------------------------------------------------------------------
# Comparisons

def assert_identical(name, array, expected):
    """Same shape and values; for floating point values, the same bits (0. is not -0.)."""
    array, expected = np.asarray(array), np.asarray(expected)
    assert array.shape == expected.shape, f"{name}: shape {array.shape} != {expected.shape}"
    if expected.dtype.kind == "f":
        assert array.dtype == np.float64, f"{name}: dtype {array.dtype}"
        same = np.array_equal(array.view(np.uint64), expected.astype(np.float64).view(np.uint64))
    else:
        assert array.dtype.kind == "i", f"{name}: dtype {array.dtype}"
        same = np.array_equal(array, expected)
    assert same, f"{name}: different values"


def assert_matches(result, expected):
    assert set(result) == set(expected), f"keys {sorted(result)} != {sorted(expected)}"
    for name in expected:
        assert_identical(name, result[name], expected[name])


def mesh_arrays(mesh):
    V, F, _, _, _ = read_obj(DATA / f"{mesh}.obj")
    return V, F


def run_tool(tool, cwd, monkeypatch, **options):
    monkeypatch.chdir(cwd)
    getattr(penner.tools, tool)(**options)


# ---------------------------------------------------------------------------------------------
# generate_field and parametrize_seamless

def nrosy_field_files(work, stem):
    V, F, _, _, _ = read_obj(work / f"{stem}.obj")
    return {"V": V, "F": F, "rosy_field": read_rosy(work / f"{stem}.rosy"),
            "kappa_hat": read_values(work / f"{stem}_kappa_hat"),
            "Th_hat": read_values(work / f"{stem}_Th_hat")}


def seamless_files(work, stem, suffix, frame_field=False):
    V, F, uv, FT, _ = read_obj(work / f"{stem}{suffix}.obj")
    expected = {"V": V, "F": F, "uv": uv, "FT": FT,
                "fn_to_f_para": read_values(work / f"{stem}_fn_to_f_para", np.int32),
                "optimized_metric_coords": read_values(work / "optimized_metric_coords")}
    if frame_field:
        expected.update(read_frame_field(work / f"{stem}.ffield"))
    return expected


SEAMLESS_OPTIONS = dict(error_eps=1e-12, use_initial_zero=True, use_free_cones=True,
                        remove_loop_constraints=True, log_level="warn")


@pytest.mark.parametrize("mesh", MESHES)
@pytest.mark.parametrize("field", ["rosy_field", "kappa_hat"])
def test_nrosy_seamless(tmp_path, monkeypatch, mesh, field):
    """An N-RoSy field, then a parametrization with its cones."""
    shutil.copyfile(DATA / f"{mesh}.obj", tmp_path / "mesh.obj")
    run_tool("generate_field", tmp_path, monkeypatch, mesh="mesh.obj", input_dir="./",
             method="nrosy", log_level="warn")
    field_file = "mesh.rosy" if field == "rosy_field" else "mesh_kappa_hat"
    run_tool("parametrize_seamless", tmp_path, monkeypatch, mesh="mesh.obj", field=field_file,
             cones="mesh_Th_hat", output_suffix="_opt", write_field=False, **SEAMLESS_OPTIONS)

    V, F = mesh_arrays(mesh)
    generated = penner.tools.generate_field_arrays(V, F, method="nrosy", log_level="warn")
    assert generated.pop("warnings") == []
    assert_matches(generated, nrosy_field_files(tmp_path, "mesh"))

    result = penner.tools.parametrize_seamless_arrays(
        V, F, Th_hat=generated["Th_hat"], write_field=False, **{field: generated[field]},
        **SEAMLESS_OPTIONS)
    assert_matches(result, seamless_files(tmp_path, "mesh", "_opt"))


def test_intrinsic_seamless(tmp_path, monkeypatch):
    """A frame field, then a parametrization with it, its field carried over and the overlay."""
    mesh = "dino1"
    shutil.copyfile(DATA / f"{mesh}.obj", tmp_path / "mesh.obj")
    run_tool("generate_field", tmp_path, monkeypatch, mesh="mesh.obj", input_dir="./",
             method="intrinsic", log_level="warn")
    (tmp_path / "param").mkdir()
    run_tool("parametrize_seamless", tmp_path, monkeypatch, mesh="mesh.obj", field="mesh.ffield",
             output_dir="param", write_overlay=True, log_level="warn")

    V, F = mesh_arrays(mesh)
    generated = penner.tools.generate_field_arrays(V, F, method="intrinsic", log_level="warn")
    assert generated.pop("warnings") == []
    expected = read_frame_field(tmp_path / "mesh.ffield")
    expected["V"], expected["F"] = V, F
    assert_matches(generated, expected)

    frame_field = {k: generated[k] for k in ["reference_field", "theta", "kappa", "period_jump"]}
    result = penner.tools.parametrize_seamless_arrays(V, F, write_overlay=True, log_level="warn",
                                                      **frame_field)
    expected = seamless_files(tmp_path / "param", "mesh", "_param", frame_field=True)
    V_o, F_o, uv_o, FT_o, _ = read_obj(tmp_path / "param" / "mesh_overlay.obj")
    expected.update(V_overlay=V_o, F_overlay=F_o, uv_overlay=uv_o, FT_overlay=FT_o)
    assert_matches(result, expected)


def test_generated_field_seamless(tmp_path, monkeypatch):
    """No field given: parametrize_seamless generates one."""
    mesh = "dino1"
    shutil.copyfile(DATA / f"{mesh}.obj", tmp_path / "mesh.obj")
    run_tool("parametrize_seamless", tmp_path, monkeypatch, mesh="mesh.obj", log_level="warn",
             max_itr=20)
    V, F = mesh_arrays(mesh)
    result = penner.tools.parametrize_seamless_arrays(V, F, log_level="warn", max_itr=20)
    assert_matches(result, seamless_files(tmp_path, "mesh", "_param", frame_field=True))


# ---------------------------------------------------------------------------------------------
# generate_aligned_field and parameterize_aligned

def aligned_field_files(work, stem):
    V, F, _, _, _ = read_obj(work / f"{stem}.obj")
    expected = {"V": V, "F": F, "feature_edges": read_edges(work / f"{stem}_features"),
                "hard_feature_edges": read_edges(work / f"{stem}_hard_features"),
                "fn_to_f_field": read_values(work / f"{stem}_fn_to_f_field", np.int32)}
    expected.update(read_frame_field(work / f"{stem}.ffield"))
    return expected


def aligned_files(work, stem):
    V, F, uv, FT, L = read_obj(work / f"{stem}_opt.obj")
    corners = np.loadtxt(work / f"{stem}_uv_cone_corners", dtype=np.int32, ndmin=2)
    expected = {"V": V, "F": F, "uv": uv, "FT": FT, "feature_edges": L,
                "fn_to_f": read_values(work / f"{stem}_fn_to_f", np.int32),
                "fn_to_f_para": read_values(work / f"{stem}_fn_to_f_para", np.int32),
                "uv_cone_corners": corners}
    expected.update(read_frame_field(work / f"{stem}.ffield"))
    return expected


@pytest.mark.parametrize("mesh", MESHES)
def test_aligned(tmp_path, monkeypatch, mesh):
    """The features and an aligned field, then the feature-aligned parametrization with them."""
    shutil.copyfile(DATA / f"{mesh}.obj", tmp_path / "mesh.obj")
    run_tool("generate_aligned_field", tmp_path, monkeypatch, mesh="mesh.obj", output_dir="field",
             collapse_cones=True, move_cones=True, log_level="warn")
    run_tool("parameterize_aligned", tmp_path, monkeypatch, name="mesh", input_dir="field",
             output_dir="param", use_existing_field=True, full_itr=0, max_itr=0,
             do_reduction=False, log_level="warn")

    V, F = mesh_arrays(mesh)
    field = penner.tools.generate_aligned_field_arrays(V, F, collapse_cones=True, move_cones=True,
                                                       log_level="warn")
    assert_matches(field, aligned_field_files(tmp_path / "field", "mesh"))

    inputs = {k: field[k] for k in ["feature_edges", "hard_feature_edges", "reference_field",
                                     "theta", "kappa", "period_jump"]}
    result = penner.tools.parameterize_aligned_arrays(
        field["V"], field["F"], full_itr=0, max_itr=0, do_reduction=False, log_level="warn",
        **inputs)
    assert_matches(result, aligned_files(tmp_path / "param", "mesh"))


def test_aligned_generated_field(tmp_path, monkeypatch):
    """No field given: parameterize_aligned generates the features and the field."""
    mesh = "dino1"
    shutil.copyfile(DATA / f"{mesh}.obj", tmp_path / "mesh.obj")
    run_tool("parameterize_aligned", tmp_path, monkeypatch, name="mesh", input_dir="./",
             output_dir="./", log_level="warn")
    V, F = mesh_arrays(mesh)
    result = penner.tools.parameterize_aligned_arrays(V, F, log_level="warn")
    assert_matches(result, aligned_files(tmp_path, "mesh"))


# ---------------------------------------------------------------------------------------------
# The uv optimization, in builds that have it

@pytest.mark.skipif(not penner.features["uv_optimization"], reason="no uv optimization")
def test_uv_optimization(tmp_path, monkeypatch):
    mesh = "dino1"
    shutil.copyfile(DATA / f"{mesh}.obj", tmp_path / "mesh.obj")
    run_tool("generate_field", tmp_path, monkeypatch, mesh="mesh.obj", input_dir="./",
             method="nrosy", log_level="warn")
    run_tool("parametrize_seamless", tmp_path, monkeypatch, mesh="mesh.obj", field="mesh.rosy",
             cones="mesh_Th_hat", output_suffix="_opt", write_field=False, optimize=True,
             **SEAMLESS_OPTIONS)
    V, F = mesh_arrays(mesh)
    generated = penner.tools.generate_field_arrays(V, F, method="nrosy", log_level="warn")
    result = penner.tools.parametrize_seamless_arrays(
        V, F, rosy_field=generated["rosy_field"], Th_hat=generated["Th_hat"], write_field=False,
        optimize=True, **SEAMLESS_OPTIONS)
    assert_matches(result, seamless_files(tmp_path, "mesh", "_opt"))


@pytest.mark.skipif(penner.features["uv_optimization"], reason="has the uv optimization")
def test_uv_optimization_without_it_is_a_clear_error():
    V, F = mesh_arrays("dino1")
    with pytest.raises(RuntimeError, match="PENNER_WITH_GPL"):
        penner.tools.parametrize_seamless_arrays(V, F, optimize=True)
    with pytest.raises(RuntimeError, match="PENNER_WITH_GPL"):
        penner.tools.parameterize_aligned_arrays(V, F, optimize=True)


# ---------------------------------------------------------------------------------------------
# Arguments

def test_inputs_are_not_modified():
    V, F = mesh_arrays("dino1")
    V_copy, F_copy = V.copy(), F.copy()
    generated = penner.tools.generate_field_arrays(V, F, method="nrosy", log_level="warn")
    rosy_field, Th_hat = generated["rosy_field"].copy(), generated["Th_hat"].copy()
    penner.tools.parametrize_seamless_arrays(V, F, rosy_field=generated["rosy_field"],
                                             Th_hat=generated["Th_hat"], log_level="warn",
                                             max_itr=1)
    assert_identical("V", V, V_copy)
    assert_identical("F", F, F_copy)
    assert_identical("rosy_field", generated["rosy_field"], rosy_field)
    assert_identical("Th_hat", generated["Th_hat"], Th_hat)


def test_other_array_types():
    """Integer arrays of any width and row or column major arrays give the same results."""
    V, F = mesh_arrays("dino1")
    reference = penner.tools.generate_field_arrays(V, F, method="nrosy", log_level="warn")
    other = penner.tools.generate_field_arrays(np.asfortranarray(V), F.astype(np.int64),
                                               method="nrosy", log_level="warn")
    for name in ["rosy_field", "kappa_hat", "Th_hat"]:
        assert_identical(name, other[name], reference[name])


@pytest.mark.parametrize("tool, option", [
    ("generate_field_arrays", {"mesh": "mesh.obj"}),
    ("generate_field_arrays", {"output_dir": "out"}),
    ("parametrize_seamless_arrays", {"field": "mesh.rosy"}),
    ("parametrize_seamless_arrays", {"cones": "mesh_Th_hat"}),
    ("generate_aligned_field_arrays", {"mesh": "mesh.obj"}),
    ("parameterize_aligned_arrays", {"use_existing_field": True}),
    ("parameterize_aligned_arrays", {"checkpoint_frequency": 1}),
    ("generate_field_arrays", {"not_an_option": 1}),
])
def test_file_options_are_errors(tool, option):
    V, F = mesh_arrays("dino1")
    with pytest.raises(TypeError):
        getattr(penner.tools, tool)(V, F, **option)


def test_field_arguments():
    V, F = mesh_arrays("dino1")
    generated = penner.tools.generate_field_arrays(V, F, method="nrosy", log_level="warn")
    with pytest.raises(TypeError, match="one field"):
        penner.tools.parametrize_seamless_arrays(V, F, rosy_field=generated["rosy_field"],
                                                 kappa_hat=generated["kappa_hat"])
    with pytest.raises(TypeError, match="Th_hat"):
        penner.tools.parametrize_seamless_arrays(V, F, Th_hat=generated["Th_hat"])
    with pytest.raises(TypeError, match="all four"):
        penner.tools.parametrize_seamless_arrays(V, F, theta=np.zeros(len(F)))
    with pytest.raises(TypeError, match="all of them"):
        penner.tools.parameterize_aligned_arrays(V, F, feature_edges=np.zeros((0, 2), int))
    with pytest.raises(RuntimeError, match="one cone angle per vertex"):
        penner.tools.parametrize_seamless_arrays(V, F, rosy_field=generated["rosy_field"],
                                                 Th_hat=generated["Th_hat"][:-1])
    with pytest.raises(RuntimeError, match="#F x 3"):
        penner.tools.parametrize_seamless_arrays(V, F[:, :2], log_level="warn")
    with pytest.raises(RuntimeError, match="unknown log level"):
        penner.tools.generate_field_arrays(V, F, log_level="loud")


def test_invalid_mesh_is_an_error():
    V, F = mesh_arrays("dino1")
    # two copies of the mesh: two components
    V2 = np.vstack([V, V + 10.0])
    F2 = np.vstack([F, F + len(V)]).astype(np.int32)
    with pytest.raises(RuntimeError, match="multiple components"):
        penner.tools.generate_field_arrays(V2, F2, method="nrosy", log_level="off")
