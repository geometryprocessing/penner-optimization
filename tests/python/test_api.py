"""The Python module's behaviour on its own: defaults that match the tools, errors raised as
exceptions (never a process exit), outputs that are written or an error, and the bindings the
module registers.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

penner = pytest.importorskip("penner")

from test_tools import DATA, assert_same_outputs, executable, run_cli, run_python

ROOT = Path(__file__).resolve().parents[2]


def read_obj(path):
    """Positions (#V x 3) and triangles (#F x 3) of an OBJ file."""
    V, F = [], []
    for line in open(path):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            F.append([int(c.split("/")[0]) - 1 for c in line.split()[1:4]])
    return np.array(V, dtype=np.float64), np.array(F, dtype=np.int32)


def run_isolated(code, cwd):
    """Runs Python code in a new interpreter with this penner module: a call that exits the
    process cannot take pytest with it."""
    env = dict(os.environ)
    module_dir = str(Path(penner.__file__).resolve().parent)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [module_dir, env.get("PYTHONPATH")]))
    return subprocess.run([sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True,
                          text=True)


def test_newton_solver_default_is_the_tools():
    """ldlt in every build, as the tools: results do not depend on PENNER_WITH_GPL."""
    assert penner.NewtonParameters().solver == "ldlt"
    assert penner.tools.ParametrizeSeamlessOptions().solver == "ldlt"
    assert penner.tools.ParameterizeAlignedOptions().solver == "ldlt"


def test_feature_aligned_with_default_parameters(tmp_path, monkeypatch):
    """With CHOLMOD as the default, 551 of the knob's 615 features were left misaligned."""
    monkeypatch.chdir(tmp_path)  # the Newton logs go to the working directory
    V, F = read_obj(ROOT / "data" / "organic" / "knob.obj")
    V, F, feature_edges, hard_feature_edges, reference_field, theta, kappa, period_jump = (
        penner.generate_feature_aligned_frame_field(V, F, penner.FieldParameters()))
    _, F_r, uv_r, _, aligned, misaligned, *_ = penner.generate_feature_aligned_parameterization(
        V, F, feature_edges, hard_feature_edges, reference_field, theta, kappa, period_jump,
        penner.NewtonParameters())
    assert len(feature_edges) > 0
    assert len(misaligned) == 0
    assert np.isfinite(np.asarray(uv_r)).all()


def test_generate_field_creates_its_output_directory(tmp_path):
    shutil.copyfile(DATA / "dino1.obj", tmp_path / "mesh.obj")
    for backend, run in [("cli", run_cli), ("python", run_python)]:
        run("generate_field", tmp_path, mesh="mesh.obj", input_dir="./",
            output_dir=f"out/{backend}", method="nrosy", log_level="warn")
    assert (tmp_path / "out" / "python" / "mesh_Th_hat").exists()
    assert_same_outputs(tmp_path / "out" / "cli", tmp_path / "out" / "python")


def test_unusable_output_directory_is_an_error(tmp_path):
    shutil.copyfile(DATA / "dino1.obj", tmp_path / "mesh.obj")
    (tmp_path / "taken").write_text("a file, not a directory\n")
    for tool, options in [
        ("generate_field", dict(mesh="mesh.obj", input_dir="./")),
        ("parameterize_aligned", dict(name="mesh", input_dir="./")),
    ]:
        with pytest.raises(RuntimeError):
            run_python(tool, tmp_path, output_dir="taken", **options)


def test_missing_inputs_are_exceptions(tmp_path):
    """The readers used to call exit(): a missing file ended the Python interpreter."""
    shutil.copyfile(DATA / "dino1.obj", tmp_path / "mesh.obj")
    code = "\n".join([
        "import penner",
        "calls = [",
        "    lambda: penner.tools.parameterize_aligned(name='mesh', input_dir='./',",
        "                                              output_dir='out', use_existing_field=True),",
        "    lambda: penner.load_feature_edges('missing_features'),",
        "    lambda: penner.load_mesh_edges('missing.obj', 'l'),",
        "]",
        "for call in calls:",
        "    try:",
        "        call()",
        "        print('result: no error')",
        "    except RuntimeError as error:",
        "        print('result: RuntimeError:', error)",
    ])
    result = run_isolated(code, tmp_path)
    assert result.returncode == 0, result.stderr
    # the library logs to stdout too
    lines = [line[len("result: "):] for line in result.stdout.splitlines()
             if line.startswith("result: ")]
    assert len(lines) == 3, result.stdout
    assert all(line.startswith("RuntimeError:") for line in lines), result.stdout
    assert "mesh_features" in lines[0]
    assert "missing_features" in lines[1]
    assert "missing.obj" in lines[2]

    # the command line tool reports it too, with a failure status
    command = [executable("parameterize_aligned"), "--name", "mesh", "--input_dir",
               "./", "--output_dir", "out", "--use_existing_field=true"]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0
    assert "mesh_features" in result.stdout + result.stderr


@pytest.mark.skipif(sys.platform != "win32", reason="Windows hands out closed handle values again")
def test_log_goes_to_the_current_stdout(tmp_path):
    """The log follows stdout when the host moves it after the import, as pytest's output
    capture does around every test. The module's logger used to keep the handle stdout had at
    the import: once it was closed, Windows gave its value to a file opened next, and the log
    went into that file (iteration_stability_log.csv in test_cli_and_python_agree)."""
    shutil.copyfile(DATA / "dino1.obj", tmp_path / "mesh.obj")
    code = "\n".join([
        "import ctypes, os, tempfile",
        "from ctypes import wintypes",
        "kernel32 = ctypes.WinDLL('kernel32')",
        "kernel32.CreateFileW.restype = wintypes.HANDLE",
        "kernel32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,",
        "                                 wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD,",
        "                                 wintypes.HANDLE]",
        "kernel32.CloseHandle.argtypes = [wintypes.HANDLE]",
        "saved = os.dup(1)",
        "capture = tempfile.TemporaryFile()",
        "os.dup2(capture.fileno(), 1)",
        "import penner",
        "os.close(1)",
        "# GENERIC_WRITE, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL: gets the handle value just freed",
        "other = kernel32.CreateFileW(os.path.abspath('other.txt'), 0x40000000, 0, None, 2,",
        "                             0x80, None)",
        "os.dup2(saved, 1)",
        "try:",
        "    penner.tools.parameterize_aligned(name='mesh', input_dir='./', output_dir='out',",
        "                                      use_existing_field=True)",
        "except RuntimeError:",
        "    pass",
        "kernel32.CloseHandle(other)",
    ])
    result = run_isolated(code, tmp_path)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "other.txt").read_text() == ""
    assert "optimizing mesh at" in result.stdout


def test_bindings_are_registered():
    """The init functions of the holonomy, feature and resolution bindings that the module
    did not call."""
    names = [
        "HomotopyBasisGenerator", "IntrinsicNRosyField", "compute_mesh_quality",  # holonomy
        "IntrinsicRefinementMesh", "load_mesh_edges", "write_seams", "compute_feature_alignment",
    ]
    if penner.features["uv_optimization"]:  # the resolution module needs it (and HDF5)
        names += ["compute_quad_lengths", "compute_quad_angles", "compute_scaled_jacobian"]
    assert [name for name in names if not hasattr(penner, name)] == []


def test_load_mesh_edges(tmp_path):
    path = tmp_path / "edges.obj"
    path.write_text("# the first line is skipped\nv 0 0 0\nv 1 0 0\nv 0 1 0\nl 1 2\nl 2 3\n")
    assert [list(edge) for edge in penner.load_mesh_edges(str(path), "l")] == [[0, 1], [1, 2]]


needs_uv_optimization = pytest.mark.skipif(
    not penner.features["uv_optimization"], reason="needs the uv optimization (USE_UV_OPTIMIZATION)")


@needs_uv_optimization
def test_uv_optimization_defaults_are_the_tools():
    """penner.SymDirParameters() has the settings of apps/symdir.json, which the tools use
    without --json."""
    params = penner.SymDirParameters()
    config = json.loads((ROOT / "apps" / "symdir.json").read_text())
    # settings in the file that the uv optimization does not read
    unread = {"do_swap", "do_collapse", "do_split", "split_thresh", "use_envelope",
              "global_upsample", "p_energy", "E_worst_2_target"}
    assert {name for name in config if not hasattr(params, name)} == unread
    different = {name: (getattr(params, name), value) for name, value in config.items()
                 if name not in unread and getattr(params, name) != value}
    assert different == {}


@pytest.fixture
def seamless_dino1(tmp_path, monkeypatch):
    """The seamless parametrization of dino1 and its field directions, for the uv optimization."""
    monkeypatch.chdir(tmp_path)  # the Newton logs go to the working directory
    V, F = read_obj(DATA / "dino1.obj")
    return penner.parametrize_seamless(V, F, penner.FieldParameters(), penner.NewtonParameters())


def signed_areas(uv, FT):
    a, b, c = uv[FT[:, 0]], uv[FT[:, 1]], uv[FT[:, 2]]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


@needs_uv_optimization
def test_uv_optimization_with_default_parameters(seamless_dino1):
    """The default settings optimize as apps/symdir.json does. They used to crash: do_newton was
    off, and the Newton direction read an empty Hessian."""
    V_r, F_r, uv_r, FT_r, Du, Dv = seamless_dino1
    uv = penner.optimize_seamless_parameterization(
        V_r, F_r, uv_r, FT_r, Du, Dv, penner.SymDirParameters())
    uv_file = penner.optimize_seamless_parameterization(
        V_r, F_r, uv_r, FT_r, Du, Dv, penner.load_parameters(str(ROOT / "apps" / "symdir.json")))
    assert np.array_equal(uv, uv_file)
    assert not np.allclose(uv, uv_r)
    assert (signed_areas(uv, FT_r) > 0).all()


@needs_uv_optimization
def test_uv_optimization_without_newton(seamless_dino1):
    """Without the Hessian, a Newton direction is an error (not a crash); the gradient works."""
    V_r, F_r, uv_r, FT_r, Du, Dv = seamless_dino1
    params = penner.SymDirParameters()
    params.do_newton = False
    with pytest.raises(ValueError, match="do_newton"):
        penner.optimize_seamless_parameterization(V_r, F_r, uv_r, FT_r, Du, Dv, params)
    params.solver_type = "gradient"
    params.max_iters = 5
    uv = penner.optimize_seamless_parameterization(V_r, F_r, uv_r, FT_r, Du, Dv, params)
    assert not np.allclose(uv, uv_r)
    assert (signed_areas(uv, FT_r) > 0).all()
