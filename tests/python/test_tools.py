"""The command line tools and penner.tools run the same code: same inputs and
options must give byte-identical output files.

The executables are looked up in PENNER_BIN_DIR, else on PATH (pip install puts
them in the environment's bin directory).
"""
import filecmp
import os
import shutil
import subprocess
from pathlib import Path

import pytest

penner = pytest.importorskip("penner")

# every field generator rounds its cross field with CoMISo (GPL), which builds
# without PENNER_WITH_GPL leave out
needs_comiso = pytest.mark.skipif(not penner.features["comiso"],
                                  reason="built without CoMISo (PENNER_WITH_GPL=OFF)")

DATA = Path(__file__).resolve().parents[1] / "data" / "organic"
MESHES = ["dino1", "shark"]
# files that record timings or iteration logs, not results
VOLATILE = {"iteration_timing_log.csv", "iteration_data_log.csv"}


def executable(tool):
    bin_dir = os.environ.get("PENNER_BIN_DIR")
    if bin_dir:
        path = shutil.which(tool, path=bin_dir)  # adds .exe on Windows
    else:
        path = shutil.which(tool)
    if not path or not os.access(path, os.X_OK):
        pytest.skip(f"{tool} executable not found (set PENNER_BIN_DIR)")
    return path


def run_cli(tool, cwd, **options):
    command = [executable(tool)]
    for name, value in options.items():
        if isinstance(value, bool):
            command.append(f"--{name}={'true' if value else 'false'}")
        else:
            command += [f"--{name}", str(value)]
    subprocess.run(command, cwd=cwd, check=True, capture_output=True)


def run_python(tool, cwd, **options):
    previous = os.getcwd()
    os.chdir(cwd)
    try:
        getattr(penner.tools, tool)(**options)
    finally:
        os.chdir(previous)


def assert_same_outputs(a, b):
    names_a = {p.name for p in a.iterdir()} - VOLATILE
    names_b = {p.name for p in b.iterdir()} - VOLATILE
    assert names_a == names_b
    for name in sorted(names_a):
        assert filecmp.cmp(a / name, b / name, shallow=False), f"{name} differs"


def seamless_steps(run, cwd):
    """An N-RoSy field, then a parametrization with its cones and rotation form, the cone
    angles free and no loop constraints."""
    run("generate_field", cwd, mesh="mesh.obj", input_dir="./", method="nrosy")
    run("parametrize_seamless", cwd, mesh="mesh.obj", error_eps=1e-12, use_initial_zero=True,
        use_free_cones=True, remove_loop_constraints=True, cones="mesh_Th_hat",
        field="mesh_kappa_hat", output_suffix="_opt", log_level="warn")


def aligned_steps(run, cwd):
    """The features and an aligned field, then the feature-aligned parametrization."""
    run("generate_aligned_field", cwd, mesh="./mesh.obj", output_dir="./", move_cones=True)
    run("parameterize_aligned", cwd, name="mesh", input_dir="./", output_dir="./",
        use_existing_field=True)


@needs_comiso
@pytest.mark.parametrize("mesh", MESHES)
@pytest.mark.parametrize("steps", [seamless_steps, aligned_steps])
def test_cli_and_python_agree(tmp_path, mesh, steps):
    results = {}
    for backend, run in [("cli", run_cli), ("python", run_python)]:
        work = tmp_path / backend
        work.mkdir()
        shutil.copyfile(DATA / f"{mesh}.obj", work / "mesh.obj")
        steps(run, work)
        results[backend] = work
    assert (results["cli"] / "mesh_opt.obj").exists()
    assert_same_outputs(results["cli"], results["python"])


def test_options_match_command_line():
    """Every Python option is also a long command line option."""
    tools = {
        "generate_field": penner.tools.GenerateFieldOptions,
        "parametrize_seamless": penner.tools.ParametrizeSeamlessOptions,
        "generate_aligned_field": penner.tools.GenerateAlignedFieldOptions,
        "parameterize_aligned": penner.tools.ParameterizeAlignedOptions,
    }
    for tool, options in tools.items():
        help_text = subprocess.run([executable(tool), "--help"], capture_output=True,
                                   text=True, check=True).stdout
        for field in options.fields:
            assert f"--{field}" in help_text, f"{tool}: --{field} missing"


def test_unknown_option_is_an_error():
    with pytest.raises(TypeError):
        penner.tools.generate_field(mesh="x.obj", not_an_option=1)


@pytest.mark.skipif(penner.features["comiso"], reason="built with CoMISo")
@pytest.mark.parametrize("method", ["intrinsic", "nrosy"])
def test_field_without_comiso_is_a_clear_error(tmp_path, method):
    shutil.copyfile(DATA / "dino1.obj", tmp_path / "mesh.obj")
    with pytest.raises(RuntimeError, match="PENNER_WITH_GPL"):
        run_python("generate_field", tmp_path, mesh="mesh.obj", input_dir="./",
                   method=method)
    result = subprocess.run([executable("generate_field"), "--mesh", "mesh.obj",
                             "--input_dir", "./", "--method", method],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0
    assert "PENNER_WITH_GPL" in result.stdout + result.stderr


def test_features():
    assert set(penner.features) == {"comiso", "suitesparse", "uv_optimization", "mpfr",
                                    "hdf5", "gpl"}
    gpl_parts = ["comiso", "suitesparse", "uv_optimization", "mpfr"]
    assert penner.features["gpl"] == any(penner.features[name] for name in gpl_parts)
