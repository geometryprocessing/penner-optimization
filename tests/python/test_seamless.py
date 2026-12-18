"""Properties of the parametrizations that hold on every platform: no flipped uv
triangles, edges glued isometrically across cuts and, with the full constraints,
transitions across cuts that are rotations by multiples of 90 degrees (seamless).

Meshes: tests/data/organic, from the organic30 set.
"""
import shutil
from pathlib import Path

import numpy as np
import pytest

penner = pytest.importorskip("penner")

if not penner.features["comiso"]:
    pytest.skip("built without CoMISo (PENNER_WITH_GPL=OFF)", allow_module_level=True)

DATA = Path(__file__).resolve().parents[1] / "data" / "organic"
MESHES = ["knot1", "genus3"]
TOLERANCE = 1e-7


def read_obj(path):
    """Positions, uvs, and the position and uv indices of each face."""
    V, UV, F, FT = [], [], [], []
    for line in open(path):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("vt "):
            UV.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("f "):
            corners = [c.split("/") for c in line.split()[1:4]]
            F.append([int(c[0]) - 1 for c in corners])
            FT.append([int(c[1]) - 1 for c in corners])
    return np.array(V), np.array(UV), np.array(F), np.array(FT)


def cut_transitions(path):
    """For each cut edge, its uv vector on both sides (same 3D orientation)."""
    _, UV, F, FT = read_obj(path)
    halfedges = {}
    for f in range(len(F)):
        for k in range(3):
            i, j = F[f, k], F[f, (k + 1) % 3]
            halfedges[(i, j)] = (FT[f, k], FT[f, (k + 1) % 3])
    pairs = []
    for (i, j), (ti, tj) in halfedges.items():
        if i > j or (j, i) not in halfedges:
            continue
        sj, si = halfedges[(j, i)]
        if (ti, tj) != (si, sj):
            pairs.append((UV[tj] - UV[ti], UV[sj] - UV[si]))
    return pairs


def check_parametrization(path, seamless):
    V, UV, F, FT = read_obj(path)
    assert len(UV) > 0 and len(F) > 0
    a, b, c = UV[FT[:, 0]], UV[FT[:, 1]], UV[FT[:, 2]]
    area = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    assert (area > 0).all(), f"{(area <= 0).sum()} flipped or degenerate uv triangles"

    pairs = cut_transitions(path)
    assert pairs, "no cut edges"
    for d1, d2 in pairs:
        n = max(np.linalg.norm(d1), np.linalg.norm(d2))
        assert abs(np.linalg.norm(d1) - np.linalg.norm(d2)) <= TOLERANCE * n
        if seamless:
            quarter_turns = [d1, np.array([-d1[1], d1[0]]), -d1, np.array([d1[1], -d1[0]])]
            assert min(np.linalg.norm(d2 - r) for r in quarter_turns) <= TOLERANCE * n


def run_in(tmp_path, mesh):
    shutil.copyfile(DATA / f"{mesh}.obj", tmp_path / f"{mesh}.obj")
    return tmp_path


@pytest.fixture
def cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize("mesh", MESHES)
def test_seamless(cwd, mesh):
    run_in(cwd, mesh)
    penner.tools.generate_field(mesh=f"{mesh}.obj", input_dir="./", method="nrosy",
                                log_level="warn")
    penner.tools.parametrize_seamless(mesh=f"{mesh}.obj", cones=f"{mesh}_Th_hat",
                                      field=f"{mesh}_kappa_hat", error_eps=1e-12,
                                      log_level="warn")
    check_parametrization(cwd / f"{mesh}_param.obj", seamless=True)


@pytest.mark.parametrize("mesh", MESHES)
def test_feature_aligned(cwd, mesh):
    run_in(cwd, mesh)
    penner.tools.generate_aligned_field(mesh=f"{mesh}.obj", output_dir=".", log_level="warn")
    penner.tools.parameterize_aligned(name=mesh, input_dir=".", output_dir=".",
                                      use_existing_field=True, log_level="warn")
    check_parametrization(cwd / f"{mesh}_opt.obj", seamless=True)


def test_free_cones_without_loop_constraints(cwd):
    """Free cone angles and no loop constraints: no flips, and isometric gluing, but
    transitions need not be quarter turns."""
    mesh = "knot1"
    run_in(cwd, mesh)
    penner.tools.generate_field(mesh=f"{mesh}.obj", input_dir="./", method="nrosy",
                                log_level="warn")
    penner.tools.parametrize_seamless(mesh=f"{mesh}.obj", error_eps=1e-12,
                                      use_initial_zero=True, use_free_cones=True,
                                      remove_loop_constraints=True, cones=f"{mesh}_Th_hat",
                                      field=f"{mesh}_kappa_hat", output_suffix="_opt",
                                      log_level="warn")
    check_parametrization(cwd / f"{mesh}_opt.obj", seamless=False)
