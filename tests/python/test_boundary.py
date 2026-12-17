"""Meshes with boundary in the feature-aligned pipeline, which handles them as their double.

The refined feature mesh keeps the input boundary, and no feature is a boundary edge; the
aligned parametrization has no flipped uv triangles, quarter-turn transitions across its cuts,
and both its aligned features and its boundary edges along the uv axes.

Meshes: knot1 of the optimization regression data (src/optimization/tests/regression, 92
boundary edges, unlike tests/data/organic/knot1.obj) and the aircraft of the conformal ideal
Delaunay examples (40 boundary edges).
"""
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

penner = pytest.importorskip("penner")

# every field generator rounds its cross field with CoMISo (GPL), which builds
# without PENNER_WITH_GPL leave out
needs_comiso = pytest.mark.skipif(not penner.features["comiso"],
                                  reason="built without CoMISo (PENNER_WITH_GPL=OFF)")

ROOT = Path(__file__).resolve().parents[2]
MESHES = {
    "knot1": ROOT / "src" / "optimization" / "tests" / "regression" / "knot1.obj",
    "aircraft": ROOT / "papers" / "conformal-ideal-delaunay" / "data" / "examples" / "aircraft.obj",
}
TOLERANCE = 1e-7


def read_obj(path):
    """Positions, uvs, the position and uv indices of each face, and the l lines."""
    V, UV, F, FT, L = [], [], [], [], []
    for line in open(path):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("vt "):
            UV.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("f "):
            corners = [c.split("/") for c in line.split()[1:4]]
            F.append([int(c[0]) - 1 for c in corners])
            if len(corners[0]) > 1 and corners[0][1]:
                FT.append([int(c[1]) - 1 for c in corners])
        elif line.startswith("l "):
            L.append([int(x) - 1 for x in line.split()[1:3]])
    return (np.array(V, dtype=np.float64), np.array(UV), np.array(F, dtype=np.int32),
            np.array(FT, dtype=np.int32), L)


def edge(i, j):
    return (min(i, j), max(i, j))


def edges(F):
    """The edges of a triangle mesh, and its boundary edges."""
    count = Counter(edge(f[k], f[(k + 1) % 3]) for f in F for k in range(3))
    return set(count), {e for e, n in count.items() if n == 1}


def areas(V, F):
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]),
                                axis=1)


@pytest.mark.parametrize("use_minimal_forest", [False, True])
@pytest.mark.parametrize("dihedral_angle", [60., 30.])
@pytest.mark.parametrize("mesh", MESHES)
def test_refined_feature_mesh(mesh, dihedral_angle, use_minimal_forest):
    V, _, F, _, _ = read_obj(MESHES[mesh])
    V_r, F_r, feature_edges, spanning_edges, fn_to_f = penner.generate_refined_feature_mesh(
        V, F, use_minimal_forest, dihedral_angle)
    V_r, F_r, fn_to_f = np.asarray(V_r), np.asarray(F_r), np.asarray(fn_to_f)

    # the refinement adds vertices and splits faces of the input copy only
    assert np.array_equal(V_r[:len(V)], V)
    assert len(fn_to_f) == len(F_r)
    assert fn_to_f.min() >= 0 and fn_to_f.max() < len(F)
    parent_areas = np.bincount(fn_to_f, weights=areas(V_r, F_r), minlength=len(F))
    assert np.allclose(parent_areas, areas(V, F), rtol=0., atol=1e-12)

    # the boundary is kept, and features are interior edges
    E, boundary = edges(F)
    E_r, boundary_r = edges(F_r)
    assert boundary and boundary_r == boundary
    features = {edge(i, j) for i, j in feature_edges}
    assert features and features <= E_r
    assert not features & boundary_r
    assert {edge(i, j) for i, j in spanning_edges} <= features

    # a field aligned to the features and the boundary needs at most one such edge per face
    for f in F_r:
        constrained = [edge(f[k], f[(k + 1) % 3]) in features | boundary_r for k in range(3)]
        assert sum(constrained) <= 1


def check_parametrization(path, num_boundary_edges):
    V, UV, F, FT, L = read_obj(path)
    a, b, c = UV[FT[:, 0]], UV[FT[:, 1]], UV[FT[:, 2]]
    area = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    assert (area > 0).all(), f"{(area <= 0).sum()} flipped or degenerate uv triangles"

    # uv edge of each halfedge
    halfedges = {}
    for f in range(len(F)):
        for k in range(3):
            halfedges[(F[f, k], F[f, (k + 1) % 3])] = (FT[f, k], FT[f, (k + 1) % 3])

    def is_axis_aligned(ti, tj):
        d = UV[tj] - UV[ti]
        return min(abs(d[0]), abs(d[1])) <= TOLERANCE * np.linalg.norm(d)

    # seamless across the cuts, and the boundary along the axes
    num_cut_edges, boundary = 0, []
    for (i, j), (ti, tj) in halfedges.items():
        if (j, i) not in halfedges:
            boundary.append((ti, tj))
            continue
        sj, si = halfedges[(j, i)]
        if i > j or (ti, tj) == (si, sj):
            continue
        num_cut_edges += 1
        d1, d2 = UV[tj] - UV[ti], UV[sj] - UV[si]
        n = max(np.linalg.norm(d1), np.linalg.norm(d2))
        quarter_turns = [d1, np.array([-d1[1], d1[0]]), -d1, np.array([d1[1], -d1[0]])]
        assert min(np.linalg.norm(d2 - r) for r in quarter_turns) <= TOLERANCE * n
    assert num_cut_edges > 0
    assert len(boundary) == num_boundary_edges
    assert all(is_axis_aligned(ti, tj) for ti, tj in boundary)

    # aligned features (l lines) along the axes
    for i, j in L:
        ti, tj = halfedges[(i, j)] if (i, j) in halfedges else halfedges[(j, i)]
        assert is_axis_aligned(ti, tj)
    return len(L)


@needs_comiso
@pytest.mark.parametrize("mesh", MESHES)
def test_feature_aligned(tmp_path, monkeypatch, mesh):
    """Both steps, which crashed on every mesh with boundary."""
    monkeypatch.chdir(tmp_path)
    shutil.copyfile(MESHES[mesh], tmp_path / f"{mesh}.obj")
    penner.tools.generate_aligned_field(mesh=f"{mesh}.obj", output_dir=".", log_level="warn")
    penner.tools.parameterize_aligned(name=mesh, input_dir=".", output_dir=".",
                                      use_existing_field=True, log_level="warn")

    _, _, F, _, _ = read_obj(MESHES[mesh])
    num_features = len(open(tmp_path / f"{mesh}_features").read().split()) // 2
    num_aligned = check_parametrization(tmp_path / f"{mesh}_opt.obj", len(edges(F)[1]))
    assert num_features > 0
    assert num_aligned == num_features


@pytest.mark.parametrize("tool", ["parametrize_seamless", "parameterize_aligned"])
def test_uv_optimization_with_boundary_is_a_clear_error(tmp_path, monkeypatch, tool):
    """The uv optimization supports only closed meshes: the tools say so before anything else."""
    monkeypatch.chdir(tmp_path)
    shutil.copyfile(MESHES["knot1"], tmp_path / "knot1.obj")
    options = ({"mesh": "knot1.obj"} if tool == "parametrize_seamless"
               else {"name": "knot1", "input_dir": "."})
    with pytest.raises(RuntimeError, match="does not support meshes with boundary"):
        getattr(penner.tools, tool)(optimize=True, log_level="warn", **options)
