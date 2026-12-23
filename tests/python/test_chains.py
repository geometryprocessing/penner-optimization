"""Regression tests for the optional chain solver and the installed array API."""

import unittest

import numpy as np
import pytest

penner = pytest.importorskip("penner")
pytest.importorskip("scipy")

from penner_chains import _sector_targets, generate_field, parameterize, transfer_chains
from penner_chains.grouping import feature_chains, group_chains


def cylinder():
    """The bevel keeps both lower transitions below the 60 degree feature cutoff."""
    n = 12
    vertices = [[0., 0., -1.]]
    for radius, z in ((.6, -1.), (1., -.6), (1., 0.), (1., 1.), (.5, 1.)):
        for angle in np.arange(n) * (2 * np.pi / n):
            vertices.append([radius * np.cos(angle), radius * np.sin(angle), z])
    vertices.append([0., 0., 1.])
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.extend([[0, 1 + j, 1 + i], [len(vertices) - 1, 1 + 4*n + i, 1 + 4*n + j]])
        for k in range(4):
            a, b = 1 + k*n + i, 1 + k*n + j
            faces.extend([[a, b, b + n], [a, b + n, a + n]])
    start = 1 + 3*n
    loop = list(range(start, start + n)) + [start]
    return np.array(vertices), np.array(faces, dtype=np.int32), loop


class FeatureChainsTest(unittest.TestCase):
    def test_reversed_split_endpoints_preserve_feature(self):
        # Split feature 0-1 into 0-3-4-1. The middle segment has two
        # split vertices that record the same parent edge in opposite orders.
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        overlay = np.array([[0, 3, 2], [3, 4, 2], [4, 1, 2]], dtype=np.int32)
        endpoints = [(-1, -1)] * 3 + [(0, 1), (1, 0)]
        mask = np.array([[0, 0, 1]], dtype=np.int32)
        result = penner.generate_overlay_cut_mask(overlay, endpoints, faces, mask)
        np.testing.assert_array_equal(result, np.repeat(mask, 3, axis=0))

    def test_branch_and_edge_order(self):
        vertices = [[-2, 0, 0], [-1, 0, 0], [0, 0, 0], [1, 0, 0],
                    [2, 0, 0], [0, 0, 1], [0, 0, 2]]
        edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [2, 5], [5, 6]])
        expected = [[0, 1, 2, 3, 4], [2, 5, 6]]
        self.assertEqual(feature_chains(vertices, edges), expected)
        self.assertEqual(feature_chains(vertices, edges[::-1, ::-1]), expected)
        # Even when a second continuation is compatible, prefer the straight one.
        vertices[5:] = [[1, 0, 1], [2, 0, 2]]
        self.assertEqual(feature_chains(vertices, edges), expected)

    def test_crossing_uses_opposite_spokes_only(self):
        # 1 and 2 look straightest in 3D, but are adjacent in the surface fan.
        vertices = [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [-1, 0.2, 0], [0, 1, 0]]
        edges = [(0, i) for i in range(1, 5)]
        adjacent = {(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 1, 4)}
        paths, _ = group_chains(vertices, edges, 60, adjacent_sectors=adjacent)
        self.assertCountEqual(paths, [[1, 0, 3], [0, 2], [0, 4]])

    def test_inclusive_threshold(self):
        vertices = [[-1, 0, 0], [0, 0, 0], [1, np.sqrt(3), 0]]
        edges = [(0, 1), (1, 2)]
        self.assertEqual(feature_chains(vertices, edges), [[0, 1, 2]])
        self.assertEqual(feature_chains(vertices, edges, 59.99), [[0, 1], [1, 2]])

    def test_loop_with_one_sharp_corner(self):
        vertices = [[0, 0, 0], [3, 1, 0], [3, -1, 0]]
        edges = [(0, 1), (1, 2), (2, 0)]
        self.assertEqual(group_chains(vertices, edges, 120), ([[0, 1, 2, 0]], [0]))
        self.assertEqual(group_chains(vertices, edges, 180), ([[0, 1, 2, 0]], []))

    def test_loops(self):
        vertices = [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]]
        edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
        self.assertEqual(feature_chains(vertices, edges), [[0, 1], [0, 3], [1, 2], [2, 3]])
        self.assertEqual(feature_chains(vertices, edges, 90), [[0, 1, 2, 3, 0]])
        self.assertEqual(feature_chains(vertices, []), [])


class ChainAlignmentTest(unittest.TestCase):
    def test_validation(self):
        V, F, _ = cylinder()
        with self.assertRaisesRegex(ValueError, "closed"):
            generate_field(V, F[:-1], [])
        for paths in ([[0]], [[0, 0]], [[0, 1], [1, 0]], [[1, 3]], [[0, 1.5]], [[0, -1]]):
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                generate_field(V, F, paths)

    def test_order_and_identity(self):
        paths = [[0, 1, 2], [1, 3]]
        edges = [(5, 4), (1, 5), (3, 1), (0, 4), (2, 1)]
        self.assertEqual(transfer_chains(paths, edges, 4), [[0, 4, 5, 1, 2], [1, 3]])
        with self.assertRaisesRegex(ValueError, "Chain 0"):
            transfer_chains(paths, edges[:-1], 4)

    def test_junction(self):
        cut = np.arange(12, dtype=np.int32).reshape(-1, 3)
        mapping = np.array([0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1])
        paths = [[1, 0, 3], [2, 0, 4]]
        targets, _ = _sector_targets(cut, mapping, paths, True)
        self.assertEqual(targets, {0: 1, 3: 1, 6: 1, 9: 1})
        with self.assertRaisesRegex(ValueError, "vertex 0"):
            _sector_targets(cut, mapping, [[1, 0, 2]], True)
        mapping = np.array([0, 1, 2, 0, 2, 3, 0, 3, 1])
        targets, _ = _sector_targets(cut[:3], mapping, [[1, 0, 3], [0, 2]], True)
        self.assertEqual(targets, {0: 1, 3: 1, 6: 2})


@pytest.mark.parametrize("automatic", [False, True])
def test_closed_rim(tmp_path, monkeypatch, automatic):
    monkeypatch.chdir(tmp_path)
    V, F, loop = cylinder()
    field, result = parameterize(V, F, "auto" if automatic else [loop], strict=True)
    assert result["feature_chains"] == [loop]
    assert result["chain_report"] == dict(
        chains=1, edges=12, continuations=12, open_loops=[], exceptions=[])
    import penner

    original = penner.tools.generate_aligned_field_arrays(V, F)
    forest = {tuple(sorted(e)) for e in original["hard_feature_edges"]}
    assert len(forest) == 11
    assert {tuple(sorted(e)) for e in field["hard_feature_edges"]} == forest
    assert len(field["feature_edges"]) == 12
    # Both UV copies, including the closing edge.
    uv = result["uv"][result["FT"]]
    sides = {(a, tri[i-1]): xy[i] - xy[i-1]
             for tri, xy in zip(result["F"], uv) for i, a in enumerate(tri)}
    for a, b in zip(loop, loop[1:]):
        for d in (sides[a, b], sides[b, a]):
            assert min(abs(d)) < 1e-7 * np.linalg.norm(d)


def test_explicit_edges_bypass_detection(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    V, F, loop = cylinder()
    assert parameterize(V, F, [])[1]["chain_report"]["edges"] == 0
    field, result = parameterize(V, F, [loop[:2]], strict=True)
    assert len(field["fn_to_f_field"]) == len(field["F"])
    assert result["feature_chains"] == [[loop[0], len(V), loop[1]]]


def test_same_edges_different_continuations(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    V, F, _ = cylinder()
    # The vertical path meets the rim at vertex 37.
    path = [13, 25, 37, 38, 39]
    split, separate = parameterize(V, F, [path[:3], path[2:]], strict=True)
    joined, straight = parameterize(V, F, [path], strict=True)
    np.testing.assert_array_equal(split["feature_edges"], joined["feature_edges"])
    assert len(joined["hard_feature_edges"]) == 4
    assert separate["chain_report"]["continuations"] == 2
    assert straight["chain_report"]["continuations"] == 3
    assert straight["chain_report"]["exceptions"] == []


def test_default_rejects_incompatible_explicit_chains(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    V, F, _ = cylinder()
    paths = [[38, 37, 50], [49, 37, 48]]
    with pytest.raises(ValueError, match="vertex 37"):
        parameterize(V, F, paths)
    _, result = parameterize(V, F, paths, strict=False)
    assert result["feature_chains"] == paths
    assert result["chain_report"]["exceptions"]
