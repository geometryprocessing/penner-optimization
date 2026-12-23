"""Ordered polylines on the 3D feature graph."""

from collections import defaultdict
from itertools import combinations

import numpy as np


def feature_chains(vertices, edges, max_turn_degrees=60.0):
    """Partition undirected feature edges at sharp turns, without changing vertex IDs.

    Walk from unpaired ends first. Remaining edges form smooth cycles, which
    repeat the starting vertex. A cycle with one sharp turn starts at that turn.
    """
    return group_chains(vertices, edges, max_turn_degrees)[0]


def group_chains(vertices, edges, max_turn_degrees, *, adjacent_sectors=None):
    """Also identify paths returning to their start without a continuation there."""
    vertices = np.asarray(vertices, dtype=float)
    if not 0 <= max_turn_degrees <= 180:
        raise ValueError("Expected a turn threshold in [0, 180] degrees")
    neighbors = defaultdict(set)
    for i, j in edges:
        a, b = int(i), int(j)
        if not (0 <= a < len(vertices) and 0 <= b < len(vertices)):
            raise ValueError("Feature vertex outside the mesh")
        neighbors[a].add(b)
        neighbors[b].add(a)

    continuation = {}
    for v, adjacent in neighbors.items():
        ids = sorted(adjacent)
        # More than four positive quarter-turn sectors cannot fit at a straight join.
        if adjacent_sectors is not None and len(ids) > 4:
            continue
        rays = vertices[ids] - vertices[v]
        lengths = np.linalg.norm(rays, axis=1)
        if not np.all(lengths > 0):
            raise ValueError(f"Undefined feature direction at vertex {v}")
        rays /= lengths[:, None]
        candidates = []
        for i, j in combinations(range(len(ids)), 2):
            if adjacent_sectors is not None and len(ids) == 4:
                if (v, ids[i], ids[j]) in adjacent_sectors:
                    continue
            turn = np.degrees(np.arctan2(np.linalg.norm(np.cross(rays[i], rays[j])),
                                         -np.dot(rays[i], rays[j])))
            if turn <= max_turn_degrees + 1e-9:
                candidates.append((turn, ids[i], ids[j]))
        # Straightest available pair first, with vertex IDs breaking ties.
        for _, a, b in sorted(candidates):
            if (v, a) not in continuation and (v, b) not in continuation:
                continuation[v, a] = b
                continuation[v, b] = a

    starts = sorted((v, w) for v in neighbors for w in neighbors[v])
    starts.sort(key=lambda edge: edge in continuation)
    unused = set(starts)
    chains, open_loops = [], []
    for a, b in starts:
        if (a, b) not in unused:
            continue
        chain = [a]
        while (a, b) in unused:
            unused.remove((a, b))
            unused.remove((b, a))
            chain.append(b)
            if (b, a) not in continuation:
                break
            a, b = b, continuation[b, a]
        if chain[0] == chain[-1] and (chain[0], chain[1]) not in continuation:
            open_loops.append(len(chains))
        chains.append(chain)
    return chains, open_loops
