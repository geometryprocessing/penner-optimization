"""Prescribed feature paths for Penner's existing-field parametrization API."""

from collections import defaultdict
from numbers import Integral

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from .grouping import group_chains


def _edge(a, b):
    return (a, b) if a < b else (b, a)


def _edges(chains):
    return [(a, b) for chain in chains for a, b in zip(chain, chain[1:])]


def _turns(chains, open_loops=()):
    for index, chain in enumerate(chains):
        path = chain + chain[1:2] if chain[0] == chain[-1] and index not in open_loops else chain
        for a, v, b in zip(path, path[1:], path[2:]):
            yield index, a, v, b


def _mesh_edges(faces):
    edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
    return np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)


def _validate_chains(edges, chains):
    mesh = set(map(tuple, edges))
    seen = set()
    result = []
    for index, chain in enumerate(chains):
        if not isinstance(chain, (list, tuple, np.ndarray)) or len(chain) < 2:
            raise ValueError(f"Chain {index} needs at least two integer vertex IDs")
        if any(isinstance(v, bool) or not isinstance(v, Integral) for v in chain):
            raise ValueError(f"Chain {index} needs at least two integer vertex IDs")
        path = list(map(int, chain))
        for a, b in zip(path, path[1:]):
            edge = _edge(a, b)
            if edge not in mesh or edge in seen:
                raise ValueError(f"Chain {index}: repeated or missing mesh edge {edge}")
            seen.add(edge)
        result.append(path)
    return result


def transfer_chains(chains, new_edges, old_count):
    """Trace subdivided edges using retained vertex IDs, even after geometric smoothing."""
    neighbors = defaultdict(list)
    for a, b in new_edges:
        neighbors[int(a)].append(int(b))
        neighbors[int(b)].append(int(a))
    paths = {}
    for a in sorted(v for v in neighbors if v < old_count):
        for b in neighbors[a]:
            path = [a, b]
            while path[-1] >= old_count:
                options = neighbors[path[-1]]
                if len(options) != 2:
                    raise ValueError(f"Invalid feature subdivision at {path[-1]}")
                path.append(options[0] if options[0] != path[-2] else options[1])
            paths[a, path[-1]] = path
    result = []
    for index, chain in enumerate(chains):
        refined = [chain[0]]
        for a, b in zip(chain, chain[1:]):
            if (a, b) not in paths:
                raise ValueError(f"Chain {index}: lost feature edge {a, b} during refinement")
            refined.extend(paths[a, b][1:])
        result.append(refined)
    if len(_edges(result)) != len(new_edges):
        raise ValueError("Unexpected feature edges after refinement")
    return result


def _split_isolated(vertices, faces, chains):
    # Cutting a lone edge with two degree-one ends would leave its endpoints
    # glued on both sides. Subdivide it to give the cut two distinct sides.
    edges = _edges(chains)
    degree = np.bincount(np.asarray(edges, dtype=int).ravel())
    mids = {}
    for a, b in edges:
        if degree[a] == degree[b] == 1:
            mids[_edge(a, b)] = len(vertices) + len(mids)
    if not mids:
        return vertices, faces, chains, np.arange(len(faces))
    points = [(vertices[a] + vertices[b]) / 2 for a, b in mids]
    triangles, parents = [], []
    for i, tri in enumerate(faces):
        for j in range(3):
            a, b, c = tri[j], tri[(j + 1) % 3], tri[(j + 2) % 3]
            m = mids.get(_edge(a, b))
            if m is not None:
                triangles.extend(((a, m, c), (m, b, c)))
                parents.extend((i, i))
                break
        else:
            triangles.append(tri)
            parents.append(i)
    paths = [[c[0], mids[_edge(*c)], c[1]] if len(c) == 2 and _edge(*c) in mids else c
             for c in chains]
    return np.vstack((vertices, points)), np.asarray(triangles, dtype=np.int32), paths, np.array(parents)


def _dual_edges(faces):
    """Opposite corners of each interior edge and endpoints in the first face orientation."""
    f, i = np.indices(faces.shape)
    a, b = np.roll(faces, -1, axis=1), np.roll(faces, 1, axis=1)
    key = np.minimum(a, b).astype(np.int64) * (int(faces.max()) + 1) + np.maximum(a, b)
    order = np.argsort(key.ravel())
    paired = np.diff(key.ravel()[order]) == 0
    left, right = order[:-1][paired], order[1:][paired]
    return (a.flat[left], b.flat[left], (f.flat[left], i.flat[left]), (f.flat[right], i.flat[right]))


def _boundary_rays(cut, original):
    # Each boundary vertex of the cut mesh represents a sector between two
    # feature rays. A through pair needs two quarter turns on either side.
    rays = defaultdict(set)
    incident = defaultdict(set)
    edges, counts = _mesh_edges(cut)
    for a, b in edges[counts == 1]:
        rays[a].add(original[b])
        rays[b].add(original[a])
        incident[original[a]].add(original[b])
        incident[original[b]].add(original[a])
    return rays, incident


def _sector_targets(cut, original, chains, strict, open_loops=()):
    rays, incident = _boundary_rays(cut, original)
    pairs = defaultdict(list)
    for index, a, v, b in _turns(chains, open_loops):
        pairs[v].append((index, {a, b}))
    targets = {}
    for u, ends in rays.items():
        v = original[u]
        if v not in pairs:
            continue
        degree = len(incident[v])
        if degree > 4 or (degree == 4 and any(pair == ends for _, pair in pairs[v])):
            if not strict:
                continue
            index = next((i for i, pair in pairs[v] if pair == ends), pairs[v][0][0])
            raise ValueError(f"Chain {index}, vertex {v}: incompatible straight axis-aligned junction")
        targets[u] = 2 if degree == 2 or ends == pairs[v][0][1] else 1
    return targets, rays


def _constrain_jumps(points, cut, original, chains, theta, kappa, jumps, strict, open_loops):
    """Route integer quarter turns on the cut mesh before Penner builds its metric."""
    targets, boundary = _sector_targets(cut, original, chains, strict, open_loops)
    if not targets:
        return jumps
    a, b, left, right = _dual_edges(cut)
    rotation = (theta[left[0]] - theta[right[0]] + kappa[left]) * (2 / np.pi) + jumps[left]
    n = len(points)
    # Penner adds oriented rotation at the tip of a halfedge. Opposite
    # halfedges have opposite signs and the cut boundary has zero rotation.
    incidence = sparse.coo_matrix((np.tile([-1., 1.], len(a)),
                                   (np.column_stack((a, b)).ravel(), np.repeat(np.arange(len(a)), 2))),
                                  shape=(n, len(a))).tocsr()
    triangles = points[cut]
    x = np.roll(triangles, -1, axis=1) - triangles
    y = np.roll(triangles, 1, axis=1) - triangles
    corners = np.arctan2(np.linalg.norm(np.cross(x, y), axis=2), (x * y).sum(axis=2))
    angles = np.bincount(cut.ravel(), corners.ravel(), minlength=n)
    quarters = angles * (2 / np.pi) + incidence @ rotation
    if np.max(abs(quarters - np.rint(quarters))) > 1e-5:
        raise ValueError("Penner field has non-integral sector angles")
    quarters = np.rint(quarters)
    if all(quarters[u] == target for u, target in targets.items()):
        return jumps
    goal = np.maximum(quarters, 1.)
    goal[list(targets)] = list(targets.values())

    # Min-cost flow. Each unit of jump moves one quarter turn between the
    # endpoints. Slack arcs permit new cones away from prescribed vertices.
    # This signed incidence matrix is totally unimodular.
    cost = np.full(n, 2.)
    cost[list(boundary)] = 6.
    cost[list(targets)] = 100.
    floor = np.clip(quarters, 1., 3.)
    floor[list(boundary)] = 1
    up, down = np.maximum(1., quarters - goal), goal - floor
    if strict:
        up[list(targets)] = down[list(targets)] = 0
    eye = sparse.eye(n)
    system = sparse.hstack([incidence, -incidence, -eye, eye], format="csr")
    bounds = np.column_stack((np.zeros(system.shape[1]), np.r_[np.full(2 * len(a), 4.), up, down]))
    # Penalize jumps against the initial field more heavily.
    costs = np.r_[1 + np.clip(rotation, -.9, .9), 1 - np.clip(rotation, -.9, .9), cost, cost]
    solution = linprog(costs, A_eq=system, b_eq=goal - quarters, bounds=bounds, method="highs-ds")
    if not solution.success:
        raise ValueError(f"Infeasible chain sector angles: {solution.message}")
    delta = solution.x[:len(a)] - solution.x[len(a):2 * len(a)]
    if np.any(abs(delta - np.rint(delta)) > 1e-6):
        raise ValueError("Nonintegral Penner period jump correction")
    change = np.rint(delta).astype(np.int32)
    adjusted = jumps.copy()
    adjusted[left] += change
    adjusted[right] -= change
    return adjusted


def generate_field(vertices, faces, chains, *, turn=60., field_solver="polysolve",
                   collapse=False, strict=True):
    """Reuse Penner detection for 'auto', or bypass detection for explicit input."""
    import penner

    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("Expected finite 3D points and valid indexed triangles")
    faces = faces.astype(np.int32, copy=False)
    edges, counts = _mesh_edges(faces)
    directed = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
    if (np.any(counts != 2) or len(np.unique(directed, axis=0)) != len(directed)
            or len(np.unique(faces)) != len(vertices)):
        raise ValueError("Prescribed chains require a closed oriented surface with no unused vertices")
    automatic = isinstance(chains, str)
    if automatic:
        if chains != "auto":
            raise ValueError("Expected ordered vertex chains or 'auto'")
        # Preserve Penner's mesh, frame field and hard/soft edge selection.
        field = penner.tools.generate_aligned_field_arrays(
            vertices, faces, field_solver=field_solver, collapse_cones=collapse, move_cones=collapse)
        V, F, edges = field["V"], field["F"], field["feature_edges"]
    else:
        open_loops = []
        source = _validate_chains(edges, chains)
        vertices, faces, paths, parents = _split_isolated(vertices, faces, source)
        finder = penner.FeatureFinder(vertices, faces)
        finder.mark_features(_edges(paths))
        V, F, edges, parent = penner.refine_corner_feature_faces(finder)
        paths = transfer_chains(paths, edges, len(vertices))

    finder = penner.FeatureFinder(V, F)
    finder.mark_features(edges)
    points, cut, original, _ = finder.generate_feature_cut_mesh()
    if automatic:
        # At a four-way crossing only opposite rays can continue straight.
        rays, _ = _boundary_rays(cut, original)
        adjacent = {(original[u], *sorted(pair)) for u, pair in rays.items() if len(pair) == 2}
        paths, open_loops = group_chains(V, edges, turn, adjacent_sectors=adjacent)
        source = [[v for v in path if v < len(vertices)] for path in paths]
    else:
        # Explicit paths bypass detection. Select the forest only after cutting.
        finder.prune_cycles()
        _, _, hard_edges, _ = penner.refine_corner_feature_faces(finder)
        params = penner.FieldParameters()
        params.mixed_integer_solver = field_solver
        reference, theta, kappa, jumps = penner.generate_refined_feature_field(
            points, cut, original, collapse, collapse, params)
        field = dict(V=V, F=F, fn_to_f_field=parents[parent],
                     feature_edges=np.asarray(edges, dtype=np.int32).reshape(-1, 2),
                     hard_feature_edges=np.asarray(hard_edges, dtype=np.int32).reshape(-1, 2),
                     reference_field=reference, theta=theta, kappa=kappa, period_jump=jumps)
    field["period_jump"] = _constrain_jumps(
        points, cut, original, paths, field["theta"], field["kappa"], field["period_jump"],
        strict, open_loops)
    field.update(feature_chains=paths, input_chains=source, open_loops=open_loops)
    return field


def audit_chains(result, paths, tolerance=1e-6, *, open_loops=()):
    """Measure both sectors by summing triangle corners, including across UV seams."""
    faces, uv, charts = result["F"], result["uv"], result["FT"]
    xy = uv[charts, :2]
    x, y = np.roll(xy, -1, axis=1) - xy, np.roll(xy, 1, axis=1) - xy
    cross = x[:, :, 0] * y[:, :, 1] - x[:, :, 1] * y[:, :, 0]
    angles = np.arctan2(abs(cross), (x * y).sum(axis=2))
    if not np.isfinite(angles).all() or np.any(cross <= 0):
        raise ValueError("Invalid UV triangles in prescribed parametrization")
    fan = {(v, tri[(i + 1) % 3]): (tri[i - 1], angles[f, i], x[f, i])
           for f, tri in enumerate(faces) for i, v in enumerate(tri)}

    def sector(v, start, end):
        angle = 0.
        for _ in range(len(faces)):
            start, corner, _ = fan[v, start]
            angle += corner
            if start == end:
                return angle
        raise ValueError(f"Broken surface fan at vertex {v}")

    errors = []
    for index, chain in enumerate(paths):
        for a, b in zip(chain, chain[1:]):
            for edge in ((a, b), (b, a)):
                d = fan[edge][2]
                if min(abs(d)) > tolerance * np.linalg.norm(d):
                    raise ValueError(f"Chain {index}: edge {edge} lost UV axis alignment")
    count = 0
    for index, a, v, b in _turns(paths, open_loops):
        count += 1
        sectors = np.array([sector(v, a, b), sector(v, b, a)])
        if max(abs(sectors - np.pi)) > tolerance:
            errors.append(dict(chain=index, vertex=int(v), neighbors=[int(a), int(b)],
                               sector_degrees=np.degrees(sectors).tolist()))
    return dict(chains=len(paths), edges=len(_edges(paths)), continuations=count,
                open_loops=list(open_loops), exceptions=errors)


def parameterize(vertices, faces, chains, *, turn=60., field_solver="polysolve",
                 collapse=False, strict=True, **options):
    """Return (field, result) for ordered vertex paths or automatic grouping.

    Pass extra keyword options such as optimize and json to
    penner.tools.parameterize_aligned_arrays. Both UV copies of every feature
    must be axis aligned. By default every continuation must also be straight.
    """
    import penner

    field = generate_field(vertices, faces, chains, turn=turn, field_solver=field_solver,
                           collapse=collapse, strict=strict)
    keys = ("feature_edges", "hard_feature_edges", "reference_field", "theta",
            "kappa", "period_jump")
    settings = dict(do_reduction=False)
    settings.update(options)
    result = penner.tools.parameterize_aligned_arrays(
        field["V"], field["F"], field_solver=field_solver,
        **{key: field[key] for key in keys}, **settings)
    paths = transfer_chains(field["feature_chains"], result["feature_edges"], len(field["V"]))
    report = audit_chains(result, paths, open_loops=field["open_loops"])
    if strict and report["exceptions"]:
        raise ValueError(f"Penner changed prescribed UV turns: {report['exceptions']}")
    result.update(feature_chains=paths, chain_report=report)
    return field, result
