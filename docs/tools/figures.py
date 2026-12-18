"""Draw the explanations' diagrams into docs/assets/img/*.svg.

    python docs/tools/figures.py            # every figure
    python docs/tools/figures.py overlay    # some

Needs numpy and matplotlib (docs/tools/requirements.txt); newton-convergence also runs the
seamless tutorial's function on two meshes, so it needs the penner module (it plots the
iteration log's error column, which is reproducible). The SVGs
are committed: the same script and versions give byte-identical files (no date, a fixed hash
salt, text kept as text), so run it again after changing a figure and commit what changed.
"""

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Wedge  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "assets" / "img"

plt.rcParams.update({
    "svg.hashsalt": "penner-docs",
    "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 11,
    "path.simplify": False,
})

INK = "#30363d"
FILL = "#dbe4ee"
FILL2 = "#c3d0de"
SEAM = "#f08c00"
FEATURE = "#2b8a3e"
RED = "#cb181d"
BLUE = "#2171b5"
MUTED = "#868e96"
ARMS = ["#cb181d", "#2b8a3e", "#2171b5", "#f08c00"]  # the four directions of a cross


def canvas(n, width=3.0, height=3.0):
    fig, axes = plt.subplots(1, n, figsize=(width * n, height))
    axes = np.atleast_1d(axes)
    for ax in axes:
        ax.set_aspect("equal")
        ax.axis("off")
    return fig, axes


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=0.05,
                metadata={"Date": None, "Creator": None})
    plt.close(fig)
    print(OUT / f"{name}.svg")


def arrow(ax, p, q, color=INK, style="-|>", lw=1.4, rad=0.0, scale=12):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=scale, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def fan(ax, total, n, radius=1.0, start=0.0, colors=(FILL, FILL2)):
    """n triangles around the origin whose angles at it add up to `total`."""
    step = total / n
    for i in range(n):
        a, b = start + i * step, start + (i + 1) * step
        ax.add_patch(Polygon([[0, 0], [radius * math.cos(a), radius * math.sin(a)],
                              [radius * math.cos(b), radius * math.sin(b)]], closed=True,
                             facecolor=colors[i % 2], edgecolor=INK, lw=1.0))


# ---------------------------------------------------------------------------------------------


def ptolemy():
    """An edge flip, and the Ptolemy relation between the lengths."""
    fig, axes = canvas(1, 6.0, 2.6)
    ax = axes[0]
    Q = np.array([[0.0, -1.0], [1.25, 0.05], [0.1, 1.0], [-1.1, 0.15]])
    for shift, (diag, label) in zip([0.0, 3.4], [((0, 2), "e"), ((1, 3), "e′")]):
        P = Q + [shift, 0]
        ax.add_patch(Polygon(P, closed=True, facecolor=FILL, edgecolor=INK, lw=1.2))
        a, b = P[diag[0]], P[diag[1]]
        ax.plot([a[0], b[0]], [a[1], b[1]], color=BLUE, lw=2.2)
        m = (a + b) / 2
        ax.text(m[0] + 0.1, m[1] + 0.08, label, color=BLUE, fontsize=13, ha="left")
        for i, side in enumerate("abcd"):
            mid = (Q[i] + Q[(i + 1) % 4]) / 2
            ax.text(*(mid + mid / np.linalg.norm(mid) * 0.22 + [shift, 0]), side, ha="center",
                    va="center", fontsize=12)
        ax.plot(P[:, 0], P[:, 1], "o", color=INK, ms=4)
    arrow(ax, (1.55, 0.0), (2.15, 0.0), lw=1.6)
    ax.text(1.85, 0.12, "flip", ha="center", fontsize=10)
    ax.set_xlim(-1.5, 5.0)
    ax.set_ylim(-1.3, 1.3)
    save(fig, "ptolemy-flip")


def cone_angles():
    """A vertex's star flattened: the angles at the vertex add up to less than, exactly, or more
    than a full turn."""
    fig, axes = canvas(3, 2.6, 2.8)
    cases = [(1.5 * math.pi, 3, "Θ = 3π/2", "positive curvature"),
             (2 * math.pi, 6, "Θ = 2π", "flat"),
             (2.5 * math.pi, 5, "Θ = 5π/2", "negative curvature")]
    for ax, (total, n, title, what) in zip(axes, cases):
        if total <= 2 * math.pi:
            fan(ax, total, n)
            if total < 2 * math.pi:
                # the gap the cone closes: its two sides are glued
                ax.add_patch(Wedge((0, 0), 1.0, math.degrees(total), 360, facecolor="none",
                                   edgecolor=RED, lw=1.0, ls="--"))
                arrow(ax, (0.62, -0.38), (0.45, -0.62), color=RED, rad=-0.6, scale=10)
                ax.text(0.78, -0.72, "glued", color=RED, fontsize=9)
        else:
            # one turn in the plane, and the rest over it
            fan(ax, 2 * math.pi, 4)
            extra = total - 2 * math.pi
            ax.add_patch(Wedge((0, 0), 1.12, 0, math.degrees(extra), width=0.18,
                               facecolor="#9ecae1", edgecolor=BLUE, lw=1.0, alpha=0.9))
            ax.text(1.18, 0.55, "+π/2", color=BLUE, fontsize=10)
        ax.plot(0, 0, "o", ms=8, color=RED if total < 2 * math.pi else BLUE if total > 2 * math.pi else INK)
        ax.set_title(f"{title}\n{what}")
        ax.set_xlim(-1.3, 1.5)
        ax.set_ylim(-1.3, 1.3)
    save(fig, "cone-angles")


def holonomy():
    """Parallel transport around a cone of angle 3π/2: a vector comes back turned by the angle
    deficit, 2π - Θ = π/2."""
    fig, axes = canvas(1, 4.2, 3.4)
    ax = axes[0]
    total = 1.5 * math.pi
    fan(ax, total, 3, radius=1.4)
    ax.plot(0, 0, "o", ms=8, color=RED)
    # the loop: from the first side of the gap to the second
    t = np.linspace(0, total, 100)
    r = 0.8
    ax.plot(r * np.cos(t), r * np.sin(t), color=INK, lw=1.2, ls="--")
    # the same vector all along, in the flattened star: parallel transport
    v = np.array([0.0, 0.42])
    for a in [0.0, total / 3, 2 * total / 3, total]:
        p = np.array([r * math.cos(a), r * math.sin(a)])
        arrow(ax, p, p + v, color=BLUE if a in (0.0, total) else MUTED, lw=1.8 if a in (0.0, total) else 1.0)
    # gluing the second side back onto the first turns it by a quarter
    ax.text(0.95, 0.05, "start", fontsize=9, color=BLUE)
    ax.text(0.05, -1.0, "end", fontsize=9, color=BLUE)
    arrow(ax, (0.62, -0.78), (0.95, -0.35), color=RED, rad=0.45, scale=10)
    ax.text(1.0, -0.85, "glue: turn by π/2", fontsize=9, color=RED)
    ax.set_xlim(-1.6, 2.1)
    ax.set_ylim(-1.6, 1.6)
    save(fig, "holonomy")


def cross(ax, c, angle, size, arms=ARMS, lw=1.6):
    for k in range(4):
        a = angle + k * math.pi / 2
        d = np.array([math.cos(a), math.sin(a)]) * size
        ax.plot([c[0], c[0] + d[0]], [c[1], c[1] + d[1]], color=arms[k], lw=lw, solid_capstyle="round")


def cross_field():
    """A cross field: the four directions in two faces and their period jump, and the
    singularities of index +1/4 and -1/4."""
    fig, axes = canvas(3, 2.8, 2.8)
    ax = axes[0]
    A, B, C, D = np.array([0, -1.0]), np.array([0, 1.0]), np.array([-1.2, 0.1]), np.array([1.2, -0.1])
    ax.add_patch(Polygon([A, B, C], closed=True, facecolor=FILL, edgecolor=INK, lw=1.1))
    ax.add_patch(Polygon([A, D, B], closed=True, facecolor=FILL2, edgecolor=INK, lw=1.1))
    cross(ax, (A + B + C) / 3, 0.3, 0.32)
    # the next face's cross: about the same directions, its arms numbered from another one
    arms = ARMS[1:] + ARMS[:1]
    cross(ax, (A + B + D) / 3, 0.3 + math.pi / 2 + 0.12, 0.32, arms=ARMS)
    ax.text(-0.75, -0.75, "f", fontsize=12)
    ax.text(0.62, -0.75, "g", fontsize=12)
    ax.set_title("period jump: d₀ in f\nis d₃ in g")
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.3, 1.3)
    del arms
    for ax, index, title in [(axes[1], 0.25, "index +1/4\ncone angle 3π/2"),
                             (axes[2], -0.25, "index −1/4\ncone angle 5π/2")]:
        for r in [0.45, 0.85, 1.25]:
            n = int(round(8 * r / 0.45))
            for i in range(n):
                phi = 2 * math.pi * i / n
                c = (r * math.cos(phi), r * math.sin(phi))
                cross(ax, c, index * phi, 0.13, arms=[INK] * 4, lw=1.2)
        ax.plot(0, 0, "o", ms=8, color=RED if index > 0 else BLUE)
        ax.set_title(title)
        ax.set_xlim(-1.45, 1.45)
        ax.set_ylim(-1.45, 1.45)
    save(fig, "cross-field")


def checker(ax, origin, angle, size, extent, offset=(0.0, 0.0)):
    """A checkerboard of squares of `size`, turned by `angle`, clipped to a box."""
    R = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    n = int(extent / size) + 2
    for i in range(-n, n):
        for j in range(-n, n):
            if (i + j) % 2:
                continue
            q = np.array([[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]], dtype=float) * size
            q = (q + offset) @ R.T + origin
            ax.add_patch(Polygon(q, closed=True, facecolor="#e6ebf1", edgecolor="none", zorder=0))


def seamless_transition():
    """Two faces across a seam, in their two charts: the seam's copies differ by a quarter turn
    and a translation, so the checkerboard continues in direction and size, shifted."""
    fig, axes = canvas(2, 3.2, 3.0)
    size = 0.4
    # chart of f: the edge from p to q
    p, q, r = np.array([0.0, 0.0]), np.array([1.0, 0.3]), np.array([0.25, 1.05])
    # chart of g: the same edge, turned by a quarter and moved
    R = np.array([[0, -1.0], [1.0, 0]])
    t = np.array([1.6, -0.2])
    p2, q2 = R @ p + t, R @ q + t
    s2 = R @ np.array([0.85, -0.7]) + t
    for ax, tri, edge, title, turn in [
        (axes[0], [p, q, r], (p, q), "chart of face f", 0.0),
        (axes[1], [p2, q2, s2], (p2, q2), "chart of face g", math.pi / 2),
    ]:
        lo = np.min(tri, axis=0) - 0.35
        hi = np.max(tri, axis=0) + 0.35
        checker(ax, np.array([0.0, 0.0]), turn, size, 2.2, offset=(0.0, 0.0) if turn == 0 else (0.13, 0.21))
        ax.add_patch(Polygon(tri, closed=True, facecolor=(0.86, 0.89, 0.93, 0.55), edgecolor=INK, lw=1.2, zorder=2))
        ax.plot(*np.array(edge).T, color=SEAM, lw=3, zorder=3)
        ax.plot(*edge[0], "o", color=INK, ms=5, zorder=4)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_title(title)
    fig.text(0.5, 0.02, "the seam (orange): the same edge in both charts,\n"
             "turned by π/2 and moved; the grid keeps its directions and size",
             ha="center", fontsize=10, color=INK)
    save(fig, "seamless-transition")


def segment_intersection(p, q, r, s):
    d1, d2 = q - p, s - r
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-12:
        return None
    t = ((r - p)[0] * d2[1] - (r - p)[1] * d2[0]) / den
    u = ((r - p)[0] * d1[1] - (r - p)[1] * d1[0]) / den
    if 1e-9 < t < 1 - 1e-9 and 1e-9 < u < 1 - 1e-9:
        return p + t * d1
    return None


def overlay():
    """The input triangulation, the triangulation the metric ends up in after flips, and their
    common refinement."""
    P = np.array([[0.0, 0.0], [1.0, -0.15], [2.1, 0.05], [2.6, 0.9], [1.9, 1.7], [0.8, 1.8],
                  [-0.2, 1.1], [1.2, 0.75]])
    # a poor input triangulation: long, thin triangles
    F_in = np.array([[0, 1, 7], [1, 2, 3], [1, 3, 7], [0, 7, 6], [6, 7, 5], [7, 3, 4], [7, 4, 5]])
    F_in = np.array([[0, 1, 2], [0, 2, 7], [0, 7, 6], [2, 3, 4], [2, 4, 7], [7, 4, 5], [7, 5, 6]])
    delaunay = mtri.Triangulation(P[:, 0], P[:, 1])

    def edges(F):
        E = {tuple(sorted((int(f[i]), int(f[(i + 1) % 3])))) for f in F for i in range(3)}
        return sorted(E)

    E_in, E_out = edges(F_in), edges(delaunay.triangles)
    fig, axes = canvas(3, 2.7, 2.4)
    titles = ["input mesh", "after the flips", "overlay"]
    for ax, title in zip(axes, titles):
        ax.add_patch(Polygon(P[[0, 1, 2, 3, 4, 5, 6]], closed=True, facecolor=FILL, edgecolor="none"))
        ax.set_title(title)
        ax.set_xlim(-0.4, 2.8)
        ax.set_ylim(-0.4, 2.0)
    for a, b in E_in:
        for ax in (axes[0], axes[2]):
            ax.plot(*P[[a, b]].T, color=INK, lw=1.2)
    for a, b in E_out:
        axes[1].plot(*P[[a, b]].T, color=BLUE, lw=1.4)
        if (a, b) not in E_in:
            axes[2].plot(*P[[a, b]].T, color=BLUE, lw=1.4, ls="--")
    crossings = []
    for a, b in E_in:
        for c, d in E_out:
            x = segment_intersection(P[a], P[b], P[c], P[d])
            if x is not None:
                crossings.append(x)
    for ax in axes:
        ax.plot(P[:, 0], P[:, 1], "o", color=INK, ms=4)
    if crossings:
        X = np.array(crossings)
        axes[2].plot(X[:, 0], X[:, 1], "o", color=RED, ms=5)
    save(fig, "overlay")


def box(ax, xy, w, h, text, face, edge=INK, dashed=False, fontsize=10, weight="normal"):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=face, edgecolor=edge, lw=1.1, ls="--" if dashed else "-"))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fontsize,
            weight=weight)


def module_map():
    """The libraries and what each builds on (src/CMakeLists.txt, src/*/CMakeLists.txt)."""
    fig, axes = canvas(1, 8.6, 4.4)
    ax = axes[0]
    MIT, GPL = "#d3f0d9", "#ffe3bf"
    h = 0.66
    boxes = {
        # name: (x, y, width, label, license)
        "Tools": (-0.2, 4.0, 2.9, "Tools\ncommand line, Python", MIT),
        "Resolution": (3.1, 4.0, 2.5, "Resolution\nlarge meshes", MIT),
        "Feature": (1.45, 3.0, 2.5, "Feature\nfeature alignment", MIT),
        "Holonomy": (1.45, 2.0, 2.5, "Holonomy\nseamless constraints", MIT),
        "Field": (0.0, 1.0, 2.5, "Field\ncross fields", MIT),
        "Optimization": (2.9, 1.0, 2.5, "Optimization\nmetric optimization", MIT),
        "Core": (1.45, 0.0, 2.5, "Core: Util, Metric,\nParametrization", MIT),
        "MPFR": (6.1, 3.0, 2.9, "MPFR (mpreal.h)\nhigh precision fallback", GPL),
        "SuiteSparse": (6.1, 2.0, 2.9, "SuiteSparse\nCHOLMOD solver", GPL),
        "uv": (6.1, 1.0, 2.9, "src/uv\nsymmetric Dirichlet", MIT),
        "cid": (6.1, 0.0, 3.2, "src/cid\nConformal Ideal Delaunay", MIT),
        "polysolve": (-3.3, 1.0, 2.6, "polysolve\nfield rounding", MIT),
        "CoMISo": (-3.3, 0.0, 2.6, "CoMISo\nrounding, to compare", GPL),
    }
    # built only with PENNER_WITH_GPL=ON: the GPL code, and the uv optimization that solves with it
    gpl_only = {"MPFR", "SuiteSparse", "uv", "CoMISo"}
    for name, (x, y, w, label, lic) in boxes.items():
        box(ax, (x, y), w, h, label, lic, dashed=name in gpl_only, fontsize=8.5)

    def side(name, toward):
        x, y, w, _, _ = boxes[name]
        c = np.array([x + w / 2, y + h / 2])
        d = toward - c
        tx = (w / 2 + 0.06) / abs(d[0]) if d[0] else np.inf
        ty = (h / 2 + 0.06) / abs(d[1]) if d[1] else np.inf
        return c + d * min(tx, ty)

    def link(a, b, color=INK, ls="-"):
        ca = np.array([boxes[a][0] + boxes[a][2] / 2, boxes[a][1] + h / 2])
        cb = np.array([boxes[b][0] + boxes[b][2] / 2, boxes[b][1] + h / 2])
        ax.add_patch(FancyArrowPatch(side(a, cb), side(b, ca), arrowstyle="-|>", mutation_scale=10,
                                     color=color, lw=1.0, ls=ls, shrinkA=0, shrinkB=0))

    for a, b in [("Tools", "Feature"), ("Resolution", "Feature"), ("Feature", "Holonomy"),
                 ("Holonomy", "Field"), ("Holonomy", "Optimization"), ("Field", "Core"),
                 ("Optimization", "Core"), ("Core", "cid"), ("Field", "polysolve")]:
        link(a, b)
    for a, b in [("Field", "CoMISo"), ("Optimization", "uv"), ("Holonomy", "SuiteSparse"),
                 ("uv", "SuiteSparse"), ("Feature", "MPFR")]:
        link(a, b, color="#c26a00", ls="--")
    ax.text(-3.3, 4.45, "an arrow: builds on", fontsize=9)
    for i, (c, name, dashed) in enumerate([(MIT, "MIT", False), (GPL, "GPL", False),
                                           ("#ffffff", "only with", True)]):
        ax.add_patch(plt.Rectangle((-3.3, 4.0 - 0.34 * i), 0.3, 0.2, facecolor=c, edgecolor=INK, lw=0.8,
                                   ls="--" if dashed else "-"))
        ax.text(-2.9, 4.1 - 0.34 * i, name, va="center", fontsize=9)
    ax.text(-2.9, 4.1 - 0.34 * 3 + 0.1, "PENNER_WITH_GPL=ON", va="center", fontsize=9)
    ax.set_xlim(-3.4, 9.4)
    ax.set_ylim(-0.1, 4.75)
    save(fig, "module-map")


def pipeline():
    """From a mesh to a seamless parametrization."""
    fig, axes = canvas(1, 9.6, 1.7)
    ax = axes[0]
    steps = [
        ("triangle mesh", "#ffffff"),
        ("cross field:\ncones, holonomy", FILL),
        ("metric in Penner\ncoordinates", FILL),
        ("Newton's method:\nconstraints hold", FILL),
        ("layout, overlay,\nrefinement", FILL),
        ("mesh with\nseamless uv", "#ffffff"),
    ]
    w, h, gap = 1.6, 0.8, 0.3
    for i, (text, face) in enumerate(steps):
        box(ax, (i * (w + gap), 0), w, h, text, face, fontsize=8)
        if i:
            arrow(ax, (i * (w + gap) - gap + 0.02, h / 2), (i * (w + gap) - 0.04, h / 2), scale=10, lw=1.1)
    ax.set_xlim(-0.05, len(steps) * (w + gap))
    ax.set_ylim(-0.1, h + 0.1)
    save(fig, "pipeline")


def convergence():
    """Newton's method on the seamless constraints: the largest constraint error per iteration,
    for the seamless tutorial's function on two meshes. Needs the penner module (the only figure
    that does); the error column of the iteration log is reproducible, its times are not."""
    import csv
    import importlib.util
    import tempfile

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("seamless", root / "docs/examples/python/seamless.py")
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    runs = [("genus3", root / "tests/data/organic/genus3.obj", "#257de0"),
            ("bigguy", root / "data/organic/bigguy.obj", "#f47230")]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    fig.patch.set_facecolor("#ffffff")
    with tempfile.TemporaryDirectory() as work:
        for name, mesh, color in runs:
            example.seamless(mesh, Path(work) / name)
            with open(Path(work) / name / "param" / "iteration_data_log.csv") as f:
                rows = [r for r in csv.DictReader(f)]
            it = [int(r["num_iter"]) for r in rows]
            err = [max(float(r["max_error"]), 1e-16) for r in rows]
            ax.semilogy(it, err, color=color, lw=2, marker="o", ms=3.5)
            ax.annotate(name, (it[-1], err[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=10, color="#191919")
    ax.set_xlabel("Newton iteration", color="#666666")
    ax.set_ylabel("largest angle error (radians)", color="#666666")
    ax.grid(True, which="major", color="#e6e6e6", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors="#666666")
    ax.set_xlim(left=0)
    fig.tight_layout()
    save(fig, "newton-convergence")


FIGURES = {
    "ptolemy-flip": ptolemy,
    "cone-angles": cone_angles,
    "holonomy": holonomy,
    "cross-field": cross_field,
    "seamless-transition": seamless_transition,
    "overlay": overlay,
    "module-map": module_map,
    "pipeline": pipeline,
    "newton-convergence": convergence,
}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("names", nargs="*", help=f"figures to draw (default: all): {', '.join(FIGURES)}")
    args = p.parse_args()
    for name in args.names or FIGURES:
        FIGURES[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
