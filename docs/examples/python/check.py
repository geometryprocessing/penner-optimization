"""Check that a parametrization is seamless (docs/python-api.md): across every seam, the uv
coordinates of an edge's two copies differ by a rotation by a multiple of 90 degrees and a
translation.

    python docs/examples/python/check.py knot1/param/knot1_param.obj
"""

import sys

import numpy as np


# --8<-- [start:check]
def read_obj_uv(path):
    """Triangles and their uv triangles (0-based), and the uv coordinates."""
    UV, F, FT = [], [], []
    for line in open(path):
        if line.startswith("vt "):
            UV.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("f "):
            corners = [c.split("/") for c in line.split()[1:4]]
            F.append([int(c[0]) - 1 for c in corners])
            FT.append([int(c[1]) - 1 for c in corners])
    return np.array(F), np.array(FT), np.array(UV)


def seamless_error(path):
    """The number of seam edges, and the largest deviation, in radians, of a seam's transition
    from a rotation by a multiple of 90 degrees."""
    F, FT, UV = read_obj_uv(path)
    # each halfedge i -> j of a face: its uv indices
    halfedges = {}
    for f in range(len(F)):
        for k in range(3):
            l = (k + 1) % 3
            halfedges[F[f, k], F[f, l]] = (FT[f, k], FT[f, l])
    worst, seams = 0.0, 0
    for (i, j), (a0, a1) in halfedges.items():
        b1, b0 = halfedges[j, i]  # the same edge, from i to j, in the neighbouring face
        if i > j or (a0, a1) == (b0, b1):
            continue  # each edge once; not a seam
        seams += 1
        a, b = UV[a1] - UV[a0], UV[b1] - UV[b0]
        angle = np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)
        worst = max(worst, abs(angle - np.pi / 2 * np.round(angle / (np.pi / 2))))
    return seams, worst
# --8<-- [end:check]


if __name__ == "__main__":
    seams, error = seamless_error(sys.argv[1])
    print(f"{seams} seam edges, largest rotation error {error:.2e} radians")
