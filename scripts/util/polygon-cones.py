import os.path
import argparse
import igl
import numpy as np

base_dir = os.path.dirname(__file__)


def count_boundary_edges(F):
    """Number of boundary edges of a triangle mesh."""
    bf = igl.boundary_facets(F)
    if isinstance(bf, tuple):  # newer igl bindings return (F, J, K)
        bf = bf[0]
    return len(bf)


def find_single_boundary_loop(F):
    """Return the boundary loop of F if it has exactly one, otherwise None.

    igl.boundary_loop returns only the longest loop, so the mesh has a single
    loop iff that loop accounts for every boundary edge.
    """
    loop = np.asarray(igl.boundary_loop(F), dtype=int)
    if len(loop) == 0:
        return None
    if len(loop) != count_boundary_edges(F):
        return None
    return loop


def evenly_spaced_boundary_vertices(V, loop, n):
    """Pick n vertices on a closed boundary loop spaced approximately evenly by arc length.

    Starts at loop[0]. Returns the vertex indices in loop order.
    """
    if n > len(loop):
        raise ValueError(f"Requested {n} vertices but boundary has only {len(loop)}")

    # cumulative arc length at each loop vertex
    P = V[loop]
    edge_lengths = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    arclength = np.concatenate([[0.0], np.cumsum(edge_lengths)[:-1]])
    total_length = edge_lengths.sum()

    # snap each target arc length to the nearest loop vertex, keeping picks distinct
    targets = np.arange(n) * total_length / n
    chosen = []
    used = set()
    for t in targets:
        order = np.argsort(np.abs(arclength - t))
        i = next(i for i in order if i not in used)
        used.add(i)
        chosen.append(i)

    return loop[np.sort(chosen)]


def generate_polygon_cones(num_vertices, loop, corners):
    """Th_hat for a disk mapped to a regular polygon with the given corner vertices.

    Interior vertices are flat (2pi), boundary vertices are flat (pi), and each of the
    n corners gets the regular polygon angle pi - 2pi/n, so Gauss-Bonnet holds for a disk.
    """
    n = len(corners)
    Th_hat = np.full(num_vertices, 2 * np.pi)
    Th_hat[loop] = np.pi
    Th_hat[corners] = np.pi - 2 * np.pi / n
    return Th_hat


def main():
    parser = argparse.ArgumentParser(
        description="Find n approximately evenly spaced vertices on a mesh's single boundary loop"
    )
    parser.add_argument("mesh", help="input mesh file")
    parser.add_argument("n", type=int, help="number of boundary vertices to select")
    parser.add_argument("-o", "--output", help="output file for vertex indices (default: stdout)")
    parser.add_argument("-c", "--cones", help="output Th_hat cone angle file")
    args = parser.parse_args()
    if args.n < 3:
        raise SystemExit("Need at least 3 corners for a polygon")

    V, F = igl.read_triangle_mesh(args.mesh)
    loop = find_single_boundary_loop(F)
    if loop is None:
        raise SystemExit("Mesh does not have exactly one boundary loop")

    corners = evenly_spaced_boundary_vertices(V, loop, args.n)
    if args.output:
        np.savetxt(args.output, corners, fmt="%d")
    else:
        print("\n".join(map(str, corners)))

    if args.cones:
        Th_hat = generate_polygon_cones(len(V), loop, corners)
        np.savetxt(args.cones, Th_hat)


if __name__ == "__main__":
    main()
