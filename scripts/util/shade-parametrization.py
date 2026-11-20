import os.path
import argparse
import igl
import numpy as np

base_dir = os.path.dirname(__file__)


def read_obj_with_uv(filename):
    """Read an OBJ with uv coordinates, returning (V, F, uv, F_uv)."""
    read_obj = igl.read_obj if hasattr(igl, "read_obj") else igl.readOBJ
    V, uv, _, F, F_uv, _ = read_obj(filename)
    if len(uv) == 0 or len(F_uv) == 0:
        raise ValueError(f"Mesh {filename} has no uv coordinates")
    if F_uv.shape != F.shape:
        raise ValueError("uv faces do not match the 3D faces")
    return V, F, uv[:, :2], F_uv


def generate_uv_mesh_with_normals(V, F, uv, F_uv):
    """Build a flat mesh from the uv layout, shaded with normals of the 3D surface.

    Each uv vertex inherits the area-weighted normal of the 3D vertex it lies over;
    seam copies of a 3D vertex all get the same normal.

    Returns (V_uv, F_uv, N_uv) with V_uv = [u, v, 0] and N_uv per uv vertex.
    """
    N = igl.per_vertex_normals(V, F, igl.PER_VERTEX_NORMALS_WEIGHTING_TYPE_AREA)

    # map each uv vertex to its 3D vertex via corresponding face corners
    N_uv = np.zeros((len(uv), 3))
    N_uv[F_uv.ravel()] = N[F.ravel()]

    V_uv = np.column_stack([uv, np.zeros(len(uv))])
    return V_uv, F_uv, N_uv


def write_obj_with_uv_and_normals(filename, V, uv, N, F):
    """Write an OBJ whose vertices, uvs and normals share indices (faces as v/vt/vn)."""
    with open(filename, "w") as f:
        np.savetxt(f, V, fmt="v %.17g %.17g %.17g")
        np.savetxt(f, uv, fmt="vt %.17g %.17g")
        np.savetxt(f, N, fmt="vn %.17g %.17g %.17g")
        Fi = F + 1  # OBJ is 1-indexed
        np.savetxt(f, np.repeat(Fi, 3, axis=1), fmt="f %d/%d/%d %d/%d/%d %d/%d/%d")


def write_shaded_uv_mesh(input_filename, output_filename):
    """Load a mesh with uvs and write its uv layout as a flat mesh with 3D-surface normals."""
    V, F, uv, F_uv = read_obj_with_uv(input_filename)
    V_uv, F_uv, N_uv = generate_uv_mesh_with_normals(V, F, uv, F_uv)
    write_obj_with_uv_and_normals(output_filename, V_uv, uv, N_uv, F_uv)


def main():
    parser = argparse.ArgumentParser(
        description="Write a mesh's uv layout as a flat mesh with normals from the 3D surface"
    )
    parser.add_argument("mesh", help="input OBJ mesh with uv coordinates")
    parser.add_argument("-o", "--output", help="output OBJ (default: <mesh>_uv_shaded.obj)")
    args = parser.parse_args()

    output = args.output or os.path.splitext(args.mesh)[0] + "_uv_shaded.obj"
    write_shaded_uv_mesh(args.mesh, output)


if __name__ == "__main__":
    main()
