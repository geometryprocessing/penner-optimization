"""The in-memory Python API (docs/python-api.md): the same steps as the tools, on NumPy arrays.

    python docs/examples/python/in_memory.py [closed mesh.obj] [mesh with features.obj] [output directory]

Defaults: tests/data/organic/genus3.obj and data/organic/knob.obj, written to ./in_memory.
"""

import sys
from pathlib import Path

import numpy as np

# --8<-- [start:read]
import penner


def read_obj(path):
    """Positions (#V x 3, float64) and triangles (#F x 3, int32) of an OBJ file."""
    V, F = [], []
    for line in open(path):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            F.append([int(c.split("/")[0]) - 1 for c in line.split()[1:4]])
    return np.array(V, dtype=np.float64), np.array(F, dtype=np.int32)
# --8<-- [end:read]


def seamless(mesh, out):
    V, F = read_obj(mesh)
    # --8<-- [start:seamless]
    field_params = penner.FieldParameters()
    alg_params = penner.NewtonParameters()  # the ldlt solver, as in the tools

    # A cross field: a reference direction per face, the angle from it to the cross, the rotation
    # of the reference directions across each edge, and the period jumps.
    reference_field, theta, kappa, period_jump = penner.generate_frame_field(V, F, field_params)
    # Its cone angles, one per vertex.
    Th_hat = penner.compute_frame_field_cones(V, F, kappa, period_jump)

    # The parametrization: a refined mesh, its uv coordinates (uv_r, FT_r) and the field carried
    # over to it.
    V_r, F_r, uv_r, FT_r, reference_field_r, theta_r, kappa_r, period_jump_r = (
        penner.generate_seamless_parametrization(V, F, reference_field, theta, kappa, period_jump,
                                                 alg_params))
    penner.write_obj_with_uv(str(out / "seamless.obj"), V_r, F_r, uv_r, FT_r)
    # --8<-- [end:seamless]
    cones = sum(abs(angle - 2 * np.pi) > 1e-6 for angle in Th_hat)
    return f"{len(F)} -> {len(F_r)} faces, {cones} cones"


def aligned(mesh, out):
    V, F = read_obj(mesh)
    # --8<-- [start:aligned]
    field_params = penner.FieldParameters()
    alg_params = penner.NewtonParameters()

    # The features (dihedral angle test, pruned), hard ones among them, the mesh refined so that
    # the field can follow them, and the aligned field.
    V, F, feature_edges, hard_feature_edges, reference_field, theta, kappa, period_jump = (
        penner.generate_feature_aligned_frame_field(V, F, field_params))

    # The parametrization, with the features it aligns and those it could not.
    (V_r, F_r, uv_r, FT_r, aligned_edges, misaligned_edges,
     reference_field_r, theta_r, kappa_r, period_jump_r) = (
        penner.generate_feature_aligned_parameterization(
            V, F, feature_edges, hard_feature_edges, reference_field, theta, kappa, period_jump,
            alg_params))
    penner.write_obj_with_uv(str(out / "aligned.obj"), V_r, F_r, uv_r, FT_r)
    # --8<-- [end:aligned]
    return (f"{len(feature_edges)} features ({len({tuple(sorted(e)) for e in hard_feature_edges})} hard), "
            f"{len(aligned_edges)} aligned, {len(misaligned_edges)} not")


def metric(mesh, out):
    V, F = read_obj(mesh)
    # --8<-- [start:metric]
    # Cone angles from a cross field, then a metric with those cones: the mesh's metric made
    # conformal to them, and optimized to stay close to the original lengths.
    reference_field, theta, kappa, period_jump = penner.generate_frame_field(
        V, F, penner.FieldParameters())
    Th_hat = penner.compute_frame_field_cones(V, F, kappa, period_jump)

    free_cones = []
    cone_metric, vtx_reindex = penner.generate_cone_metric(
        V, F, Th_hat, free_cones, penner.ConeMetricParameters())
    energy = penner.LogLengthEnergy(cone_metric, 2)
    opt_params = penner.OptimizationParameters()
    opt_params.num_iter = 5
    cone_metric_opt = penner.optimize_metric(cone_metric, energy, penner.ProjectionParameters(),
                                             opt_params)

    # The layout of the optimized metric, on the overlay of the two triangulations, with the
    # input face of each output face and the input edge of each added vertex.
    V_r, F_r, uv_r, FT_r, fn_to_f, endpoints = penner.parametrize_metric(
        V, F, cone_metric, cone_metric_opt.get_metric_coordinates())
    penner.write_obj_with_uv(str(out / "metric.obj"), V_r, F_r, uv_r, FT_r)
    # --8<-- [end:metric]
    return f"{len(F)} -> {len(F_r)} faces"


if __name__ == "__main__":
    closed = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/data/organic/genus3.obj")
    features = Path(sys.argv[2] if len(sys.argv) > 2 else "data/organic/knob.obj")
    out = Path(sys.argv[3] if len(sys.argv) > 3 else "in_memory")
    out.mkdir(parents=True, exist_ok=True)
    print("seamless:", seamless(closed, out))
    print("aligned:", aligned(features, out))
    print("metric:", metric(closed, out))
