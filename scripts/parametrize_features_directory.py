"""Run parametrize_features (feature-aligned parametrization with free cones) on every mesh in
a directory.

parametrize_features reads a mesh <name>.obj and its feature edges <name>_features from one
directory. For each mesh <name>.obj (or the files matching --pattern) of mesh_dir, in its own
directory <output_dir>/<name>/:

1. the features: with --features existing, the file <name>_features next to the mesh is used
   with the mesh as it is; with --features detect, generate_aligned_field finds the features
   (--dihedral_angle) and refines the mesh along them, in <output_dir>/<name>/features/
   (<name>.obj and <name>_features; the cross field it also writes is not used). The default,
   auto, uses the existing file when there is one and detects the features otherwise;
2. parametrize_features parametrizes the mesh, in <output_dir>/<name>/ (<name>_opt.obj, with
   the feature edges as l lines, <name>_fn_to_f and <name>_uv_cone_corners).

The output mesh is also linked as <output_dir>/<name>_opt.obj, so that the parametrizations of
a run sit side by side in one directory.

--log_level goes to both tools. parametrize_features gets --error_log, so that its Newton
iteration logs (iteration_*_log.csv) are written to <output_dir>/<name>/, unless this script is
given --no_error_log. Options this script does not know are passed through to
parametrize_features, e.g. --optimize, --collapse_cones or --use_uniform_bc (see
parametrize_features --help). With --target_angle_dir <dir>, the angles of each mesh are
read from <dir>/<name>_target_angles, which must match the mesh that is parametrized: with
detected features, that is the refined mesh <output_dir>/<name>/features/<name>.obj.

Each step runs in its own process, so a crash or a timeout only loses that mesh. The output of
both steps is written to <output_dir>/<name>/log.txt, and the status of every mesh to
<output_dir>/summary.csv, with where its features came from, their number, the number of Newton
iterations of the metric optimization, and the number of cone failures: constrained cones whose
angle misses its target by more than --angle_tolerance of parametrize_features (default 1e-10).
When cone failures remain, parametrize_features reruns the optimization from zero metric
coordinates and uses that result (--no_zero_fallback turns this off); the zero_fallback column
is 1 if it reran. The inverted and seam_length_error columns are the number of inverted uv
triangles of the layout and the largest uv length difference across a seam; with
--high_precision_fallback, parametrize_features redoes the layout in high precision when a
triangle is inverted or the seam length error is above --length_error_threshold (default 1e-10),
and high_precision is 1 if it did. These columns are read from <output_dir>/<name>/<name>_log.json
and are empty if the parametrization did not get that far.
The exit code is 1 if a mesh failed. With --skip_existing, a mesh whose output mesh exists is
skipped, and the feature detection is skipped when its outputs exist.

The executables are looked up in --bin_dir, else PENNER_BIN_DIR, else PATH, else build/bin of
this repository.

Usage:
    python scripts/parametrize_features_directory.py <mesh_dir> [-o <output_dir>]
        [--features auto|existing|detect] [--dihedral_angle 60] [--num_processes 4]
        [--timeout 3600] [--skip_existing] [parametrize_features options]
"""

import argparse
import concurrent.futures
import csv
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parametrize_seamless_directory import find_executable, link_output, option_value  # noqa: E402
from parameterize_aligned_directory import count_edges, count_lines, run_step  # noqa: E402

FEATURE_TOOL = "generate_aligned_field"
PARAMETRIZATION_TOOL = "parametrize_features"
# options set by this script for each mesh, which must not be passed through
RESERVED_OPTIONS = ("--name", "-i", "--input", "-o", "--output")


# summary columns read from <name>_log.json, and their keys there
JSON_LOG_COLUMNS = {
    "iterations": "num_iterations",
    "cone_failures": "num_cone_failures",
    "zero_fallback": "zero_fallback",
    "inverted": "num_inverted_triangles",
    "seam_length_error": "max_seam_length_error",
    "high_precision": "high_precision_layout",
}


def feature_inputs(directory, name):
    """The files of a mesh that parametrize_features reads."""
    return [os.path.join(directory, name + suffix) for suffix in (".obj", "_features")]


def read_json_log(json_log):
    """The summary columns read from the json log of parametrize_features (JSON_LOG_COLUMNS);
    each is empty if the log or its entry is missing, and booleans are written as 0 or 1."""
    try:
        with open(json_log) as log_file:
            log = json.load(log_file)
    except (OSError, ValueError):
        log = {}
    if not isinstance(log, dict):
        log = {}
    row = {}
    for column, key in JSON_LOG_COLUMNS.items():
        value = log.get(key, "")
        row[column] = int(value) if isinstance(value, bool) else ("nan" if value is None else value)
    return row


def run_mesh(mesh_path, args, extra_args, executables):
    """Get the features of one mesh and parametrize it; return its row of the summary."""
    name = os.path.splitext(os.path.basename(mesh_path))[0]
    mesh_dir = os.path.join(args.output_dir, name)
    detect_dir = os.path.join(mesh_dir, "features")
    output_mesh = os.path.join(mesh_dir, name + "_opt.obj")
    json_log = os.path.join(mesh_dir, name + "_log.json")
    row = {"mesh": name, "status": "", "features_from": "", "feature_seconds": "",
           "param_seconds": "", "returncode": "", "features": ""}
    row.update({column: "" for column in JSON_LOG_COLUMNS})
    row["output"] = ""

    # where the features come from
    has_features = os.path.isfile(os.path.join(os.path.dirname(mesh_path), name + "_features"))
    if args.features == "existing" or (args.features == "auto" and has_features):
        input_dir = os.path.dirname(os.path.abspath(mesh_path))
        row["features_from"] = "existing"
    else:
        input_dir = detect_dir
        row["features_from"] = "detected"

    def finish(status, **values):
        row.update(status=status, **values)
        row["features"] = count_edges(os.path.join(input_dir, name + "_features"))
        row.update(read_json_log(json_log))
        return row

    if args.skip_existing and os.path.isfile(output_mesh):
        link_output(output_mesh, args.output_dir)
        return finish("skipped", output=output_mesh)
    if row["features_from"] == "existing" and not has_features:
        return finish("no features")

    os.makedirs(mesh_dir, exist_ok=True)
    # a stale output mesh or log of an earlier run must not pass for this run's
    for path in (output_mesh, json_log):
        if os.path.isfile(path):
            os.remove(path)
    log_level = ["--log_level", args.log_level] if args.log_level else []
    error_log = ["--error_log"] if args.error_log and "--error_log" not in extra_args else []
    with open(os.path.join(mesh_dir, "log.txt"), "w") as log:
        # 1. features, and the mesh refined along them
        detected = all(map(os.path.isfile, feature_inputs(detect_dir, name)))
        if row["features_from"] == "detected" and not (args.skip_existing and detected):
            os.makedirs(detect_dir, exist_ok=True)
            for path in feature_inputs(detect_dir, name):
                if os.path.isfile(path):
                    os.remove(path)
            command = [executables[FEATURE_TOOL], "--mesh", os.path.abspath(mesh_path),
                       "--output", detect_dir] + log_level
            if args.dihedral_angle is not None:
                command += ["--dihedral_angle", str(args.dihedral_angle)]
            start = time.time()
            returncode = run_step(command, log, args.timeout)
            row["feature_seconds"] = f"{time.time() - start:.1f}"
            if returncode is None:
                return finish("features timeout")
            if returncode != 0:
                return finish("features failed", returncode=returncode)
            if not all(map(os.path.isfile, feature_inputs(detect_dir, name))):
                return finish("no features", returncode=returncode)

        # 2. parametrization with free cones
        command = [executables[PARAMETRIZATION_TOOL], "--name", name, "-i", input_dir,
                   "-o", mesh_dir] + log_level + error_log + extra_args
        start = time.time()
        returncode = run_step(command, log, args.timeout)
        row["param_seconds"] = f"{time.time() - start:.1f}"
    if returncode is None:
        return finish("timeout")
    if returncode != 0:
        return finish("failed", returncode=returncode)
    if not os.path.isfile(output_mesh) or count_lines(output_mesh, "f ") == 0:
        return finish("no output", returncode=returncode)
    link_output(output_mesh, args.output_dir)
    return finish("ok", returncode=returncode, output=output_mesh)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mesh_dir", help="directory of the input meshes")
    parser.add_argument("-o", "--output_dir", default=None,
                        help="output directory (default: <mesh_dir>/features)")
    parser.add_argument("--pattern", default="*.obj",
                        help="pattern of the mesh files in mesh_dir (default: *.obj)")
    parser.add_argument("--features", choices=("auto", "existing", "detect"), default="auto",
                        help="use <name>_features next to the mesh (existing), detect the "
                             "features with generate_aligned_field (detect), or the first if "
                             "the file exists and the second otherwise (auto, the default)")
    parser.add_argument("--dihedral_angle", type=float, default=None,
                        help="dihedral angle in degrees of the detected features "
                             "(default: generate_aligned_field's, 60)")
    parser.add_argument("--bin_dir", default=None, help="directory of the executables")
    parser.add_argument("--num_processes", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help="meshes processed at the same time (default: half the cores)")
    parser.add_argument("--timeout", type=float, default=None,
                        help="seconds after which a step of a mesh is stopped (default: none)")
    parser.add_argument("--skip_existing", action="store_true",
                        help="skip the meshes whose output mesh exists, and the feature "
                             "detection of those whose detected features exist")
    parser.add_argument("--no_error_log", dest="error_log", action="store_false",
                        help="do not write the Newton iteration logs (iteration_*_log.csv) of "
                             "%s to each mesh directory" % "parametrize_features")
    parser.add_argument("--log_level", default=None,
                        help="log level of both tools, e.g. warn (default: theirs)")
    args, extra_args = parser.parse_known_args()
    for option in RESERVED_OPTIONS:
        if option in extra_args or option_value(extra_args, option, None) is not None:
            parser.error(f"{option} is set by this script for each mesh")

    tools = [PARAMETRIZATION_TOOL] + ([FEATURE_TOOL] if args.features != "existing" else [])
    executables = {tool: find_executable(args.bin_dir, tool) for tool in tools}
    args.output_dir = os.path.abspath(args.output_dir or os.path.join(args.mesh_dir, "features"))
    meshes = sorted(path for path in glob.glob(os.path.join(args.mesh_dir, args.pattern))
                    if os.path.isfile(path))
    if not meshes:
        sys.exit(f"no files matching {args.pattern} in {args.mesh_dir}")
    os.makedirs(args.output_dir, exist_ok=True)
    args.num_processes = max(1, min(args.num_processes, len(meshes)))
    print(f"{len(meshes)} meshes, {args.num_processes} at a time, with "
          f"{os.path.dirname(executables[PARAMETRIZATION_TOOL])}")
    if extra_args:
        print(f"{PARAMETRIZATION_TOOL} options: {' '.join(extra_args)}")

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_processes) as pool:
        futures = [pool.submit(run_mesh, mesh, args, extra_args, executables)
                   for mesh in meshes]
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            rows.append(row)
            seconds = sum(float(row[key]) for key in ("feature_seconds", "param_seconds")
                          if row[key])
            timing = f" ({seconds:.1f} s)" if seconds else ""
            features = (f", {row['features']} {row['features_from']} feature edges"
                        if row["features"] != "" else "")
            if row["iterations"] != "":
                features += f", {row['iterations']} iterations"
            if row["cone_failures"] != "":
                features += f", {row['cone_failures']} cone failures"
            if row["zero_fallback"] == 1:
                features += " (rerun from zero coordinates)"
            if row["high_precision"] == 1:
                features += ", high precision layout"
            print(f"[{len(rows)}/{len(meshes)}] {row['mesh']}: {row['status']}{timing}{features}",
                  flush=True)

    rows.sort(key=lambda row: row["mesh"])
    summary = os.path.join(args.output_dir, "summary.csv")
    with open(summary, "w", newline="") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    num_bad = sum(row["status"] not in ("ok", "skipped") for row in rows)
    print(f"{len(rows) - num_bad} of {len(rows)} meshes parametrized; summary in {summary}")
    if num_bad:
        print("not parametrized: " + ", ".join(
            f"{row['mesh']} ({row['status']})" for row in rows
            if row["status"] not in ("ok", "skipped")))
    no_log = [row["mesh"] for row in rows if row["status"] == "ok" and row["iterations"] == ""]
    if no_log:
        print(f"warning: {len(no_log)} parametrized mesh(es) have no <name>_log.json, so their "
              f"iterations and cone failures are missing; is {executables[PARAMETRIZATION_TOOL]} "
              "older than this script? (first: " + no_log[0] + ")")
    sys.exit(1 if num_bad else 0)


if __name__ == "__main__":
    main()
