"""Run the feature-aligned parametrization on every mesh in a directory.

Each mesh <name>.obj (or the files matching --pattern) goes through the two tools of the
feature-aligned pipeline, in its own directory <output_dir>/<name>/:

1. generate_aligned_field finds the features, refines the mesh along them and generates an
   aligned cross field, in <output_dir>/<name>/field/ (<name>.obj, <name>_features,
   <name>_hard_features, <name>.ffield, <name>_fn_to_f_field);
2. parameterize_aligned --use_existing_field parametrizes the refined mesh, in
   <output_dir>/<name>/ (<name>_opt.obj, with the aligned features as l lines, and the field
   on it, <name>.ffield, which is why the field of step 1 has a directory of its own).

The output mesh is also linked as <output_dir>/<name>_opt.obj, so that the parametrizations of
a run sit side by side in one directory.

The options of the field step are this script's --dihedral_angle, --collapse_cones,
--move_cones, --field_solver and --field_linear_solver; --log_level goes to both tools.
parameterize_aligned gets --error_log, so that its Newton iteration logs (iteration_*_log.csv) are
written to <output_dir>/<name>/, unless this script is given --no_error_log. Options
this script does not know are passed through to parameterize_aligned, e.g. --optimize,
--full_itr 50 or --use_free_cones (see parameterize_aligned --help).

Each step runs in its own process, so a crash or a timeout only loses that mesh. The output of
both steps is written to <output_dir>/<name>/log.txt, and the status of every mesh to
<output_dir>/summary.csv, with its number of features and of aligned features. The exit code is
1 if a mesh failed. With --skip_existing, a mesh whose output mesh exists is skipped, and the
field step is skipped when its outputs exist, so that only the parametrization is redone.

The executables are looked up in --bin_dir, else PENNER_BIN_DIR, else PATH, else build/bin of
this repository.

Usage:
    python scripts/parameterize_aligned_directory.py <mesh_dir> [-o <output_dir>]
        [--dihedral_angle 60] [--num_processes 4] [--timeout 3600] [--skip_existing]
        [parameterize_aligned options]
"""

import argparse
import concurrent.futures
import csv
import glob
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parametrize_seamless_directory import find_executable, link_output, option_value  # noqa: E402

FIELD_TOOL = "generate_aligned_field"
PARAMETRIZATION_TOOL = "parameterize_aligned"
# options set by this script for each mesh, which must not be passed through
RESERVED_OPTIONS = ("--name", "-i", "--input", "--input_dir", "-o", "--output", "--output_dir",
                    "--use_existing_field", "--mesh")


def field_outputs(field_dir, name):
    """The files of generate_aligned_field that parameterize_aligned reads."""
    return [os.path.join(field_dir, name + suffix)
            for suffix in (".obj", "_features", "_hard_features", ".ffield")]


def field_options(args):
    """The options of generate_aligned_field given to this script."""
    options = []
    for option in ("dihedral_angle", "field_solver", "field_linear_solver"):
        value = getattr(args, option)
        if value is not None:
            options += [f"--{option}", str(value)]
    for flag in ("collapse_cones", "move_cones"):
        if getattr(args, flag):
            options.append(f"--{flag}")
    return options


def run_step(command, log, timeout):
    """Run one tool, appending its output to the log; its return code, or None on a timeout."""
    log.write("$ " + " ".join(command) + "\n")
    log.flush()
    try:
        returncode = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        returncode = None
    log.write(f"\n[{'timeout' if returncode is None else f'exit {returncode}'}]\n\n")
    log.flush()
    return returncode


def count_lines(path, prefix=None):
    """Number of nonempty lines of a file (starting with prefix, if given), or '' if missing."""
    if not os.path.isfile(path):
        return ""
    with open(path) as lines:
        return sum(1 for line in lines
                   if line.strip() and (prefix is None or line.startswith(prefix)))


def count_edges(path):
    """Number of edges (vertex pairs) of a feature edge file, or '' if missing."""
    if not os.path.isfile(path):
        return ""
    with open(path) as edges:
        return len(edges.read().split()) // 2


def run_mesh(mesh_path, args, extra_args, executables):
    """Generate the field of one mesh and parametrize it; return its row of the summary."""
    name = os.path.splitext(os.path.basename(mesh_path))[0]
    mesh_dir = os.path.join(args.output_dir, name)
    field_dir = os.path.join(mesh_dir, "field")
    output_mesh = os.path.join(mesh_dir, name + "_opt.obj")
    row = {"mesh": name, "status": "", "field_seconds": "", "param_seconds": "",
           "returncode": "", "features": "", "aligned": "", "output": ""}

    def finish(status, **values):
        row.update(status=status, **values)
        row["features"] = count_edges(os.path.join(field_dir, name + "_features"))
        if os.path.isfile(output_mesh):
            row["aligned"] = count_lines(output_mesh, "l ")
        return row

    if args.skip_existing and os.path.isfile(output_mesh):
        link_output(output_mesh, args.output_dir)
        return finish("skipped", output=output_mesh)

    os.makedirs(field_dir, exist_ok=True)
    # a stale output mesh of an earlier run must not pass for this run's
    if os.path.isfile(output_mesh):
        os.remove(output_mesh)
    log_level = ["--log_level", args.log_level] if args.log_level else []
    error_log = ["--error_log"] if args.error_log and "--error_log" not in extra_args else []
    with open(os.path.join(mesh_dir, "log.txt"), "w") as log:
        # 1. features, refined mesh and aligned field
        if not (args.skip_existing and all(map(os.path.isfile, field_outputs(field_dir, name)))):
            for path in field_outputs(field_dir, name):
                if os.path.isfile(path):
                    os.remove(path)
            command = [executables[FIELD_TOOL], "--mesh", os.path.abspath(mesh_path),
                       "--output", field_dir] + field_options(args) + log_level
            start = time.time()
            returncode = run_step(command, log, args.timeout)
            row["field_seconds"] = f"{time.time() - start:.1f}"
            if returncode is None:
                return finish("field timeout")
            if returncode != 0:
                return finish("field failed", returncode=returncode)
            if not all(map(os.path.isfile, field_outputs(field_dir, name))):
                return finish("no field", returncode=returncode)

        # 2. aligned parametrization of the refined mesh
        command = [executables[PARAMETRIZATION_TOOL], "--name", name, "-i", field_dir,
                   "-o", mesh_dir, "--use_existing_field"] + log_level + error_log + extra_args
        start = time.time()
        returncode = run_step(command, log, args.timeout)
        row["param_seconds"] = f"{time.time() - start:.1f}"
    if returncode is None:
        return finish("timeout")
    if returncode != 0:
        return finish("failed", returncode=returncode)
    if not os.path.isfile(output_mesh):
        return finish("no output", returncode=returncode)
    link_output(output_mesh, args.output_dir)
    return finish("ok", returncode=returncode, output=output_mesh)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mesh_dir", help="directory of the input meshes")
    parser.add_argument("-o", "--output_dir", default=None,
                        help="output directory (default: <mesh_dir>/aligned)")
    parser.add_argument("--pattern", default="*.obj",
                        help="pattern of the mesh files in mesh_dir (default: *.obj)")
    parser.add_argument("--bin_dir", default=None, help="directory of the executables")
    parser.add_argument("--num_processes", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help="meshes processed at the same time (default: half the cores)")
    parser.add_argument("--timeout", type=float, default=None,
                        help="seconds after which a step of a mesh is stopped (default: none)")
    parser.add_argument("--skip_existing", action="store_true",
                        help="skip the meshes whose output mesh exists, and the field step of "
                             "those whose field exists")
    parser.add_argument("--no_error_log", dest="error_log", action="store_false",
                        help="do not write the Newton iteration logs (iteration_*_log.csv) of "
                             "%s to each mesh directory" % "parameterize_aligned")
    parser.add_argument("--log_level", default=None,
                        help="log level of both tools, e.g. warn (default: theirs)")
    field = parser.add_argument_group("field step (generate_aligned_field)")
    field.add_argument("--dihedral_angle", type=float, default=None,
                       help="feature dihedral angle in degrees; negative for no features "
                            "(default: the tool's, 60)")
    field.add_argument("--collapse_cones", action="store_true", help="collapse nearby cones")
    field.add_argument("--move_cones", action="store_true", help="move nearby cones apart")
    field.add_argument("--field_solver", default=None,
                       help="mixed-integer solver: polysolve, or comiso (GPL builds)")
    field.add_argument("--field_linear_solver", default=None,
                       help="linear solver of the polysolve field solver")
    args, extra_args = parser.parse_known_args()
    for option in RESERVED_OPTIONS:
        if option in extra_args or option_value(extra_args, option, None) is not None:
            parser.error(f"{option} is set by this script for each mesh")

    executables = {tool: find_executable(args.bin_dir, tool)
                   for tool in (FIELD_TOOL, PARAMETRIZATION_TOOL)}
    args.output_dir = os.path.abspath(args.output_dir or os.path.join(args.mesh_dir, "aligned"))
    meshes = sorted(path for path in glob.glob(os.path.join(args.mesh_dir, args.pattern))
                    if os.path.isfile(path))
    if not meshes:
        sys.exit(f"no files matching {args.pattern} in {args.mesh_dir}")
    os.makedirs(args.output_dir, exist_ok=True)
    args.num_processes = max(1, min(args.num_processes, len(meshes)))
    print(f"{len(meshes)} meshes, {args.num_processes} at a time, with "
          f"{os.path.dirname(executables[FIELD_TOOL])}")
    if field_options(args):
        print(f"{FIELD_TOOL} options: {' '.join(field_options(args))}")
    if extra_args:
        print(f"{PARAMETRIZATION_TOOL} options: {' '.join(extra_args)}")

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_processes) as pool:
        futures = [pool.submit(run_mesh, mesh, args, extra_args, executables)
                   for mesh in meshes]
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            rows.append(row)
            seconds = sum(float(row[key]) for key in ("field_seconds", "param_seconds")
                          if row[key])
            timing = f" ({seconds:.1f} s)" if seconds else ""
            features = (f", {row['aligned']}/{row['features']} features aligned"
                        if row["aligned"] != "" and row["features"] != "" else "")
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
    sys.exit(1 if num_bad else 0)


if __name__ == "__main__":
    main()
