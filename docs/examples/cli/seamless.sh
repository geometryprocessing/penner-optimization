#!/usr/bin/env bash
# Seamless parametrization of a closed mesh (docs/tutorials/seamless.md), with the command line
# tools. The same steps as docs/examples/python/seamless.py.
#
#   docs/examples/cli/seamless.sh [mesh.obj] [output directory]
#
# Defaults: tests/data/organic/knot1.obj, written to ./knot1.
set -euo pipefail
mesh=${1:-tests/data/organic/knot1.obj}
name=$(basename "$mesh" .obj)
out=${2:-$name}

# --8<-- [start:run]
# generate_field does not create its output directory
mkdir -p "$out"

# 1. A smooth cross field, $out/$name.ffield, next to a copy of the mesh, $out/$name.obj.
generate_field --mesh "$name.obj" --input_dir "$(dirname "$mesh")" --output_dir "$out" \
    --method intrinsic --log_level warn

# 2. A parametrization with the field's cones and holonomy, in a directory of its own: it also
#    writes the field on the refined mesh, as $name.ffield.
parametrize_seamless --mesh "$out/$name.obj" --field "$out/$name.ffield" \
    --output_dir "$out/param" --log_level warn
# --8<-- [end:run]

echo "$out/param/${name}_param.obj"
