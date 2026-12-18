#!/usr/bin/env bash
# Feature-aligned seamless parametrization (docs/tutorials/feature-aligned.md), with the command
# line tools. The same steps as docs/examples/python/aligned.py.
#
#   docs/examples/cli/aligned.sh [mesh.obj] [output directory]
#
# Defaults: data/organic/knob.obj, written to ./knob.
set -euo pipefail
mesh=${1:-data/organic/knob.obj}
name=$(basename "$mesh" .obj)
out=${2:-$name}

# --8<-- [start:run]
# 1. The features (dihedral angle above 60 degrees), the mesh refined along them, and a cross
#    field aligned to them: $out/field/$name.obj, ${name}_features, ${name}_hard_features and
#    $name.ffield.
generate_aligned_field --mesh "$mesh" --output_dir "$out/field" --dihedral_angle 60 \
    --log_level warn

# 2. The parametrization of the refined mesh with that field and those features.
parameterize_aligned --name "$name" --input_dir "$out/field" --output_dir "$out/param" \
    --use_existing_field --log_level warn
# --8<-- [end:run]

echo "$out/param/${name}_opt.obj"
