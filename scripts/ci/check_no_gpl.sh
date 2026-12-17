#!/usr/bin/env bash
# Checks that a build configured with PENNER_WITH_GPL=OFF has no GPL code: the GPL options
# are off, no GPL dependency was fetched (CoMISo, SuiteSparse, polysolve's SuiteSparse
# backends), and, on Linux, no executable or Python module links MPFR, GMP or
# SuiteSparse directly (MPFR and GMP come with the GPL mpreal.h fallback). Only direct
# dependencies count: a system library may bring LGPL GMP along (HDF5 does, through
# curl and GnuTLS), which is not Penner's code.
#
# usage: scripts/ci/check_no_gpl.sh [build-dir]
set -euo pipefail

build=${1:-build}
cache="$build/CMakeCache.txt"
problems=()

for option in PENNER_WITH_GPL USE_COMISO USE_SUITESPARSE USE_UV_OPTIMIZATION USE_MULTIPRECISION \
              POLYSOLVE_WITH_CHOLMOD POLYSOLVE_WITH_UMFPACK POLYSOLVE_WITH_SPQR; do
  if grep -q "^$option:BOOL=ON" "$cache"; then
    problems+=("$option is ON")
  fi
done

fetched=$(ls "$build/_deps" 2>/dev/null | grep -i -E 'comiso|suitesparse|cholmod|umfpack|spqr|mpfr|gmp' || true)
if [ -n "$fetched" ]; then
  problems+=("GPL dependencies in $build/_deps: $(echo $fetched)")
fi

if command -v readelf > /dev/null; then
  for binary in "$build"/bin/* $(find "$build" "${PENNER_PY_DIR:-py}" -maxdepth 2 -name 'penner*.so' 2>/dev/null); do
    [ -f "$binary" ] || continue
    linked=$(readelf -d "$binary" 2>/dev/null | grep NEEDED | grep -i -E 'mpfr|gmp|cholmod|umfpack|spqr|suitesparse' || true)
    if [ -n "$linked" ]; then
      problems+=("$binary links $(echo "$linked" | sed -E 's/.*\[(.*)\].*/\1/' | tr '\n' ' ')")
    fi
  done
fi

if [ ${#problems[@]} -gt 0 ]; then
  printf 'GPL code in the default build:\n' >&2
  printf '  %s\n' "${problems[@]}" >&2
  exit 1
fi
echo "No GPL code in $build"
