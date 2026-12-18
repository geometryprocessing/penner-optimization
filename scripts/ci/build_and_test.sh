#!/usr/bin/env bash
# What CI runs on every platform: configure, build, the C++ tests (ctest) and
# the Python tests against the build tree.
#
# usage: scripts/ci/build_and_test.sh [build-dir] [extra cmake arguments...]
# environment: PYTHON (interpreter for the module and pytest), JOBS (parallelism)
set -euo pipefail

src=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
build=${1:-$src/build-ci}
shift || true

case "$(uname -s)" in
    MINGW* | MSYS* | CYGWIN*) windows=1 ;;
    *) windows=0 ;;
esac
python=${PYTHON:-$(command -v python3 || command -v python)}
jobs=${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}

cmake_args=(-DCMAKE_BUILD_TYPE=Release -DENABLE_VISUALIZATION=OFF -DBUILD_CURVATURE_METRIC_TESTS=ON)
if [[ $windows == 1 ]]; then
    # CMake wants the interpreter's full Windows path: given a bare "python",
    # FindPython may pick another installation (it looks in the registry first).
    # The default Visual Studio generator needs no developer prompt.
    python_exe=$("$python" -c 'import sys; sys.stdout.write(sys.executable)')
    cmake_args+=(-DPython_EXECUTABLE="$(cygpath -m "$python_exe")")
else
    cmake_args+=(-DPython_EXECUTABLE="$python")
    if command -v ninja >/dev/null; then
        cmake_args+=(-G Ninja)
    fi
fi

cmake -S "$src" -B "$build" "${cmake_args[@]}" "$@"
cmake --build "$build" --config Release --parallel "$jobs"
# absolute, since the Python tests run the executables from temporary directories
build=$(cd "$build" && pwd)
ctest --test-dir "$build" --build-config Release --output-on-failure

# the tests skip when penner cannot be imported; here it must import
PYTHONPATH="$src/py" "$python" -c "import penner"
PYTHONPATH="$src/py" PENNER_BIN_DIR="$build/bin" "$python" -m pytest -q "$src/tests/python"
