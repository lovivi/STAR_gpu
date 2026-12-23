#!/bin/bash
# macOS arm64 (Apple Silicon) compiler wrapper for upstream STAR 2.7.11b
# Maps GNU -fopenmp to AppleClang + Homebrew libomp and strips x86/glibc-only flags.
set -e
OMP_PREFIX="${OMP_PREFIX:-/opt/homebrew/opt/libomp}"
args=()
is_dep=0
for arg in "$@"; do
    if [ "$arg" = "-fopenmp" ]; then
        args+=("-Xpreprocessor" "-fopenmp" "-I${OMP_PREFIX}/include")
    elif [ "$arg" = "-static-libgcc" ]; then
        continue
    else
        if [ "$arg" = "-MM" ] || [ "$arg" = "-M" ]; then
            is_dep=1
        fi
        args+=("$arg")
    fi
done
if [ "$is_dep" -eq 0 ]; then
    args+=("-DCOMPILE_FOR_MAC" "-mcpu=apple-m1")
fi
exec clang++ "${args[@]}" -L"${OMP_PREFIX}/lib" -lomp -Wno-register -Wno-deprecated-register -Wno-unused-command-line-argument
