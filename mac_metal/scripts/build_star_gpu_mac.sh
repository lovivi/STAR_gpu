#!/usr/bin/env bash
# Reproducible macOS Apple Silicon build of STAR_gpu (Metal backend, bulk + STARsolo).
#
# Layout expected: <repo>/ contains both mac_metal/ and third_party/STAR/source
# (or pass STAR_SRC=/path/to/STAR/source).
# Usage:
#   bash mac_metal/scripts/build_star_gpu_mac.sh [STAR_source_dir]
set -euo pipefail
export COPYFILE_DISABLE=1
export PATH="/opt/homebrew/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAC_METAL_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$MAC_METAL_DIR/.." && pwd)"
STAR_SRC="${1:-${STAR_SRC:-$REPO_ROOT/third_party/STAR/source}}"
OMP_PREFIX="${OMP_PREFIX:-/opt/homebrew/opt/libomp}"

[ -f "$STAR_SRC/Makefile" ] || { echo "ERROR: STAR source not found at $STAR_SRC" >&2; exit 1; }

# 1. Build Metal backend (embeds stripped ops header via msl_ops_stripped.inc; no runtime header path dependency)
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build_mac}"
cmake -S "$MAC_METAL_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release \
  -DSTAR_SRC_DIR="$STAR_SRC" -DSTAR_CORE_LIB="$BUILD_DIR/libstar_core.a" >/dev/null
cmake --build "$BUILD_DIR" --target gpubio_metal_backend -j10

# 2. Patch STAR host sources (STAR_gpu CLI compat + STARsolo pipeline enablement)
python3 "$REPO_ROOT/backend/cuda_hip/star_bridge/apply_starcompat.py" "$STAR_SRC" || true
if ! patch -p0 -d "$STAR_SRC" --dry-run < "$MAC_METAL_DIR/patches/metal_starsolo_pipeline.patch" >/dev/null 2>&1; then
  # patch paths are a/third_party/STAR/...; try -p1 from its root, otherwise patch StarMetalPipeline.cpp directly
  (cd "$REPO_ROOT" && patch -p1 --forward < "$MAC_METAL_DIR/patches/metal_starsolo_pipeline.patch") || \
  patch -p2 -d "$STAR_SRC/.." --forward < "$MAC_METAL_DIR/patches/metal_starsolo_pipeline.patch"
fi

# 3. Build host compiler wrapper for Apple clang (OpenMP flags + ARM64 macros)
WRAP="$BUILD_DIR/star_clangxx.sh"
cat > "$WRAP" <<WRAP_EOF
#!/bin/bash
set -e
args=()
for arg in "\$@"; do
  case "\$arg" in
    -fopenmp) args+=("-Xpreprocessor" "-fopenmp" "-I$OMP_PREFIX/include") ;;
    -static-libgcc) ;;
    -mavx2|-mavx2*) ;;
    -msse4.1|-msse4.2|-mssse3) ;;
    -std=c++11) args+=("-std=c++17") ;;
    *) args+=("\$arg") ;;
  esac
done
is_dep=0
for a in "\${args[@]}"; do [ "\$a" = "-MM" ] && is_dep=1; done
if [ "\$is_dep" -eq 0 ]; then args+=("-DCOMPILE_FOR_MAC" "-mcpu=apple-m1"); fi
exec clang++ "\${args[@]}" -L"$OMP_PREFIX/lib" -lomp -Wno-deprecated-register -Wno-unused-command-line-argument
WRAP_EOF
chmod +x "$WRAP"

# 4. Build htslib + STAR
cd "$STAR_SRC"
make -C htslib lib-static -j10 >/dev/null 2>&1
xxd -i parametersDefault > parametersDefault.xxd
find . -maxdepth 1 -name '*.o' -delete
rm -f STAR
make -j10 CXX="$WRAP" CXXFLAGS_SIMD="" \
  CXXFLAGSextra="-O3 -std=c++17 -I$MAC_METAL_DIR/include" \
  LDFLAGSextra="$BUILD_DIR/libgpubio_metal_backend.a -framework Metal -framework Foundation -fobjc-link-runtime -lcompression" \
  BUILD_PLACE="STAR_gpu" \
  GIT_BRANCH_COMMIT_DIFF="-D'GIT_BRANCH_COMMIT_DIFF=\"STAR_gpu-metal-source\"'" \
  STAR

echo "[OK] Built $STAR_SRC/STAR (copy to bin/STAR_gpu in your release layout)"
