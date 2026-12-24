#!/usr/bin/env bash
# Build a self-contained STAR_gpu Metal bundle for Apple Silicon (arm64) with a
# macOS 12.0 deployment target so it runs on most M1/M2/M3/M4 Macs (macOS 12+).
# Usage (on any Apple Silicon Mac): bash mac_metal/scripts/build_macos12_bundle.sh [out_dir]
set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
export COPYFILE_DISABLE=1
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-12.0}"
MINOS="$MACOSX_DEPLOYMENT_TARGET"
OMP_PREFIX="${OMP_PREFIX:-/opt/homebrew/opt/libomp}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_BASE="${1:-$REPO_ROOT/dist_macos_universal}"
WORK="$OUT_BASE/work"
mkdir -p "$WORK"
cd "$WORK"

echo "[1/5] Preparing host source and Metal pipeline..."
if [ -d "$REPO_ROOT/star_gpu/source" ] && [ -f "$REPO_ROOT/metal_host/StarMetalPipeline.cpp" ]; then
  rm -rf "$WORK/star_gpu"
  cp -r "$REPO_ROOT/star_gpu" "$WORK/star_gpu"
  STAR_SRC="$WORK/star_gpu/source"
  cp "$REPO_ROOT/metal_host/StarMetalPipeline.cpp" "$STAR_SRC/StarMetalPipeline.cpp"
else
  # Download Release source bundle for StarMetalPipeline.cpp & bridge headers, and upstream STAR 2.7.11b for clean ARM host sources
  curl -fLO https://github.com/lovivi/STAR_gpu/releases/download/v0.1.6-starsolo-gpu-stargpu/STAR_gpu-0.1.6-source.tar.gz
  mkdir -p bundle_src && tar -xzf STAR_gpu-0.1.6-source.tar.gz -C bundle_src
  curl -fL -o star_2.7.11b.tar.gz https://github.com/alexdobin/STAR/archive/refs/tags/2.7.11b.tar.gz
  mkdir -p upstream && tar -xzf star_2.7.11b.tar.gz -C upstream --strip-components=1
  STAR_SRC="$WORK/upstream/source"
  cp "$bundle_src/metal_host/StarMetalPipeline.cpp" "$STAR_SRC/StarMetalPipeline.cpp"
  cp "$bundle_src/star_gpu/source/StarMetalPipeline.h" "$STAR_SRC/StarMetalPipeline.h"
fi

[ -f "$STAR_SRC/StarMetalPipeline.h" ] || { echo "ERROR: StarMetalPipeline.h missing"; exit 1; }

echo "[2/5] Building Metal backend (deployment target macOS $MINOS)..."
cmake -S "$REPO_ROOT/mac_metal" -B "$WORK/build_mac" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_DEPLOYMENT_TARGET="$MINOS" -DCMAKE_CXX_FLAGS="-mmacosx-version-min=$MINOS" \
  -DSTAR_SRC_DIR="$STAR_SRC" -DSTAR_CORE_LIB="$WORK/build_mac/libstar_core.a"
cmake --build "$WORK/build_mac" --target gpubio_metal_backend -j10

WRAP="$WORK/build_mac/star_clangxx_min.sh"
cat > "$WRAP" <<WEOF
#!/bin/bash
set -e
export MACOSX_DEPLOYMENT_TARGET=$MINOS
args=()
for arg in "\$@"; do
  case "\$arg" in
    -fopenmp) args+=("-Xpreprocessor" "-fopenmp" "-I$OMP_PREFIX/include") ;;
    -static-libgcc) ;;
    -std=c++11) args+=("-std=c++17") ;;
    *) args+=("\$arg") ;;
  esac
done
is_dep=0
for a in "\${args[@]}"; do [ "\$a" = "-MM" ] && is_dep=1; done
if [ "\$is_dep" -eq 0 ]; then args+=("-DCOMPILE_FOR_MAC" "-mcpu=apple-m1"); fi
exec clang++ "\${args[@]}" -L"$OMP_PREFIX/lib" -lomp -Wno-register -Wno-deprecated-register -Wno-unused-command-line-argument -mmacosx-version-min=$MINOS
WEOF
chmod +x "$WRAP"

echo "[3/5] Compiling and linking STAR..."
cd "$STAR_SRC"
make -C htslib lib-static -j10
xxd -i parametersDefault > parametersDefault.xxd
rm -f STAR *.o Depend.list
make -j10 CXX="$WRAP" CXXFLAGS_SIMD="" \
  CXXFLAGSextra="-O3 -std=c++17 -mmacosx-version-min=$MINOS -I$REPO_ROOT/mac_metal/include" \
  LDFLAGSextra="$WORK/build_mac/libgpubio_metal_backend.a -framework Metal -framework Foundation -fobjc-link-runtime -lcompression -mmacosx-version-min=$MINOS" \
  BUILD_PLACE="STAR_gpu" \
  GIT_BRANCH_COMMIT_DIFF="-D'GIT_BRANCH_COMMIT_DIFF=\"STAR_gpu-macos${MINOS}-metal\"'" \
  STAR

echo "[4/5] Packaging bundle with bundled minos-$MINOS libomp..."
PKG="$OUT_BASE/STAR_gpu-0.1.6-macos-arm64-metal"
rm -rf "$PKG"
mkdir -p "$PKG/bin" "$PKG/lib"
cp "$STAR_SRC/STAR" "$PKG/bin/STAR_gpu"
ln -sfn STAR_gpu "$PKG/bin/STAR"

/usr/bin/vtool -set-version-min macos "$MINOS" "$MINOS" -replace "$OMP_PREFIX/lib/libomp.dylib" -o "$PKG/lib/libomp_v.dylib"
/usr/bin/vtool -set-build-version macos "$MINOS" "$MINOS" -replace "$PKG/lib/libomp_v.dylib" -o "$PKG/lib/libomp.dylib" 2>/dev/null || cp "$PKG/lib/libomp_v.dylib" "$PKG/lib/libomp.dylib"
rm -f "$PKG/lib/libomp_v.dylib"
install_name_tool -id "@rpath/libomp.dylib" "$PKG/lib/libomp.dylib"

CUR_LO=$(otool -L "$PKG/bin/STAR_gpu" | grep "libomp.dylib" | awk '{print $1}' | head -1 || true)
if [ -n "$CUR_LO" ] && [ "$CUR_LO" != "@rpath/libomp.dylib" ]; then
  install_name_tool -change "$CUR_LO" "@rpath/libomp.dylib" "$PKG/bin/STAR_gpu"
fi
install_name_tool -add_rpath "@executable_path/../lib" "$PKG/bin/STAR_gpu" 2>/dev/null || true
codesign --force --sign - "$PKG/lib/libomp.dylib"
codesign --force --sign - "$PKG/bin/STAR_gpu"

"$PKG/bin/STAR_gpu" --version
codesign -v "$PKG/bin/STAR_gpu" && codesign -v "$PKG/lib/libomp.dylib"
(cd "$PKG" && shasum -a 256 bin/STAR_gpu lib/libomp.dylib > SHA256SUMS)
cat > "$PKG/README.txt" <<TXT
STAR_gpu - macOS Apple Silicon (arm64, Metal) universal bundle
Minimum macOS deployment target: $MINOS
Supports all Apple Silicon M1/M2/M3/M4 systems running macOS $MINOS or later.
Usage: export PATH="\$PWD/bin:\$PATH"; STAR --version
TXT

cd "$OUT_BASE"
COPYFILE_DISABLE=1 tar -czf STAR_gpu-0.1.6-macos-arm64-metal.tar.gz "$(basename "$PKG")"
echo "[5/5] Built: $OUT_BASE/STAR_gpu-0.1.6-macos-arm64-metal.tar.gz"
