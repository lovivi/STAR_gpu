#!/bin/bash
set -euo pipefail
export COPYFILE_DISABLE=1

ROOT="/Volumes/nvme2t/project/gpubio"
STAR_SRC="$ROOT/third_party/STAR/source"
BUILD_DIR="$ROOT/mac_metal/build"

find "$ROOT/mac_metal/include" "$ROOT/mac_metal/src" "$ROOT/mac_metal/tests" "$ROOT/mac_metal/tools" "$ROOT/mac_metal/scripts" "$STAR_SRC" -name '._*' -delete 2>/dev/null || true

# 1. Build Metal backend static library first
cmake -S "$ROOT/mac_metal" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$BUILD_DIR" --target gpubio_metal_backend probe_metal_device -j10

# 2. Rebuild htslib (for BGZF fast RFC1951 + Apple COMPRESSION_ZLIB + ARMv8 CRC32), regenerate parametersDefault.xxd, and build STAR
rm -f "$STAR_SRC/htslib/bgzf.o" "$STAR_SRC/htslib/libhts.a"
make -C "$STAR_SRC/htslib" lib-static -j10
cd "$STAR_SRC"
xxd -i parametersDefault > parametersDefault.xxd
rm -f STAR

# Always recompile the 7 .cpp files listed directly (not as .o) in upstream STAR's Makefile OBJECTS first
for extra_cpp in GlobalVariables.cpp Parameters_openReadsFiles.cpp Parameters_closeReadsFiles.cpp \
                 ReadAlign_calcCIGAR.cpp ChimericSegment.cpp ChimericAlign.cpp Transcriptome_alignExonOverlap.cpp; do
    extra_o="${extra_cpp%.cpp}.o"
    "$ROOT/mac_metal/scripts/star_clangxx.sh" -c -O3 -std=c++11 -fopenmp "$extra_cpp" -o "$extra_o" &
done
wait

make -j10 CXX="$ROOT/mac_metal/scripts/star_clangxx.sh" \
     CXXFLAGS_SIMD="" \
     LDFLAGSextra="$BUILD_DIR/libgpubio_metal_backend.a -framework Metal -framework Foundation -fobjc-link-runtime -L/opt/homebrew/opt/libomp/lib -lomp -lcompression" \
     STAR

# 3. Refresh libstar_core.a (all STAR .o except STAR.o and serviceFuns.o)
rm -f "$BUILD_DIR/libstar_core.a"
OBJS=()
for f in "$STAR_SRC"/*.o "$STAR_SRC"/opal/*.o; do
    bn="$(basename "$f")"
    if [ "$bn" != "STAR.o" ] && [ "$bn" != "serviceFuns.o" ]; then
        OBJS+=("$f")
    fi
done
ar rcs "$BUILD_DIR/libstar_core.a" "${OBJS[@]}"

# 4. Rebuild verify_operators & bench_dram_scale against fresh libstar_core.a
cmake -S "$ROOT/mac_metal" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$BUILD_DIR" -j10
find "$ROOT/mac_metal/include" "$ROOT/mac_metal/src" "$ROOT/mac_metal/tests" "$ROOT/mac_metal/tools" "$ROOT/mac_metal/scripts" "$STAR_SRC" -name '._*' -delete 2>/dev/null || true
echo "REBUILD_ALL_OK"
