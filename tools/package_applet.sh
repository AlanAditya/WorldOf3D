#!/bin/bash
# Makes a self-contained AdityaIntelligenceProMax.app (the applet chosen in 3D_Editor.swift's
# onAppear) that runs on another Apple Silicon Mac with nothing installed:
#
#   Contents/Frameworks/libmlx.dylib + mlx.metallib   (MLX finds the metallib next to its dylib;
#                                                      a symlink to Contents/Resources/mlx.metallib)
#   Contents/Frameworks/libmlxpipe_face.dylib         (MlxpipeFace.h looks here before the repo)
#   Contents/Resources/face_landmarker.task           (the applet looks in the bundle first)
#
# References to /usr/local/lib and /opt/homebrew are rewritten to @rpath, every Mach-O is checked
# for leftover absolute paths and for a minimum macOS newer than MIN_OS, then everything is
# re-signed and zipped.
#
#   tools/package_applet.sh                 # Release build + package
#   SKIP_BUILD=1 tools/package_applet.sh    # package the last Release build again
#
# mlxpipe must be built for MIN_OS against a static OpenCV first: Homebrew's OpenCV (and the
# openblas/tbb/gfortran/omp it pulls in) is built for the running macOS, not for older ones.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MLXPIPE="${MLXPIPE:-/Users/adityadude/Documents/C++XCODE/MEDIAPIPE_MLX_PORT}"
MLXPIPE_DYLIB="${MLXPIPE_DYLIB:-$MLXPIPE/cmake-build/macos26/mlxpipe/libmlxpipe_face.dylib}"
MODEL="${MODEL:-$MLXPIPE/tools/models/face_landmarker.task}"
MLX_LIB="${MLX_LIB:-/usr/local/lib/libmlx.dylib}"
MLX_METALLIB="${MLX_METALLIB:-$(dirname "$MLX_LIB")/mlx.metallib}"
DERIVED="${DERIVED:-$HOME/Library/Developer/Xcode/DerivedData/WorldOf3D-dist}"   # outside iCloud
OUT="${OUT:-$DERIVED/Package}"
IDENTITY="${IDENTITY:-Apple Development}"   # any unique substring of a codesigning identity
ENTITLEMENTS="$ROOT/AdityaIntelligenceProMax/AdityaIntelligenceProMax.entitlements"
MIN_OS="${MIN_OS:-26.0}"

APP_NAME=AdityaIntelligenceProMax.app
BUILT="$DERIVED/Build/Products/Release/$APP_NAME"
APP="$OUT/$APP_NAME"

for f in "$MLXPIPE_DYLIB" "$MODEL" "$MLX_LIB" "$MLX_METALLIB" "$ENTITLEMENTS"; do
    [[ -e "$f" ]] || { echo "missing: $f" >&2; exit 1; }
done

if [[ "${SKIP_BUILD:-0}" != 1 ]]; then
    echo "== Release build"
    xcodebuild -project "$ROOT/WorldOf3D.xcodeproj" -scheme AdityaIntelligenceProMax -configuration Release \
        -destination 'platform=macOS,arch=arm64' -derivedDataPath "$DERIVED" build -quiet
fi
[[ -d "$BUILT" ]] || { echo "no Release build at $BUILT" >&2; exit 1; }

echo "== Copy into $OUT"
rm -rf "$APP"
mkdir -p "$OUT"
ditto "$BUILT" "$APP"
FW="$APP/Contents/Frameworks"
mkdir -p "$FW"
cp -L "$MLX_LIB" "$FW/libmlx.dylib"
# codesign rejects non-code files in Frameworks: the metallib lives in Resources, linked from Frameworks.
cp -L "$MLX_METALLIB" "$APP/Contents/Resources/mlx.metallib"
ln -s ../Resources/mlx.metallib "$FW/mlx.metallib"
cp -L "$MLXPIPE_DYLIB" "$FW/libmlxpipe_face.dylib"
cp "$MODEL" "$APP/Contents/Resources/face_landmarker.task"
chmod u+w "$FW"/*

# Removes LC_RPATHs into this machine's install locations.
drop_local_rpaths() {
    otool -l "$1" | awk '/cmd LC_RPATH/{getline; getline; print $2}' | while read -r rpath; do
        case "$rpath" in /usr/local/*|/opt/homebrew/*|/Users/*) install_name_tool -delete_rpath "$rpath" "$1" ;; esac
    done
}

echo "== Rewrite library paths"
install_name_tool -id @rpath/libmlx.dylib "$FW/libmlx.dylib"
install_name_tool -id @rpath/libmlxpipe_face.dylib "$FW/libmlxpipe_face.dylib"
drop_local_rpaths "$FW/libmlxpipe_face.dylib"
install_name_tool -add_rpath @loader_path "$FW/libmlxpipe_face.dylib"
for bin in "$APP"/Contents/MacOS/* "$FW/libmlxpipe_face.dylib"; do
    otool -L "$bin" | awk 'NR>1{print $1}' | grep -E '/libmlx\.dylib$' | while read -r old; do
        [[ "$old" == @rpath/* ]] || install_name_tool -change "$old" @rpath/libmlx.dylib "$bin"
    done
    [[ "$bin" == "$APP"/Contents/MacOS/* ]] && drop_local_rpaths "$bin"
done

echo "== Check every Mach-O"
bad=0
while IFS= read -r -d '' f; do
    file -b "$f" | grep -q Mach-O || continue
    deps=$(otool -L "$f" | awk 'NR>1{print $1}' | grep -E '^(/usr/local|/opt/homebrew|/Users)/' || true)
    if [[ -n "$deps" ]]; then echo "  ${f#$APP/}: links outside the bundle: $deps"; bad=1; fi
    minos=$(vtool -show-build "$f" 2>/dev/null | awk '/minos/{print $2; exit}')
    if [[ -n "$minos" ]] && awk -v a="$minos" -v b="$MIN_OS" 'BEGIN{split(a,x,".");split(b,y,".");exit !(x[1]>y[1]||(x[1]==y[1]&&x[2]>y[2]))}'; then
        echo "  ${f#$APP/}: needs macOS $minos (> $MIN_OS)"; bad=1
    fi
done < <(find "$APP/Contents" -type f -print0)
[[ $bad == 0 ]] || { echo "not self-contained, see above" >&2; exit 1; }

echo "== Sign with \"$IDENTITY\""
for lib in "$FW"/*.dylib; do
    codesign --force --options runtime --timestamp=none --sign "$IDENTITY" "$lib"
done
codesign --force --options runtime --timestamp=none --entitlements "$ENTITLEMENTS" --sign "$IDENTITY" "$APP"
codesign --verify --deep --strict "$APP"

echo "== Zip"
rm -f "$OUT/AdityaIntelligenceProMax.zip"
ditto -c -k --keepParent "$APP" "$OUT/AdityaIntelligenceProMax.zip"
du -sh "$APP" "$OUT/AdityaIntelligenceProMax.zip"
echo "done: $OUT/AdityaIntelligenceProMax.zip"
