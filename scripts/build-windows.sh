#!/usr/bin/env bash
# Cross-compiles the Windows x64 module on Linux and stages it under dist/windows.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/download.sh

for program in x86_64-w64-mingw32-g++ cmake curl sha256sum unzip tar; do
    command -v "$program" >/dev/null || { echo "Missing dependency: $program" >&2; exit 1; }
done

# The module links against the libobs that OBS Studio for Windows ships.
obs_version=33.0.3
sdk="$PWD/.deps/windows/obs"
cache="$PWD/.deps/windows/cache"
mkdir -p -- "$cache"
if [[ ! -f "$sdk/.version" || "$(< "$sdk/.version")" != "$obs_version" ]]; then
    download "https://github.com/obsproject/obs-studio/releases/download/$obs_version/OBS-Studio-$obs_version-Windows-x64.zip" \
        "$cache/obs-$obs_version-windows-x64.zip" 18a68c325adbda6f6082d5281021a8d1e35a6432842800618e8690b71925c107
    download "https://github.com/obsproject/obs-studio/archive/refs/tags/$obs_version.tar.gz" \
        "$cache/obs-$obs_version-source.tar.gz" b0eff217a972e1dd9951ce24d66595c723dde847461b16de07eb33d75ec34659
    rm -rf -- "$sdk"
    mkdir -p -- "$sdk/bin" "$sdk/include"
    unzip -q -j "$cache/obs-$obs_version-windows-x64.zip" bin/64bit/obs.dll -d "$sdk/bin"
    tar -xzf "$cache/obs-$obs_version-source.tar.gz" -C "$sdk/include" --strip-components=2 \
        --wildcards "obs-studio-$obs_version/libobs/*.h" "obs-studio-$obs_version/libobs/*.hpp"
    # libobs generates this header at build time. Plugins only need the release flags.
    printf '#pragma once\n\n#define OBS_RELEASE_CANDIDATE 0\n#define OBS_BETA 0\n' > "$sdk/include/obsconfig.h"
    printf '%s\n' "$obs_version" > "$sdk/.version"
fi
fetch_onnxruntime_headers "$PWD/.deps/include"

cmake -S . -B build-windows -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DCMAKE_TOOLCHAIN_FILE="$PWD/cmake/mingw-w64-x86_64.cmake"
cmake --build build-windows --parallel
if command -v wine >/dev/null; then
    WINEDEBUG="${WINEDEBUG:--all}" ctest --test-dir build-windows --output-on-failure
else
    echo "Wine is unavailable. Skipped the Windows unit test." >&2
fi

stage="$PWD/dist/windows"
rm -rf -- "$stage"
cmake --install build-windows --prefix "$stage" --strip
printf 'Staged Windows plugin: %s/camera-particles-cuda\n' "$stage"
