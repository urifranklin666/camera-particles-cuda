#!/usr/bin/env bash
# Cross-builds the Windows x64 module and writes its release archive to dist/releases.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

version="$(< VERSION)"
if [[ ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "Packaging requires a valid VERSION file." >&2
    exit 1
fi
command -v zip >/dev/null || { echo "Missing dependency: zip" >&2; exit 1; }
./scripts/build-windows.sh

slug="camera-particles-cuda-$version-windows-x64"
output="$PWD/dist/releases"
mkdir -p -- "$output"
temporary="$(mktemp -d "$output/.package.XXXXXX")"
trap 'rm -rf -- "$temporary"' EXIT
root="$temporary/$slug"
mkdir -p "$root/payload" "$root/source"
cp -a -- dist/windows/camera-particles-cuda "$root/payload/"
cp -a -- windows/install.cmd windows/install.ps1 requirements-runtime-windows.lock \
    VERSION LICENSE CHANGELOG.md THIRD-PARTY-NOTICES.md README.md docs "$root/"
# The archive carries the corresponding source and the scripts that build it.
cp -a -- VERSION LICENSE CHANGELOG.md THIRD-PARTY-NOTICES.md README.md docs \
    CMakeLists.txt cmake windows camera-particles-controls.effect hand-motion.cpp hand-motion.hpp \
    plugin.cpp tracking.cpp tracking.hpp spectrum-analysis.cpp spectrum-analysis.hpp \
    spectrum-source.cpp spectrum-source.hpp setup.sh install.sh requirements-runtime.lock \
    requirements-runtime-windows.lock scripts tests "$root/source/"

archive="$slug.zip"
find "$root" -exec touch -h -d "@${SOURCE_DATE_EPOCH:-0}" {} +
(
    cd "$temporary"
    find "$slug" -type f | LC_ALL=C sort | TZ=UTC zip -X -q "$archive" -@
    sha256sum "$archive" > "$slug-SHA256SUMS"
)
mv -f -- "$temporary/$archive" "$temporary/$slug-SHA256SUMS" "$output/"
printf 'Release assets: %s\n' "$output"
