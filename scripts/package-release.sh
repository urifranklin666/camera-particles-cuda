#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

version="$(< VERSION)"
if [[ ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ || "$(uname -s)-$(uname -m)" != Linux-x86_64 ]]; then
    echo "Packaging requires Linux x86-64 and a valid VERSION file." >&2
    exit 1
fi
./setup.sh

slug="camera-particles-cuda-$version"
output="$PWD/dist/releases"
mkdir -p -- "$output"
temporary="$(mktemp -d "$output/.package.XXXXXX")"
trap 'rm -rf -- "$temporary"' EXIT
root="$temporary/$slug-source"
mkdir -p "$root"
cp -a -- VERSION LICENSE CHANGELOG.md THIRD-PARTY-NOTICES.md README.md docs \
    CMakeLists.txt cmake windows camera-particles-controls.effect hand-motion.cpp hand-motion.hpp \
    plugin.cpp tracking.cpp tracking.hpp spectrum-analysis.cpp spectrum-analysis.hpp \
    spectrum-source.cpp spectrum-source.hpp setup.sh install.sh requirements-runtime.lock \
    requirements-runtime-windows.lock scripts tests "$root/"

archive() {
    tar --sort=name --mtime="@${SOURCE_DATE_EPOCH:-0}" --owner=0 --group=0 --numeric-owner \
        -C "$temporary" -cf - "$(basename -- "$root")" | gzip -n > "$temporary/$1"
}
source_archive="$slug-source.tar.gz"
binary_archive="$slug-linux-x86_64.tar.gz"
archive "$source_archive"
mv -- "$root" "$temporary/$slug-linux-x86_64"
root="$temporary/$slug-linux-x86_64"
mkdir -p "$root/payload"
strip --strip-unneeded -o "$root/payload/camera-particles-cuda.so" \
    dist/latest/camera-particles-cuda/camera-particles-cuda.so
archive "$binary_archive"
(
    cd "$temporary"
    sha256sum "$binary_archive" "$source_archive" > "$slug-SHA256SUMS"
)
mv -f -- "$temporary/$binary_archive" "$temporary/$source_archive" "$temporary/$slug-SHA256SUMS" "$output/"
printf 'Release assets: %s\n' "$output"
