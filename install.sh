#!/usr/bin/env bash
set -euo pipefail

project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
data_home="${XDG_DATA_HOME:-$HOME/.local/share}"
plugin_name=camera-particles-cuda
plugins="$data_home/obs-studio/plugins"
dest="$plugins/$plugin_name"
releases="$data_home/$plugin_name/releases"

case "${1:-}" in
    --help|-h)
        printf 'Usage: %s [--uninstall]\n' "$0"
        exit 0
        ;;
    --uninstall)
        if [[ -L "$dest" && "$(readlink -- "$dest")" == "$releases/"*/"$plugin_name" ]]; then
            unlink -- "$dest"
            printf 'Removed the OBS plugin link. Restart OBS. Release files are in %s\n' "$releases"
        else
            printf 'No managed installation to remove at %s\n' "$dest"
        fi
        exit 0
        ;;
    '') ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
esac

if [[ "$(uname -s)-$(uname -m)" != Linux-x86_64 ]]; then
    echo "This release requires native x86-64 Linux." >&2
    exit 1
fi
for program in obs uv curl sha256sum ldd; do
    command -v "$program" >/dev/null || { echo "Missing dependency: $program" >&2; exit 1; }
done
obs_version="$(obs --version 2>/dev/null || true)"
if [[ ! "$obs_version" =~ (^|[[:space:]])33\.[0-9]+ ]]; then
    echo "This release requires a native OBS Studio 33.x installation on PATH." >&2
    exit 1
fi
if [[ -e "$dest" && ! -L "$dest" ]]; then
    printf 'Move the existing plugin directory first: %s\n' "$dest" >&2
    exit 1
fi

version="$(< "$project/VERSION")"
if [[ ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "Invalid release version." >&2
    exit 1
fi
module="$project/payload/$plugin_name.so"
if [[ ! -f "$module" ]]; then
    "$project/setup.sh"
    module="$(realpath "$project/dist/latest/$plugin_name/$plugin_name.so")"
fi

mkdir -p -- "$releases" "$plugins"
release="$(mktemp -d "$releases/$version.XXXXXX")"
link_dir=''
activated=false
cleanup() {
    if [[ -n "$link_dir" ]]; then rm -rf -- "$link_dir"; fi
    if [[ "$activated" == false && "$(readlink -- "$dest" 2>/dev/null || true)" != "$release/$plugin_name" ]]; then
        rm -rf -- "$release"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

stage="$release/$plugin_name"
install -D -m755 -- "$module" "$stage/$plugin_name.so"
install -D -m644 -- "$project/camera-particles-controls.effect" "$stage/data/camera-particles-controls.effect"
for file in VERSION LICENSE THIRD-PARTY-NOTICES.md; do
    install -m644 -- "$project/$file" "$stage/$file"
done
"$project/scripts/fetch-dependencies.sh" "$stage/runtime" "$stage/data/models"
if ! dependencies="$(ldd "$stage/$plugin_name.so" 2>&1)" || [[ "$dependencies" == *'not found'* ]]; then
    printf 'This build has unresolved shared libraries:\n%s\n' "$dependencies" >&2
    echo "Use the source archive to build against your local OBS and system libraries." >&2
    exit 1
fi

link_dir="$(mktemp -d "$plugins/.camera-particles-link.XXXXXX")"
ln -s -- "$stage" "$link_dir/$plugin_name"
mv -Tf -- "$link_dir/$plugin_name" "$dest"
activated=true
printf 'Installed Camera Particles (CUDA) %s. Launch OBS and add it under Effect Filters.\n' "$version"
