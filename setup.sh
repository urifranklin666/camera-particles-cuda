#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

./scripts/fetch-dependencies.sh "$PWD/.deps/runtime" "$PWD/.deps/models" "$PWD/.deps/include"
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build --parallel
ctest --test-dir build --output-on-failure

# Stage each build independently because OBS can hold a module open between installations.
mkdir -p dist/builds
staged="$(mktemp -d "$PWD/dist/builds/dev.XXXXXX")"
cmake --install build --prefix "$staged"
ln -s -- "$PWD/.deps/runtime" "$staged/camera-particles-cuda/runtime"
ln -s -- "$staged" "$staged/latest"
mv -Tf -- "$staged/latest" "$PWD/dist/latest"
printf 'Staged plugin: %s/camera-particles-cuda\n' "$staged"
