#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: fetch-dependencies.sh RUNTIME_DIR MODEL_DIR [HEADER_DIR]" >&2
    exit 2
fi
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
runtime="$1"
models="$2"
headers="${3:-}"
for program in uv curl sha256sum; do
    command -v "$program" >/dev/null || { echo "Missing dependency: $program" >&2; exit 1; }
done
mkdir -p -- "$runtime" "$models"

lock="$project/requirements-runtime.lock"
read -r lock_hash _ < <(sha256sum "$lock")
ort="$runtime/onnxruntime/capi"
if [[ ! -f "$runtime/.camera-particles-runtime" ||
      "$(< "$runtime/.camera-particles-runtime")" != "$lock_hash" ||
      ! -f "$ort/libonnxruntime.so.1.24.4" ]]; then
    if ! uv python find 3.13 >/dev/null 2>&1; then
        uv python install 3.13
    fi
    uv pip install --python 3.13 --target "$runtime" --no-deps --only-binary :all: \
        --require-hashes --reinstall --index-url https://pypi.org/simple -r "$lock"
    printf '%s\n' "$lock_hash" > "$runtime/.camera-particles-runtime"
fi
if [[ ! -e "$ort/libonnxruntime.so.1" ]]; then
    ln -sf -- libonnxruntime.so.1.24.4 "$ort/libonnxruntime.so.1"
fi

download() {
    local url="$1" path="$2" checksum="$3"
    if [[ -f "$path" ]] && printf '%s  %s\n' "$checksum" "$path" | sha256sum -c --status; then
        return
    fi
    local temporary
    temporary="$(mktemp -- "$path.XXXXXX")"
    if ! curl --fail --location --silent --show-error --retry 2 "$url" -o "$temporary" ||
       ! printf '%s  %s\n' "$checksum" "$temporary" | sha256sum -c --status; then
        rm -f -- "$temporary"
        printf 'Download or checksum failed for %s\n' "$url" >&2
        return 1
    fi
    chmod 644 -- "$temporary"
    mv -f -- "$temporary" "$path"
}

zoo=https://huggingface.co/opencv/opencv_zoo/resolve/d4938dfc9d4ec5d098bfa33e98b3f3345a236586/models
download "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx" \
    "$models/rvm_mobilenetv3_fp32.onnx" 88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828
download "$zoo/palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx" \
    "$models/palm_detection_mediapipe_2023feb.onnx" 78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c
download "$zoo/handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx" \
    "$models/handpose_estimation_mediapipe_2023feb.onnx" db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c

if [[ -n "$headers" ]]; then
    mkdir -p -- "$headers"
    sdk=https://cdn.jsdelivr.net/gh/microsoft/onnxruntime@v1.24.4/include/onnxruntime/core/session
    while read -r name checksum; do
        download "$sdk/$name" "$headers/$name" "$checksum"
    done <<'HEADERS'
onnxruntime_c_api.h 9ed0d7054a4e74249467365b25b415d36f51a44a6349e2a994a1812e4723d1e2
onnxruntime_cxx_api.h 5eb8809db561261210ffcafcf9823873f0603fd799542797b6b728bb3f75e5f6
onnxruntime_cxx_inline.h 022f4559009a35b157bc05a1aae9a59a2603a17e535d9410a49d0f9187f18039
onnxruntime_ep_c_api.h e94ac3490697bdb107844fa9d403952ee7136134132a057eae5c1207b57ce352
onnxruntime_float16.h 88b242845d25981633a0bbd1c148e273cf8bfb016ea3f57c4af41a06530f72b0
HEADERS
fi
