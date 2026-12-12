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

source "$project/scripts/download.sh"

zoo=https://huggingface.co/opencv/opencv_zoo/resolve/d4938dfc9d4ec5d098bfa33e98b3f3345a236586/models
download "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx" \
    "$models/rvm_mobilenetv3_fp32.onnx" 88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828
download "$zoo/palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx" \
    "$models/palm_detection_mediapipe_2023feb.onnx" 78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c
download "$zoo/handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx" \
    "$models/handpose_estimation_mediapipe_2023feb.onnx" db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c
download "$zoo/face_detection_yunet/face_detection_yunet_2023mar.onnx" \
    "$models/face_detection_yunet_2023mar.onnx" 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4

if [[ -n "$headers" ]]; then
    fetch_onnxruntime_headers "$headers"
fi
