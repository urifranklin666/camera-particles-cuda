# Sourced by the dependency scripts. Fetches URL to PATH unless PATH already has the SHA-256.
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

# Fetches the ONNX Runtime headers that match the pinned runtime into HEADER_DIR.
fetch_onnxruntime_headers() {
    local headers="$1" name checksum
    local sdk=https://cdn.jsdelivr.net/gh/microsoft/onnxruntime@v1.24.4/include/onnxruntime/core/session
    mkdir -p -- "$headers"
    while read -r name checksum; do
        download "$sdk/$name" "$headers/$name" "$checksum"
    done <<'HEADERS'
onnxruntime_c_api.h 9ed0d7054a4e74249467365b25b415d36f51a44a6349e2a994a1812e4723d1e2
onnxruntime_cxx_api.h 5eb8809db561261210ffcafcf9823873f0603fd799542797b6b728bb3f75e5f6
onnxruntime_cxx_inline.h 022f4559009a35b157bc05a1aae9a59a2603a17e535d9410a49d0f9187f18039
onnxruntime_ep_c_api.h e94ac3490697bdb107844fa9d403952ee7136134132a057eae5c1207b57ce352
onnxruntime_float16.h 88b242845d25981633a0bbd1c148e273cf8bfb016ea3f57c4af41a06530f72b0
HEADERS
}
