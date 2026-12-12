# Dependencies and compatibility

## Supported release target

The release targets **native OBS Studio 33.x on glibc-based Linux x86-64**, using OBS's OpenGL renderer and an NVIDIA CUDA device. It was built and tested on Omarchy with OBS Studio **33.0.3**, a **GeForce GTX 1660**, and NVIDIA driver **620.73.04**. Treat other distributions, OBS builds, and GPUs as unverified. Flatpak, Windows, macOS, ARM, and HDR sources are outside the tested release target.

The prebuilt module needs glibc **2.35** or newer, `GLIBCXX_3.4.30` or newer, and the libobs ABI exported by the host OBS build. These are minimums observed in the module itself. The OBS installation, ONNX Runtime wheel and NVIDIA driver may have additional platform requirements. Build the source release against the libobs development package that matches your OBS installation if the binary archive cannot resolve its shared libraries.

Use a current NVIDIA driver compatible with CUDA 12.9. NVIDIA lists **575.51.03** for the CUDA 12.9 GA toolkit and higher patch versions for the 12.9 updates. The plugin uses prebuilt user-space libraries as listed below. A CUDA compiler and full toolkit are unnecessary. [NVIDIA CUDA 12.9.2 release notes](https://docs.nvidia.com/cuda/archive/12.9.2/pdf/CUDA_Toolkit_Release_Notes.pdf) · [ONNX Runtime CUDA requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

## Windows preview target

The Windows archive targets **OBS Studio 33.x on 64-bit Windows 10 or 11**, using OBS's Direct3D 11 renderer and an NVIDIA CUDA device. The module is cross-compiled on Linux with MinGW-w64 against the libobs from the OBS Studio **33.0.3** Windows release. It links its C++ runtime statically and imports only `obs.dll` and the Windows universal C runtime. Under Wine it loads against that `obs.dll`, loads the pinned ONNX Runtime and NVIDIA libraries, and stops where CUDA asks for an NVIDIA driver. Rendering and tracking in OBS on Windows are unverified.

The Windows installer needs Windows PowerShell 5.1 and uses [requirements-runtime-windows.lock](../requirements-runtime-windows.lock) to select and verify the Windows x64 wheels. The versions match the Linux table except **nvidia-cublas-cu12 12.9.2.10**, the newest 12.9 release published for Windows. The models are the same files with the same checksums.

## Install and build tools

| Dependency | Purpose |
| --- | --- |
| Native OBS Studio 33.x and NVIDIA driver | Load the filter, provide the OpenGL renderer and run CUDA inference. |
| Bash, GNU coreutils, `ldd`, `curl`, and `uv` | Install the module per user and fetch or verify its dependencies. |
| CPython 3.13 | Select and unpack the matching ONNX Runtime wheel. The installer asks uv to provision it if needed. The OBS process does not embed Python. |
| libobs development package, CMake 3.20+, C++17 compiler | Build the source archive against the target OBS installation. The development package must provide the `OBS::libobs` CMake target. |
| GNU tar, gzip, and strip | Produce the release archives from source. |

## Pinned runtime libraries

The installer uses [requirements-runtime.lock](../requirements-runtime.lock) to select and verify the Linux x86-64 wheels. These versions are installed in the plugin's private runtime directory.

| Package | Version |
| --- | --- |
| onnxruntime-gpu | 1.24.4 |
| nvidia-cuda-runtime-cu12 | 12.9.79 |
| nvidia-cublas-cu12 | 12.9.3.13 |
| nvidia-cudnn-cu12 | 9.28.1.4 |
| nvidia-cufft-cu12 | 11.4.1.4 |
| nvidia-curand-cu12 | 10.3.10.19 |
| nvidia-cuda-nvrtc-cu12 | 12.9.86 |
| nvidia-nvjitlink-cu12 | 12.9.86 |

## Models

| Asset | Provenance |
| --- | --- |
| `rvm_mobilenetv3_fp32.onnx` | Official Robust Video Matting MobileNetV3 export from release 1.0.0. |
| `palm_detection_mediapipe_2023feb.onnx` | OpenCV Zoo's MediaPipe palm detector export. |
| `handpose_estimation_mediapipe_2023feb.onnx` | OpenCV Zoo's MediaPipe hand-landmark export. |
| `face_detection_yunet_2023mar.onnx` | OpenCV Zoo's YuNet face detector with five landmarks. |

The [dependency fetcher](../scripts/fetch-dependencies.sh) pins the model locations and verifies SHA-256 hashes for the ONNX files and build headers. First-time installation accesses PyPI, GitHub Releases, and Hugging Face. A source build also retrieves the versioned ONNX Runtime headers from jsDelivr.

[Third-party notices](../THIRD-PARTY-NOTICES.md)
