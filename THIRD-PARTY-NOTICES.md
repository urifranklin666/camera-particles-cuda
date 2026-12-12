# Third-party notices

The Camera Particles plugin source and shader are released under the GNU General Public License, version 3 or later. The complete text is in [LICENSE](LICENSE). The binary archive contains the corresponding plugin source and the scripts used to build and install it.

| Component | Origin and terms |
| --- | --- |
| OBS Studio and libobs | OBS Project and contributors. OBS Studio is distributed under GPL-2.0-or-later. The host OBS installation supplies libobs. [OBS source and license](https://github.com/obsproject/obs-studio) |
| ONNX Runtime | Copyright Microsoft Corporation. MIT. The installer fetches the official ONNX Runtime GPU wheel, which carries its own license and third-party notices. [ONNX Runtime license](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) · [GPU wheel](https://pypi.org/project/onnxruntime-gpu/1.24.4/) |
| Robust Video Matting | Shanchuan Lin, Linjie Yang, Imran Saleemi and Soumyadip Sengupta. The installer fetches the MobileNetV3 ONNX weight file from the upstream release. The upstream project publishes its GPL-3.0 license. [Project and license](https://github.com/PeterL1n/RobustVideoMatting) · [Model release](https://github.com/PeterL1n/RobustVideoMatting/releases/tag/v1.0.0) |
| MediaPipe palm and hand-landmark exports | Google MediaPipe models exported by OpenCV Zoo. The upstream model directories specify Apache-2.0. The installer fetches the unmodified ONNX files. [Palm model notice](https://github.com/opencv/opencv_zoo/tree/main/models/palm_detection_mediapipe) · [Hand model notice](https://github.com/opencv/opencv_zoo/tree/main/models/handpose_estimation_mediapipe) |
| YuNet face detector | Shiqi Yu and contributors, distributed by OpenCV Zoo under the MIT license. The installer fetches the unmodified ONNX file. [Model notice](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) |
| NVIDIA CUDA and cuDNN | Copyright NVIDIA Corporation. The installer fetches NVIDIA's published wheels. Their respective NVIDIA terms apply. [CUDA license](https://docs.nvidia.com/cuda/eula/index.html) · [cuDNN downloads and licensing](https://developer.nvidia.com/cudnn-downloads) |

The distribution archives contain the plugin, its source and installer, and related documentation. OBS, ONNX Runtime, the model weights and the NVIDIA libraries are obtained from their upstream distributions.
