# Technical reference

The plugin registers a native OBS effect filter with the ID `camera_particles_cuda` and the display name **Camera Particles (CUDA)**. It takes an SDR video frame from its filter target, keeps the target's output dimensions, and draws the result through OBS's OpenGL graphics APIs.

## Frame processing

1. The render thread captures the incoming source on an off-screen texture. At the selected tracking rate, it downsamples the image to at most 640 pixels on the long side for matting or 384 pixels for hand-only tracking. A staged OpenGL readback passes RGBA pixels to the inference worker.
2. A single pending-frame slot replaces older work when the worker falls behind. ONNX Runtime runs Robust Video Matting, MediaPipe palm detection, and the hand-landmark model on CUDA. The model sessions are checked for CUDA node assignment. Some graph bookkeeping may still run on the CPU.
3. The matting model retains recurrent state on the GPU between frames and resets it after a capture gap or frame-size change. A mask and, in cutout mode, estimated foreground colors return to OBS textures. Hand observations retain five fingertip landmarks and their wrist anchor. Wrist association survives detector order changes, and velocity controls spark length and emission.
4. OBS draws the camera and particles at its render cadence using the latest inference result. The shader applies threshold, cleanup, and softness consistently to the cutout and rear embers. The grayscale mask shows that adjusted opacity. The silhouette emitter samples the same 50% contour set by the threshold.

Inference and compositing run asynchronously. Camera pixels can lead the matte during rapid movement. The source passes through while CUDA initializes or if tracking fails. OBS hosts the effect directly, and camera frames stay on the machine.

## Source map

| File | Responsibility |
| --- | --- |
| `plugin.cpp` | OBS registration, settings, frame staging, worker queue, particle rendering, and diagnostics. |
| `tracking.cpp`, `tracking.hpp` | CUDA initialization, ONNX sessions, matting state, model input and output, palm and fingertip geometry. |
| `hand-motion.cpp`, `hand-motion.hpp` | Hand association, fingertip smoothing and prediction, and emitter fade-out. |
| `camera-particles-controls.effect` | Camera and matte rendering, compositing and ember occlusion. |
| `tests/hand-motion-test.cpp` | Detector reordering, jitter, motion velocity, dropout and reacquisition regression checks. |

## Installed files

On Linux, OBS loads the module from `${XDG_DATA_HOME:-$HOME/.local/share}/obs-studio/plugins/camera-particles-cuda`. The installer links that path to a versioned release directory. The module's ELF runpath uses `$ORIGIN/runtime/onnxruntime/capi`. NVIDIA libraries are loaded from `runtime/nvidia` relative to the resolved module, and shader and model resources live in `data/`. The release keeps its shared libraries in the per-user plugin directory.

[OBS graphics API](https://docs.obsproject.com/graphics) · [OBS Linux module loader](https://github.com/obsproject/obs-studio/blob/master/frontend/plugin-manager/PluginModuleLoader_Linux.cpp) · [Robust Video Matting inference](https://github.com/PeterL1n/RobustVideoMatting/blob/master/documentation/inference.md)
