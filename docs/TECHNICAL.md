# Technical reference

The plugin registers a native OBS effect filter with the ID `camera_particles_cuda` and the display name **Camera Particles (CUDA)**. It takes an SDR video frame from its filter target, keeps the target's output dimensions, and draws the result through OBS's graphics APIs, which use OpenGL on Linux and Direct3D 11 on Windows.

## Frame processing

1. The render thread captures the incoming source on an off-screen texture. At the selected tracking rate, it downsamples the image to at most 640 pixels on the long side for matting or 384 pixels for hand-only tracking. A staged readback passes RGBA pixels to the inference worker.
2. A single pending-frame slot replaces older work when the worker falls behind. ONNX Runtime runs Robust Video Matting, MediaPipe palm detection, and the hand-landmark model on CUDA. The model sessions are checked for CUDA node assignment. Some graph bookkeeping may still run on the CPU.
3. The matting model retains recurrent state on the GPU between frames and resets it after a capture gap or frame-size change. A mask and, in cutout mode, estimated foreground colors return to OBS textures. Hand observations retain five fingertip landmarks and their wrist anchor. Wrist association survives detector order changes, and velocity controls spark length and emission.
4. OBS draws the camera and particles at its render cadence using the latest inference result. The shader applies threshold, cleanup, and softness consistently to the cutout and rear embers. The grayscale mask shows that adjusted opacity. The silhouette emitter samples the same 50% contour set by the threshold.

Motion echoes store up to five downscaled cutouts in a GPU texture ring. Changes in the matte drive echo opacity, and each copy expires after half a second. The cutout's dissolve is a one-shot shader transition with a short particle burst. Halftone is a spatial shader and also works when the tracking effects are disabled.

When a face effect is on, the worker also runs the YuNet face detector on a 640-pixel letterboxed copy of the analysis frame and keeps the largest confident face. The filter smooths the two eye positions and fades the effects over a fraction of a second when the face is lost. Possession renders the camera through a face-space warp into its own texture, which then stands in for the camera in every later pass. Glowing eyes are two additive sprites. The smoke aura is a shader pass with no particles: each pixel samples the person mask at twelve points below itself along a noise-bent path, so smoke appears above the silhouette and scrolling noise breaks it into strands.

The Spectrum Visualizer is a separate source in the same module. It takes samples from the chosen source's audio capture callback, keeps the latest 4096 mono samples, and on each video tick applies a Hann window and a radix-2 FFT. Bins fold into logarithmic bands from 40 Hz to 16 kHz with a 3 dB per octave tilt, an instant rise and a timed fall. It draws with OBS's built-in solid-color effect and does not use CUDA.

Inference and compositing run asynchronously. Camera pixels can lead the matte during rapid movement. The source passes through while CUDA initializes or if tracking fails. OBS hosts the effect directly, and camera frames stay on the machine.

## Source map

| File | Responsibility |
| --- | --- |
| `plugin.cpp` | OBS registration, settings, frame staging, worker queue, particle rendering, and diagnostics. |
| `tracking.cpp`, `tracking.hpp` | CUDA initialization, ONNX sessions, matting state, model input and output, palm and fingertip geometry. |
| `spectrum-analysis.cpp`, `spectrum-analysis.hpp` | Windowing, FFT, band mapping, and level and peak smoothing for the visualizer. |
| `spectrum-source.cpp`, `spectrum-source.hpp` | The Spectrum Visualizer source: audio capture, settings, and bar, ring and spark drawing. |
| `hand-motion.cpp`, `hand-motion.hpp` | Hand association, fingertip smoothing and prediction, and emitter fade-out. |
| `camera-particles-controls.effect` | Camera and matte rendering, compositing and ember occlusion. |
| `tests/spectrum-test.cpp` | Tone isolation, band fall, peak hold, silence and sub-bin bass checks. |
| `tests/hand-motion-test.cpp` | Detector reordering, jitter, motion velocity, dropout and reacquisition regression checks. |

## Installed files

On Linux, OBS loads the module from `${XDG_DATA_HOME:-$HOME/.local/share}/obs-studio/plugins/camera-particles-cuda`. The installer links that path to a versioned release directory. The module's ELF runpath uses `$ORIGIN/runtime/onnxruntime/capi`. NVIDIA libraries are loaded from `runtime/nvidia` relative to the resolved module, and shader and model resources live in `data/`. The release keeps its shared libraries in the per-user plugin directory.

On Windows, OBS loads the module from `%ProgramData%\obs-studio\plugins\camera-particles-cuda\bin\64bit`, with shader and model resources in the plugin's `data` folder. ONNX Runtime and the NVIDIA libraries sit together in `bin\64bit\runtime`. The module has no import-table dependency on ONNX Runtime. When tracking starts it loads `onnxruntime.dll` and each NVIDIA library from that folder by full path, so an `onnxruntime.dll` in `System32` or on `PATH` is never used.

[OBS graphics API](https://docs.obsproject.com/graphics) · [OBS Linux module loader](https://github.com/obsproject/obs-studio/blob/master/frontend/plugin-manager/PluginModuleLoader_Linux.cpp) · [Robust Video Matting inference](https://github.com/PeterL1n/RobustVideoMatting/blob/master/documentation/inference.md)
