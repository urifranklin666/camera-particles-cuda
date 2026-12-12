# Camera Particles (CUDA) for OBS Studio

A native OBS video filter for Linux and Windows. Fingertip sparks follow your hands, silhouette sparks trace your outline, and embers can pass behind you. You can keep your room visible, remove it for a transparent cutout, or preview the grayscale person mask. The plugin processes camera frames locally.

## Install

Use native **OBS Studio 33.x** on **Linux x86-64** with an NVIDIA GPU and driver compatible with CUDA 12.9. The installer uses `uv` and `curl` to download pinned dependencies. Allow roughly 4 GB for the installed runtime and additional space for the download cache. After installation, use the filter offline.

Download the Linux archive, extract it, and run the installer from the extracted directory. [GitHub releases](https://github.com/urifranklin666/camera-particles-cuda/releases/latest)

```sh
./install.sh
```

### Windows

The Windows build is a preview. It is cross-compiled and checked under Wine up to the point where CUDA needs an NVIDIA driver, and it has not been validated in OBS on Windows yet.

Use **OBS Studio 33.x** on **64-bit Windows 10 or 11** with an NVIDIA GPU and a driver compatible with CUDA 12.9. Download the Windows archive, extract it, close OBS, and double-click `install.cmd`. The installer downloads about 2 GB of pinned ONNX Runtime and NVIDIA libraries plus the three models, verifies their checksums, and installs the plugin with about 3 GB of files to `%ProgramData%\obs-studio\plugins\camera-particles-cuda`. To remove it, run `install.cmd -Uninstall` from a Command Prompt in the extracted folder.

### Linux archives

The binary archive includes the plugin and its corresponding source. If the installer reports incompatible system libraries, use the source archive and run the same command. The source installation needs the OBS development package, a C++17 compiler, and CMake. The platform requirements, tested configuration, and dependency versions are in [Dependencies](docs/DEPENDENCIES.md).

## Add the filter

1. Launch or relaunch OBS. Right-click the camera source and choose **Filters**.
2. Under **Effect Filters**, click **+ → Camera Particles (CUDA)**. The camera passes through while tracking starts. All three effects are enabled by default.
3. Choose **Grayscale person mask** under **Output mode** to inspect the matte. White is the person, black is the background, and gray is partial coverage.
4. Choose **Camera and effects** to keep the camera background, or **Person cutout and effects** to make it transparent. For a cutout, place the camera source above gameplay or a background in the OBS scene.

| Control | What it changes |
| --- | --- |
| Hand sparks | Sparks follow smoothed fingertips and leave longer trails during faster movement. |
| Silhouette sparks | Sparks follow the person mask's outline. |
| Embers behind you | The person mask hides particles behind the subject. |
| Particle intensity | Changes the emission rate of the enabled effects. |
| Mask threshold | Starts at 0.50. Lower it to retain more of the outline or raise it to trim background bleed. |
| Mask cleanup | Raise it to suppress faint background pixels. Starts at 0. |
| Edge softness | Raise it for gentler transitions or lower it for sharper edges. Starts at 0. |
| Max tracking updates per second | Limits the inference rate. Lower it to reduce GPU load when streaming. |

## Visual effects

The **Visual effects** group contains four additional looks.

| Effect | How to use it |
| --- | --- |
| **Motion echoes** | Turn it on and move across the frame to leave warm, delayed copies of your silhouette. **Echo strength** changes their opacity. Works in Camera and effects and Person cutout and effects. |
| **Dissolve and rebuild** | Choose **Person cutout and effects**, then click **Play dissolve and rebuild**. The cutout breaks into sparks, briefly reveals the scene beneath it, and rebuilds. Click **Dissolve** to stay hidden and **Rebuild** to return. To trigger them live, assign **Dissolve and rebuild**, **Dissolve** and **Rebuild** under the camera source in OBS **Settings → Hotkeys**. |
| **Halftone** | Turn it on to render the camera in warm ink and cream dots. **Halftone dot spacing** changes the print texture. Use it on the whole camera or on the transparent cutout. |
| **Smoke aura** | Turn it on to send smoke rising off your outline. It passes behind you in both camera modes. **Smoke strength** changes its density and **Smoke color** tints it. |

## Face effects

The **Face effects** group follows the largest face in the picture. The effects fade out when the face is lost and return when it is found again.

| Effect | How to use it |
| --- | --- |
| **Glowing eyes** | Turn it on to light both eyes with a flickering glow. **Eye glow strength** changes its size and brightness, and **Eye glow color** sets the hue. |
| **Possession** | Turn it on to drain the color from your face, blacken the eye sockets, and warp and tear the picture around it. **Possession strength** scales the look. It combines well with glowing eyes. |

## Spectrum Visualizer

The plugin also adds a source that draws the frequency spectrum of any OBS audio source. It runs on the CPU and works without an NVIDIA GPU.

1. In a scene, click **+** under **Sources** and choose **Spectrum Visualizer**.
2. Pick the **Audio source** to follow, such as Desktop Audio, a microphone, or a media source.
3. Choose a **Style**: bars rising from the bottom, bars mirrored around the middle, or a ring.

| Control | What it changes |
| --- | --- |
| Width, Height | The size of the source in pixels. The background is transparent. |
| Bands | The number of bars, from 8 to 128, spread from 40 Hz to 16 kHz. |
| Quiet color, Loud color | Bars blend from the quiet color at their base to the loud color as they grow. |
| Sensitivity | Raises or lowers every band. Increase it for quiet sources. |
| Fall speed | How quickly bars drop after a sound ends. |
| Peak markers | A thin cap that hangs above each bar and falls slowly. |
| Sparks on beats | Bars throw sparks when a band jumps. Applies to both bar styles. |

## Troubleshooting

- **Filter missing.** Relaunch OBS and confirm that you are using a native 33.x installation. Check **Help → Log Files → View Current Log** for `camera-particles-cuda`.
- **Camera appears without effects.** Check the log for `CUDA active for person matting, hand tracking and face detection`. If initialization failed, the preceding CUDA or model error identifies the missing dependency.
- **Cutout trails rapid movement.** Increase the tracking update limit if your scene has GPU headroom. The live camera and asynchronous matte can be a few frames apart.
- **Drop in OBS rendering performance.** Lower the tracking update limit or disable unneeded effects. Apply the filter to the camera itself to keep the tracking input focused on the subject.

## Update or uninstall

On Windows, run `install.cmd` from a new release with OBS closed. An update reuses the installed libraries when their pinned versions are unchanged.

On Linux, run `./install.sh` from a new release, then relaunch OBS. To remove the managed installation, run `./install.sh --uninstall` and relaunch OBS. Old release files are retained under `${XDG_DATA_HOME:-$HOME/.local/share}/camera-particles-cuda/releases`. Once OBS has exited, you can delete unused release directories to reclaim space.

[Technical reference](docs/TECHNICAL.md) · [Build and release guide](docs/RELEASING.md) · [Release notes](CHANGELOG.md) · [License](LICENSE) · [Third-party notices](THIRD-PARTY-NOTICES.md)
