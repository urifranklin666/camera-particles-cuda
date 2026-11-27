# Camera Particles (CUDA) for OBS Studio

A native OBS video filter for Linux. Fingertip sparks follow your hands, silhouette sparks trace your outline, and embers can pass behind you. You can keep your room visible, remove it for a transparent cutout, or preview the grayscale person mask. The plugin processes camera frames locally.

## Install

Use native **OBS Studio 33.x** on **Linux x86-64** with an NVIDIA GPU and driver compatible with CUDA 12.9. The installer uses `uv` and `curl` to download pinned dependencies. Allow roughly 4 GB for the installed runtime and additional space for the download cache. After installation, use the filter offline.

Download the Linux archive, extract it, and run the installer from the extracted directory. [GitHub releases](https://github.com/urifranklin666/camera-particles-cuda/releases/latest)

```sh
./install.sh
```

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

## Troubleshooting

- **Filter missing.** Relaunch OBS and confirm that you are using a native 33.x installation. Check **Help → Log Files → View Current Log** for `camera-particles-cuda`.
- **Camera appears without effects.** Check the log for `CUDA active for person matting, palm detection and hand landmarks`. If initialization failed, the preceding CUDA or model error identifies the missing dependency.
- **Cutout trails rapid movement.** Increase the tracking update limit if your scene has GPU headroom. The live camera and asynchronous matte can be a few frames apart.
- **Drop in OBS rendering performance.** Lower the tracking update limit or disable unneeded effects. Apply the filter to the camera itself to keep the tracking input focused on the subject.

## Update or uninstall

Run `./install.sh` from a new release, then relaunch OBS. To remove the managed installation, run `./install.sh --uninstall` and relaunch OBS. Old release files are retained under `${XDG_DATA_HOME:-$HOME/.local/share}/camera-particles-cuda/releases`. Once OBS has exited, you can delete unused release directories to reclaim space.

[Technical reference](docs/TECHNICAL.md) · [Build and release guide](docs/RELEASING.md) · [Release notes](CHANGELOG.md) · [License](LICENSE) · [Third-party notices](THIRD-PARTY-NOTICES.md)
