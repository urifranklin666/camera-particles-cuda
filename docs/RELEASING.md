# Build and release

## Build and test

Use the setup script from the source archive or repository directory.

```sh
./setup.sh
```

This fetches pinned dependencies, builds against the local OBS development package, runs CTest, and stages a development build under `dist/latest`. Use `./install.sh` to provision a separate per-user installation for OBS. The development stage shares its runtime with the build directory.

Before distributing a new version, check the installed artifact in native OBS. Verify that it appears under **Effect Filters**, CUDA starts, the grayscale mask and cutout render, both mask sliders affect the preview, and hand sparks disappear after tracking is lost. Check ember occlusion and try switching between cutout and camera modes.

## Build for Windows

The Windows module is cross-compiled on Linux. Install the MinGW-w64 GCC toolchain, CMake, `curl`, `unzip`, and optionally Wine, then run the build script.

```sh
./scripts/build-windows.sh
```

This fetches the pinned OBS Studio Windows release and matching libobs headers into `.deps/windows`, builds with [the MinGW toolchain file](../cmake/mingw-w64-x86_64.cmake), runs the unit test under Wine when available, and stages the plugin under `dist/windows`. `./scripts/package-release-windows.sh` builds and writes `camera-particles-cuda-VERSION-windows-x64.zip` with its SHA-256 file to `dist/releases/`. The zip holds the module, the installer, and the corresponding source under `source/`.

Before distributing a Windows archive, run `install.cmd` from an extracted copy on Windows with an NVIDIA GPU and repeat the OBS checks above. Confirm that the effect compiles under Direct3D 11 by checking the OBS log for shader errors.

## Create release assets

Update [VERSION](../VERSION) and [CHANGELOG.md](../CHANGELOG.md), then build the archives with the release script.

```sh
./scripts/package-release.sh
```

Each version produces three files in `dist/releases/`.

- `camera-particles-cuda-VERSION-linux-x86_64.tar.gz` includes a stripped prebuilt module, its corresponding source, installer, license, and docs.
- `camera-particles-cuda-VERSION-source.tar.gz` includes the same source and build files. Its installer builds locally.
- `camera-particles-cuda-VERSION-SHA256SUMS` records the SHA-256 digest of each archive.

Verify the archives from that directory with `sha256sum -c camera-particles-cuda-VERSION-SHA256SUMS`. Before attaching the files to a release, test the installer from an extracted binary archive outside the source tree and verify that the package loads with the extracted folder gone. An isolated `XDG_DATA_HOME` can keep release validation separate from your usual OBS plugin directory.

The release builder packages the files listed in the script. The installer retrieves the runtime and model files from upstream. The binary archive carries the matching source and the scripts that build and install it. Keep the license and notices in both archives.
