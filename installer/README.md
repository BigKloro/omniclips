# Desktop installer

`python installer/build.py` builds the installer for the OS it runs on and writes it to `build/dist/`.

| | Windows x64 | macOS (Apple Silicon) |
| :--- | :--- | :--- |
| Output | `OmniClips-Setup-<version>.exe` | `OmniClips-<version>-arm64.dmg` |
| Build tools | uv, npm, git, CMake, Visual Studio C++, Vulkan SDK (`VULKAN_SDK`), Inno Setup 6 (`ISCC` if not in the default folder) | uv, npm, git, CMake, Xcode command line tools |
| GPU | Vulkan, falls back to CPU | Metal |

The *Desktop installers* GitHub workflow builds both. Run it by hand, or push a `v*` tag to also get a draft release.

## What the user gets
- Python, FFmpeg, `whisper-cli` and the web UI are inside the installer. The speech model (874 MB) downloads on first launch.
- Clips, settings and `omniclips.log` live in `%LOCALAPPDATA%\OmniClips` or `~/Library/Application Support/OmniClips`. Uninstalling keeps them.
- Demucs, diarization, upscaling and RIFE are not included. They still need the manual setup in the main README.

## Before a public release
- **Signing:** builds are not signed with a publisher certificate. Windows SmartScreen and macOS Gatekeeper warn users until you add an Authenticode certificate and an Apple Developer ID with notarization.
- **FFmpeg:** the bundled builds are GPL. Publish the matching source (or a link to it) next to the installer.
- **Updating pins:** FFmpeg URLs and checksums and the whisper.cpp commit are at the top of `build.py`. Models are at the top of `launcher.py`.
