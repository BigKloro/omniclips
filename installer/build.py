"""Build the desktop installer for the current OS (Windows x64 or macOS arm64).

    python installer/build.py            # -> build/dist/OmniClips-Setup-*.exe or OmniClips-*.dmg

Needs: uv, npm, cmake, git, a C++ compiler. Windows also needs Inno Setup 6 (ISCC)
and the Vulkan SDK (VULKAN_SDK). See installer/README.md.
"""

import argparse
import hashlib
import os
import plistlib
import shutil
import struct
import subprocess
import sys
import tomllib
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAC = sys.platform == "darwin"
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
PYTHON_VERSION = "3.12"
WHISPER_COMMIT = "96ec4d9823e9d0211944172da35f9f29134af990"  # v1.9.6

_MAC_FF = "https://ffmpeg.martin-riedl.de/download/macos/arm64/1795207104_9.1"
FFMPEG = {
    "win32": [
        (
            "https://github.com/GyanD/codexffmpeg/releases/download/9.1/ffmpeg-9.1-essentials_build.zip",
            "b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd",
        )
    ],
    "darwin": [
        (
            f"{_MAC_FF}/ffmpeg.zip",
            "1f66e9a690a7f1c9e60b012379f8869c11818d1797f45b21dbb2f2564ba61ae1",
        ),
        (
            f"{_MAC_FF}/ffprobe.zip",
            "6ef2df5f575042923a28537ab37adf936f28bf3e7b85de23a1447ed447ec1dbd",
        ),
    ],
}
# Allowlist on purpose: nothing from data/, cookies.txt or assets/branding may leak into the bundle.
APP_FILES = [
    "orchestrator.py", "schemas.py", "config.yaml", "vocab_overrides.json", "LICENSE",
    "assembly", "audio", "ingest", "lexicons", "packs", "post", "vision", "web", "frontend/dist",
    "installer/launcher.py",
]  # fmt: skip


def run(*cmd: object, cwd: Path = ROOT, env: dict[str, str] | None = None) -> None:
    print("+", *cmd, flush=True)
    exe = shutil.which(str(cmd[0])) or str(cmd[0])  # npm is npm.cmd on Windows
    subprocess.run(
        [exe, *map(str, cmd[1:])], cwd=cwd, check=True, env={**os.environ, **(env or {})}
    )


def fetch(url: str, sha256: str, target: Path) -> Path:
    if not target.exists():
        print("+ download", url, flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, target.open("wb") as fh:
            shutil.copyfileobj(resp, fh)
    with target.open("rb") as fh:
        actual = hashlib.file_digest(fh, "sha256").hexdigest()
    if actual != sha256:
        target.unlink()
        raise SystemExit(f"Checksum mismatch for {url}: {actual}")
    return target


def stage_app(work: Path, stage: Path) -> None:
    run("npm", "ci", cwd=ROOT / "frontend")
    # An empty API base makes the UI call the server it was loaded from.
    run("npm", "run", "build", cwd=ROOT / "frontend", env={"VITE_API_BASE_URL": ""})
    for rel in APP_FILES:
        src, dst = ROOT / rel, stage / "app" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy(src, dst)


def stage_python(work: Path, stage: Path) -> None:
    # A full relocatable CPython (python-build-standalone), not a venv: venvs embed absolute paths.
    run("uv", "python", "install", PYTHON_VERSION, "--install-dir", work / "python", "--no-bin")
    exe_rel = "bin/python3" if MAC else "python.exe"
    source = next(
        p for p in (work / "python").glob("cpython-*") if p.is_dir() and not p.is_symlink()
    )
    shutil.copytree(source, stage / "python", symlinks=True)
    run("uv", "pip", "install", "--python", stage / "python" / exe_rel, "--break-system-packages",
        "--link-mode", "copy", "-r", "pyproject.toml", "--extra", "gemini")  # fmt: skip


def stage_ffmpeg(work: Path, stage: Path) -> None:
    (stage / "bin").mkdir(parents=True, exist_ok=True)
    for idx, (url, sha256) in enumerate(FFMPEG[sys.platform]):
        with zipfile.ZipFile(fetch(url, sha256, work / f"ffmpeg-{idx}.zip")) as zf:
            for name in zf.namelist():
                base = Path(name).name
                if base in {"ffmpeg", "ffprobe", "ffmpeg.exe", "ffprobe.exe", "LICENSE"}:
                    out = stage / "bin" / ("FFMPEG-LICENSE.txt" if base == "LICENSE" else base)
                    out.write_bytes(zf.read(name))
                    out.chmod(0o755)


def stage_whisper(work: Path, stage: Path) -> None:
    src, out = work / "whisper.cpp", work / "whisper-build"
    if not src.exists():
        run("git", "init", "-q", src)
        run(
            "git",
            "fetch",
            "-q",
            "--depth",
            "1",
            "https://github.com/ggml-org/whisper.cpp",
            WHISPER_COMMIT,
            cwd=src,
        )
        run("git", "checkout", "-q", "FETCH_HEAD", cwd=src)
    flags = [
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_NATIVE=OFF",
        "-DWHISPER_BUILD_TESTS=OFF",
    ]
    if MAC:
        flags += [
            "-DBUILD_SHARED_LIBS=OFF",
            "-DGGML_OPENMP=OFF",
            "-DGGML_METAL_EMBED_LIBRARY=ON",
            "-DCMAKE_OSX_DEPLOYMENT_TARGET=12.0",
        ]
    else:
        # Backends are DLLs probed at runtime: Vulkan covers NVIDIA / AMD / Intel, and PCs
        # without a Vulkan driver fall back to the best CPU variant.
        # OpenMP matters: without it MSVC builds restart threads per graph and CPU speech
        # detection gets over 100 times slower.
        flags += [
            "-DBUILD_SHARED_LIBS=ON",
            "-DGGML_OPENMP=ON",
            "-DGGML_BACKEND_DL=ON",
            "-DGGML_CPU_ALL_VARIANTS=ON",
            "-DGGML_VULKAN=ON",
        ]
    run("cmake", "-S", src, "-B", out, *flags)
    jobs = max(1, (os.cpu_count() or 4) - 2)
    run("cmake", "--build", out, "--config", "Release", "--target", "whisper-cli", "-j", jobs)
    (stage / "bin").mkdir(parents=True, exist_ok=True)
    built = out / "bin" if MAC else out / "bin" / "Release"
    for path in (
        [built / "whisper-cli"] if MAC else [built / "whisper-cli.exe", *built.glob("*.dll")]
    ):
        shutil.copy(path, stage / "bin")
    if not MAC:
        for dll in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll", "vcomp140.dll"):
            shutil.copy(Path(os.environ["SYSTEMROOT"]) / "System32" / dll, stage / "bin")
    shutil.copy(src / "LICENSE", stage / "bin" / "WHISPER-LICENSE.txt")


def package_windows(work: Path, stage: Path, dist: Path) -> None:
    png = (ROOT / "frontend/public/icon-192.png").read_bytes()
    header = struct.pack(
        "<3H4B2H2I", 0, 1, 1, 192, 192, 0, 0, 1, 32, len(png), 22
    )  # ICO holding one PNG
    (stage / "omniclips.ico").write_bytes(header + png)
    iscc = (
        os.environ.get("ISCC")
        or shutil.which("iscc")
        or r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
    )
    run(
        iscc,
        "/Qp",
        f"/DAppVersion={VERSION}",
        f"/DStage={stage}",
        f"/O{dist}",
        ROOT / "installer" / "omniclips.iss",
    )


def package_macos(work: Path, stage: Path, dist: Path) -> None:
    dmg_root = work / "dmg"
    shutil.rmtree(dmg_root, ignore_errors=True)
    contents = dmg_root / "OmniClips.app" / "Contents"
    (contents / "MacOS").mkdir(parents=True)
    shutil.copytree(stage, contents / "Resources", symlinks=True)
    launcher = contents / "MacOS" / "OmniClips"
    launcher.write_text(
        '#!/bin/sh\nR="$(cd "$(dirname "$0")/../Resources" && pwd)"\n'
        # Writing .pyc files into the bundle would break its signature.
        'export PYTHONDONTWRITEBYTECODE=1\nexec "$R/python/bin/python3" "$R/app/installer/launcher.py"\n'
    )
    launcher.chmod(0o755)
    run("sips", "-s", "format", "icns", ROOT / "frontend/public/icon-512.png",
        "--out", contents / "Resources" / "omniclips.icns")  # fmt: skip
    (contents / "Info.plist").write_bytes(plistlib.dumps({
        "CFBundleName": "OmniClips",
        "CFBundleIdentifier": "com.bigkloro.omniclips",
        "CFBundleExecutable": "OmniClips",
        "CFBundleIconFile": "omniclips",
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": VERSION,
        "CFBundleVersion": VERSION,
        "LSMinimumSystemVersion": "12.0",
        "NSHighResolutionCapable": True,
    }))  # fmt: skip
    # Ad-hoc signature only. Developer ID signing + notarization needs an Apple account.
    run("codesign", "--force", "--deep", "--sign", "-", contents.parent)
    (dmg_root / "Applications").symlink_to("/Applications")
    run("hdiutil", "create", "-volname", "OmniClips", "-srcfolder", dmg_root, "-ov", "-format", "UDZO",
        dist / f"OmniClips-{VERSION}-arm64.dmg")  # fmt: skip


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work", type=Path, default=ROOT / "build", help="Scratch directory (reused as a cache)"
    )
    work = parser.parse_args().work.resolve()
    stage, dist = work / "stage", work / "dist"
    shutil.rmtree(stage, ignore_errors=True)
    for path in (stage, dist):
        path.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor() as pool:
        for job in [
            pool.submit(fn, work, stage)
            for fn in (stage_app, stage_python, stage_ffmpeg, stage_whisper)
        ]:
            job.result()
    (package_macos if MAC else package_windows)(work, stage, dist)
    for path in dist.iterdir():
        print(f"{path}  {path.stat().st_size / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
