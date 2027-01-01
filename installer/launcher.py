"""Desktop entrypoint used by the packaged Windows / macOS app.

Seeds a per-user workspace, starts the web bridge, downloads missing models and
opens the studio in the default browser. Closing the window stops everything.
"""

import functools
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent  # source tree copy: app/
BIN_DIR = APP_DIR.parent / "bin"  # ffmpeg, ffprobe, whisper-cli
PORT = 8770

# (workspace path, bytes, sha256, url). URLs are pinned to a repo revision.
MODELS = [
    (
        "bin/models/ggml-silero-v5.1.2.bin",
        885098,
        "29940d98d42b91fbd05ce489f3ecf7c72f0a42f027e4875919a28fb4c04ea2cf",
        "https://huggingface.co/ggml-org/whisper-vad/resolve/9ffd54a1e1ee413ddf265af9913beaf518d1639b/ggml-silero-v5.1.2.bin",
    ),
    (
        "bin/models/face_detection_yunet_2023mar.onnx",
        232589,
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "https://github.com/opencv/opencv_zoo/raw/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    ),
    (
        "bin/models/ggml-large-v3-turbo-q8_0.bin",
        874188075,
        "317eb69c11673c9de1e1f0d459b253999804ec71ac4c23c17ecf5fbe24e259a1",
        "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v3-turbo-q8_0.bin",
    ),
]


def default_workspace() -> Path:
    if os.environ.get("OMNICLIPS_HOME"):
        return Path(os.environ["OMNICLIPS_HOME"])
    if os.name == "nt":
        return Path(os.environ["LOCALAPPDATA"]) / "OmniClips"
    return Path.home() / "Library" / "Application Support" / "OmniClips"


def seed_workspace(home: Path) -> None:
    """Create user-editable files on first run. Never overwrites existing ones."""
    import yaml

    for sub in ("bin/models", "data/raw", "data/work", "data/exports", "data/packs", "assets/branding"):
        (home / sub).mkdir(parents=True, exist_ok=True)
    config = home / "config.yaml"
    if not config.exists():
        cfg = yaml.safe_load((APP_DIR / "config.yaml").read_text(encoding="utf-8"))
        # The bundle ships whisper.cpp only: no torch venvs, and no personal branding files.
        cfg["pipeline"].update(asr_backend="whisper_cpp", enable_demucs=False)
        cfg["binaries"]["whisper_cpp"] = "whisper-cli"  # resolved through PATH
        cfg["assembly"]["branding"] = {
            "assets_dir": "assets/branding",
            "watermark": {"enabled": False},
            "outro": {"enabled": False},
        }
        config.write_text(
            yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
    if not (home / "vocab_overrides.json").exists():
        shutil.copy(APP_DIR / "vocab_overrides.json", home)
    if not (home / "lexicons").exists():
        shutil.copytree(APP_DIR / "lexicons", home / "lexicons")
    if not (home / "packs").exists() and (APP_DIR / "packs").is_dir():
        shutil.copytree(APP_DIR / "packs", home / "packs")


def write_ytdlp_script(home: Path) -> None:
    """(Re)create the yt-dlp command: entrypoint scripts embed an absolute interpreter path."""
    from pip._vendor.distlib.scripts import ScriptMaker

    maker = ScriptMaker(None, str(home / "bin"))
    maker.executable = (
        str(Path(sys.executable).with_name("python.exe")) if os.name == "nt" else sys.executable
    )
    maker.variants = {""}
    maker.set_mode = True
    maker.clobber = True
    maker.make("yt-dlp = yt_dlp:main")


def download(
    url: str, target: Path, size: int, sha256: str, on_progress=lambda fraction: None
) -> None:
    """Download to a .part file and only move it into place once size and hash match."""
    import ssl

    import certifi

    # ponytail: restarts from zero after an interruption, add Range resume if users complain.
    part = target.with_name(target.name + ".part")
    digest, done = hashlib.sha256(), 0
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, timeout=60, context=context) as resp, part.open("wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            on_progress(done / size)
    if done != size or digest.hexdigest() != sha256:
        part.unlink()
        raise ValueError(f"{target.name}: download is incomplete or corrupted")
    part.replace(target)


def ensure_models(home: Path, on_status) -> None:
    for rel, size, sha256, url in MODELS:
        target = home / rel
        if not target.exists():
            label = f"Downloading {target.name}"
            on_status(label, 0.0)
            download(url, target, size, sha256, lambda f, label=label: on_status(label, f))


def detect_gpu() -> str | None:
    """Ask the bundled whisper-cli which GPU its loadable backends picked up."""
    proc = subprocess.run(
        ["whisper-cli", "--help"], capture_output=True, text=True, errors="replace", timeout=60
    )
    return parse_gpu(proc.stdout + proc.stderr)


def parse_gpu(output: str) -> str | None:
    vulkan = re.search(r"ggml_vulkan: 0 = (.+?) \(", output)
    if vulkan:
        return f"{vulkan[1]} (Vulkan)"
    return "Apple GPU (Metal)" if sys.platform == "darwin" else None


def api(port: int, path: str, method: str = "GET"):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method)
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.load(resp)


def is_omniclips(port: int) -> bool:
    try:
        return "opencut" in api(port, "/api/health")
    except (OSError, ValueError):
        return False


def pick_port() -> int:
    for port in (PORT, 0):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return sock.getsockname()[1]
            except OSError:
                continue
    raise OSError("No free local port")


def prepare(home: Path) -> None:
    """Point this process (and every child) at the workspace and bundled binaries."""
    seed_workspace(home)
    os.chdir(home)
    os.environ["PATH"] = os.pathsep.join(
        [str(BIN_DIR), str(home / "bin"), os.environ.get("PATH", "")]
    )
    sys.path.insert(0, str(APP_DIR))
    write_ytdlp_script(home)


def main() -> int:
    home = default_workspace()
    home.mkdir(parents=True, exist_ok=True)
    if is_omniclips(PORT):  # second launch: focus the running instance
        webbrowser.open(f"http://127.0.0.1:{PORT}")
        return 0

    # No console under pythonw / Finder: log to a file instead.
    sys.stdout = sys.stderr = (home / "omniclips.log").open("w", encoding="utf-8", buffering=1)
    if os.name == "nt":  # keep ffmpeg / whisper-cli from flashing console windows
        subprocess.Popen.__init__ = functools.partialmethod(
            subprocess.Popen.__init__, creationflags=subprocess.CREATE_NO_WINDOW
        )

    import tkinter as tk
    from tkinter import messagebox, ttk

    state = {"text": "Starting…", "fraction": None, "ready": False}
    port = pick_port()
    url = f"http://127.0.0.1:{port}"

    def on_status(text: str, fraction: float | None = None) -> None:
        state.update(text=text, fraction=fraction)

    def serve() -> None:
        import logging

        import uvicorn

        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
        from web.bridge import create_app

        uvicorn.run(create_app(), host="127.0.0.1", port=port)

    def work() -> None:
        try:
            prepare(home)
            threading.Thread(target=serve, daemon=True).start()
            deadline = time.monotonic() + 120
            while not is_omniclips(port):
                if time.monotonic() > deadline:
                    raise TimeoutError("the local server did not start")
                time.sleep(0.5)
            state["ready"] = True
            gpu = detect_gpu()
            ensure_models(home, on_status)
            on_status(f"Ready. Speech engine: {gpu or 'CPU'}")
            webbrowser.open(url)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            on_status(
                f"Setup failed: {exc}\nReopen OmniClips to retry. Log: {home / 'omniclips.log'}"
            )

    root = tk.Tk()
    root.title("OmniClips Studio")
    root.resizable(False, False)
    frame = ttk.Frame(root, padding=20)
    frame.grid()
    label = ttk.Label(frame, width=60, wraplength=420)
    label.grid(columnspan=2, sticky="w")
    bar = ttk.Progressbar(frame, length=420, maximum=1.0)
    bar.grid(columnspan=2, pady=12)
    studio = ttk.Button(
        frame, text="Open studio", command=lambda: webbrowser.open(url), state="disabled"
    )
    studio.grid(row=2, column=0, sticky="w")
    ttk.Label(frame, text="Closing this window stops OmniClips.").grid(row=2, column=1, sticky="e")

    def refresh() -> None:
        fraction = state["fraction"]
        percent = "" if fraction is None else f" ({fraction:.0%})"
        label["text"] = state["text"] + percent
        bar["value"] = fraction or 0.0
        studio["state"] = "normal" if state["ready"] else "disabled"
        root.after(200, refresh)

    def on_close() -> None:
        try:
            if api(port, "/api/tasks/overview")["active_task_count"] and not messagebox.askokcancel(
                "OmniClips Studio", "A job is still running. Stop it and quit?"
            ):
                return
            api(port, "/api/tasks/kill-all", "POST")
        except (OSError, ValueError):
            pass  # server never came up, nothing to stop
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    if sys.platform == "darwin":
        root.createcommand("::tk::mac::Quit", on_close)
    refresh()
    threading.Thread(target=work, daemon=True).start()
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
