"""Start the packaged app with a bare PATH and turn a short speech sample into a clip.

python installer/smoke_test.py <speech.wav> <ffmpeg> <launch command...>
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8770"


def api(path: str, body: dict | None = None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def wait_for(label: str, check, timeout: float):
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        try:
            if result := check():
                print(f"{label}: {time.monotonic() - start:.0f}s", flush=True)
                return result
        except OSError:
            pass
        time.sleep(1)
    raise TimeoutError(label)


def main() -> None:
    wav, ffmpeg, *command = sys.argv[1:]
    home = Path(tempfile.mkdtemp(prefix="omniclips smoke "))
    (home / "data" / "raw").mkdir(parents=True)
    subprocess.run(
        [ffmpeg, "-v", "error", "-f", "lavfi", "-i", "testsrc=s=1280x720:r=30", "-i", wav,
         "-shortest", "-c:v", "libx264", "-c:a", "aac", str(home / "data/raw/speech.mp4")],
        check=True,
    )  # fmt: skip
    env = {**os.environ, "OMNICLIPS_HOME": str(home)}
    env["PATH"] = r"C:\Windows\System32;C:\Windows" if os.name == "nt" else "/usr/bin:/bin"
    app = subprocess.Popen(command, env=env)

    def stop_app() -> None:
        if os.name == "nt":  # also stops whisper-cli / ffmpeg children
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(app.pid)], capture_output=True)
        app.kill()

    try:
        wait_for("server", lambda: api("/api/health"), 120)
        wait_for("models", lambda: all(api("/api/system/status")["models"].values()), 400)
        tools = api("/api/system/status")["binaries"]
        missing = [t for t in ("ffmpeg", "ffprobe", "yt_dlp", "whisper_cpp") if not tools[t]]
        assert not missing, f"not found by the app: {missing}"
        job = {"local_source": "speech.mp4", "crop_mode": "blurred_bg", "max_clips": 1,
               "min_duration_sec": 3, "max_duration_sec": 15}  # fmt: skip
        task_id = api("/api/jobs/run", job)["task_id"]

        def finished():
            task = api(f"/api/tasks/{task_id}")
            return task if task["status"] not in ("queued", "running") else None

        task = wait_for("job", finished, 600)
        assert task["status"] == "completed", task
        transcript = json.loads((home / "data/work/speech/transcript.json").read_text("utf-8"))
        text = " ".join(seg["text"] for seg in transcript["segments"])
        print("transcript:", text)
        assert "country" in text.lower()
        assert list((home / "data/work/speech/clips").glob("*.mp4")), "no clip rendered"
        assert app.poll() is None, "the app window exited"
    except TimeoutError:
        stop_app()
        print("Timing whisper-cli on its own:", flush=True)
        models = home / "bin" / "models"
        cli = [str(Path(ffmpeg).with_name("whisper-cli")), "-m", str(models / "ggml-large-v3-turbo-q8_0.bin"),
               "--vad", "-vm", str(models / "ggml-silero-v5.1.2.bin"), "-f", wav]  # fmt: skip
        subprocess.run(cli, timeout=300)
        raise
    finally:
        stop_app()
        log = home / "omniclips.log"
        if log.exists():
            lines = log.read_text("utf-8", errors="replace").splitlines()
            print("\n".join(line for line in lines if '"GET /' not in line)[-6000:])


if __name__ == "__main__":
    main()
