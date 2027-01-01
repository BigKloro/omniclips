"""Checks for the packaged desktop launcher (`installer/launcher.py`)."""

import hashlib
import sys
from pathlib import Path

import pytest

from audio.transcriber import Transcriber
from installer import launcher
from orchestrator import load_config


def test_seed_workspace_is_portable_and_keeps_user_edits(tmp_path):
    launcher.seed_workspace(tmp_path)
    config = tmp_path / "config.yaml"
    cfg = load_config(config)
    assert cfg.resolve_asr_backend() == "whisper_cpp"
    assert cfg.resolve_enable_demucs() is False
    assert cfg.assembly.branding.watermark.enabled is False
    assert cfg.assembly.branding.outro.enabled is False
    assert "\\" not in config.read_text(encoding="utf-8")  # would break paths on macOS
    # Every downloaded model must land where the config looks for it.
    models = {Path(rel) for rel, *_ in launcher.MODELS}
    assert models == {
        cfg.resolve_whisper_cpp_model(),
        cfg.resolve_whisper_cpp_vad_model(),
        cfg.vision.yunet_model_path,
    }
    assert (tmp_path / "data" / "packs").is_dir()
    assert (tmp_path / "packs" / "gaming_hype_pack.ocpack.json").is_file()

    config.write_text("edited: true", encoding="utf-8")
    launcher.seed_workspace(tmp_path)
    assert config.read_text(encoding="utf-8") == "edited: true"


def test_download_rejects_corrupt_file(tmp_path):
    source, target = tmp_path / "source.bin", tmp_path / "model.bin"
    source.write_bytes(b"model")
    good = hashlib.sha256(b"model").hexdigest()
    with pytest.raises(ValueError):
        launcher.download(source.as_uri(), target, 5, "0" * 64)
    assert list(tmp_path.iterdir()) == [source]
    launcher.download(source.as_uri(), target, 5, good)
    assert target.read_bytes() == b"model"


def test_parse_gpu(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    line = "ggml_vulkan: 0 = NVIDIA GeForce RTX 4060 Laptop GPU (NVIDIA) | uma: 0 | fp16: 1"
    assert launcher.parse_gpu(line) == "NVIDIA GeForce RTX 4060 Laptop GPU (Vulkan)"
    assert launcher.parse_gpu("usage: whisper-cli") is None


def test_whisper_threads_never_exceed_cpu_count(tmp_path, monkeypatch):
    launcher.seed_workspace(tmp_path)
    monkeypatch.setattr("os.cpu_count", lambda: 4)
    transcriber = Transcriber(load_config(tmp_path / "config.yaml"))
    cmd = transcriber.build_whisper_cpp_command(Path("in.wav"), Path("out"), threads=6)
    assert cmd[cmd.index("-t") + 1] == "4"
