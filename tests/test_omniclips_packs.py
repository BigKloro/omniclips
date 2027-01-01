"""Unit, security, API, and CLI tests for Shareable OmniClips Packs."""

from __future__ import annotations

import io
import json
import stat
import zipfile
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from orchestrator import load_config
from orchestrator import main as cli_main
from post.packs import (
    MAX_PACK_ARCHIVE_BYTES,
    MAX_PACK_EXTRACTED_BYTES,
    PackManager,
    PackTooLargeError,
    build_pack_ass_template,
    parse_ass_style_overrides,
    parse_pack_bytes,
    serialize_pack_json,
    serialize_pack_zip,
)
from schemas import AppConfig, CaptionStyleConfig, OmniClipsPack, PackLexicon, PackMetadata
from web.bridge import create_app


def _make_workspace(tmp_path: Path) -> tuple[AppConfig, Path]:
    data_dir = tmp_path / "data"
    work_dir = tmp_path / "work"
    exports_dir = tmp_path / "exports"
    lex_dir = tmp_path / "lexicons"
    fonts_dir = tmp_path / "local_fonts"
    for d in (data_dir, work_dir, exports_dir, lex_dir, fonts_dir):
        d.mkdir(parents=True, exist_ok=True)

    vocab_path = tmp_path / "vocab_overrides.json"
    vocab_path.write_text(json.dumps({"existing key": "Existing Val", "gta six": "GTA VI"}), encoding="utf-8")
    (lex_dir / "existing_lex.json").write_text(
        json.dumps({"name": "existing_lex", "language": "en", "patterns": ["boom"], "regex": []}),
        encoding="utf-8",
    )

    cfg = load_config(Path("config.yaml"))
    cfg.paths.data_dir = data_dir
    cfg.paths.work_dir = work_dir
    cfg.paths.exports_dir = exports_dir
    cfg.audio.vocab_overrides_path = vocab_path
    cfg.supercut.lexicon_dir = lex_dir
    cfg.scoreboard.csv_path = str(data_dir / "scoreboard.csv")
    cfg.assembly.captions.fonts_dir = fonts_dir
    cfg.assembly.captions.multilang.glossary_path = str(tmp_path / "local_glossary.json")
    cfg.packs.packs_dir = data_dir / "packs"
    cfg.packs.builtin_dir = Path("packs").resolve()

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")), encoding="utf-8")
    return cfg, cfg_path


def test_builtin_packs_load_and_validate(tmp_path: Path) -> None:
    cfg, cfg_path = _make_workspace(tmp_path)
    mgr = PackManager(cfg, config_path=cfg_path)
    packs = mgr.list_packs()
    ids = {p["pack_id"] for p in packs}
    assert "gaming_hype_pack" in ids
    assert "podcast_story_pack" in ids
    for pid in ("gaming_hype_pack", "podcast_story_pack"):
        pack, is_builtin = mgr.load_pack(pid)
        assert is_builtin is True
        assert pack.captions is not None and pack.captions.ass_template
        assert pack.captions.style.fonts_dir is None
        assert pack.captions.style.multilang.glossary_path is None
        assert pack.lexicons and len(pack.lexicons) >= 1
        assert pack.publish is not None and pack.publish.rules is not None


def test_export_ass_roundtrip_and_zip_json_codec(tmp_path: Path) -> None:
    cfg, cfg_path = _make_workspace(tmp_path)
    cfg.assembly.captions.font_name = "Impact"
    cfg.assembly.captions.font_size = 82.0
    cfg.assembly.captions.active_word_color = "#00FFAA"
    cfg.assembly.captions.uppercase = True

    mgr = PackManager(cfg, config_path=cfg_path)
    pack = mgr.build_pack_from_workspace(
        pack_id="creator_test_pack",
        name="Creator Test Pack",
        author="@tester",
        description="Test export bundle",
        tags=["test", "shorts"],
    )
    assert pack.captions is not None
    assert pack.captions.style.fonts_dir is None
    assert pack.captions.style.multilang.glossary_path is None
    assert pack.captions.ass_template is not None

    parsed_style = parse_ass_style_overrides(pack.captions.ass_template, base_style=CaptionStyleConfig())
    assert parsed_style.font_name == "Impact"
    assert parsed_style.font_size == 82.0
    assert parsed_style.active_word_color == "#00FFAA"
    assert parsed_style.fonts_dir is None

    # JSON round-trip
    json_bytes = serialize_pack_json(pack)
    reparsed_json = parse_pack_bytes(json_bytes, filename="creator_test_pack.ocpack.json")
    assert reparsed_json.metadata.pack_id == "creator_test_pack"
    assert reparsed_json.vocab_overrides == {"existing key": "Existing Val", "gta six": "GTA VI"}

    # ZIP round-trip
    zip_bytes = serialize_pack_zip(pack)
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert {"pack.json", "styles/captions.ass", "vocab_overrides.json", "publish_rules.json"} <= names
        assert "lexicons/existing_lex.json" in names
    reparsed_zip = parse_pack_bytes(zip_bytes, filename="creator_test_pack.ocpack.zip")
    assert reparsed_zip.metadata.name == "Creator Test Pack"
    assert reparsed_zip.lexicons and reparsed_zip.lexicons[0].name == "existing_lex"


def test_ass_template_standalone() -> None:
    cap = CaptionStyleConfig(font_name="Arial Black", font_size=74.0, active_word_color="#FF5500")
    ass_text = build_pack_ass_template(cap)
    assert "PlayResX: 1080" in ass_text
    assert "PlayResY: 1920" in ass_text
    assert "Style: Default," in ass_text
    assert "Style: HookTitle," in ass_text


def test_security_guards_zip_bomb_traversal_symlink_and_redos(tmp_path: Path) -> None:
    # 1. Path traversal inside ZIP
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../evil.json", "{}")
    with pytest.raises(ValueError, match="traversal"):
        parse_pack_bytes(buf.getvalue(), filename="evil.zip")

    # 2. Absolute path inside ZIP
    buf_abs = io.BytesIO()
    with zipfile.ZipFile(buf_abs, "w") as zf:
        zf.writestr("/etc/passwd", "root")
    with pytest.raises(ValueError, match="Absolute"):
        parse_pack_bytes(buf_abs.getvalue(), filename="abs.zip")

    # 3. Symlink entry inside ZIP
    buf_sym = io.BytesIO()
    with zipfile.ZipFile(buf_sym, "w") as zf:
        info = zipfile.ZipInfo("lexicons/link.json")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")
    with pytest.raises(ValueError, match="Symlink"):
        parse_pack_bytes(buf_sym.getvalue(), filename="sym.zip")

    # 4. Decompression bomb exceeding MAX_PACK_EXTRACTED_BYTES
    buf_bomb = io.BytesIO()
    with zipfile.ZipFile(buf_bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("pack.json", " " * (MAX_PACK_EXTRACTED_BYTES + 1024))
    with pytest.raises(PackTooLargeError):
        parse_pack_bytes(buf_bomb.getvalue(), filename="bomb.zip")

    # 5. ReDoS regex rejected
    bad_pack = OmniClipsPack(
        metadata=PackMetadata(pack_id="bad_redos", name="Bad ReDoS"),
        lexicons=[PackLexicon(name="bad_lex", regex=["(a+)+$"])],
    )
    with pytest.raises(ValueError, match="Unsafe"):
        serialize_pack_json(bad_pack)


def test_apply_pack_merge_vs_replace_preserves_host_paths(tmp_path: Path) -> None:
    cfg, cfg_path = _make_workspace(tmp_path)
    original_fonts = cfg.assembly.captions.fonts_dir
    original_glossary = cfg.assembly.captions.multilang.glossary_path

    mgr = PackManager(cfg, config_path=cfg_path)
    gaming, _ = mgr.load_pack("gaming_hype_pack")

    # Merge mode keeps existing vocab entries and existing lexicons
    res_merge = mgr.apply_pack(gaming, mode="merge", persist_config=True)
    assert res_merge["config_persisted"] is True
    assert cfg.assembly.captions.fonts_dir == original_fonts
    assert cfg.assembly.captions.multilang.glossary_path == original_glossary
    assert cfg.assembly.captions.uppercase is True

    merged_vocab = json.loads(cfg.audio.vocab_overrides_path.read_text(encoding="utf-8"))
    assert merged_vocab["existing key"] == "Existing Val"
    assert merged_vocab["gta six"] == "GTA 6"
    assert (cfg.supercut.lexicon_dir / "existing_lex.json").is_file()
    assert (cfg.supercut.lexicon_dir / "gaming_hype_pack.json").is_file()

    # Replace mode clears existing vocab entries and existing lexicons
    podcast, _ = mgr.load_pack("podcast_story_pack")
    mgr.apply_pack(podcast, mode="replace", persist_config=True)
    assert cfg.assembly.captions.fonts_dir == original_fonts
    assert cfg.assembly.captions.multilang.glossary_path == original_glossary
    replaced_vocab = json.loads(cfg.audio.vocab_overrides_path.read_text(encoding="utf-8"))
    assert "existing key" not in replaced_vocab
    assert replaced_vocab["you tube"] == "YouTube"
    assert not (cfg.supercut.lexicon_dir / "existing_lex.json").is_file()
    assert (cfg.supercut.lexicon_dir / "podcast_story_beats.json").is_file()

    # Built-in pack cannot be deleted
    with pytest.raises(PermissionError):
        mgr.delete_pack("gaming_hype_pack")


def test_packs_api_routes_auth_signed_download_and_cli(tmp_path: Path, capsys) -> None:
    cfg, cfg_path = _make_workspace(tmp_path)
    token = "test-secret-pack-token"
    app = create_app(cfg, config_path=cfg_path, api_token=token)
    client = TestClient(app)
    auth_hdr = {"Authorization": f"Bearer {token}"}

    # Unauthenticated blocked
    assert client.get("/api/packs").status_code == 401

    # Config API blocks packs_dir / builtin_dir
    assert (
        client.patch("/api/config", headers=auth_hdr, json={"packs": {"packs_dir": "/tmp/x"}}).status_code == 403
    )
    assert (
        client.patch("/api/config", headers=auth_hdr, json={"packs": {"builtin_dir": "/tmp/x"}}).status_code == 403
    )

    # List packs includes signed download URLs that work without Authorization header
    r_list = client.get("/api/packs", headers=auth_hdr)
    assert r_list.status_code == 200
    items = r_list.json()["packs"]
    gaming_item = next(item for item in items if item["pack_id"] == "gaming_hype_pack")
    r_dl_zip = client.get(gaming_item["download_zip_url"])
    assert r_dl_zip.status_code == 200
    assert r_dl_zip.headers["x-content-type-options"] == "nosniff"
    assert r_dl_zip.content[:2] == b"PK"

    r_dl_json = client.get(gaming_item["download_json_url"])
    assert r_dl_json.status_code == 200
    assert r_dl_json.json()["metadata"]["pack_id"] == "gaming_hype_pack"

    # Built-in delete returns 403
    assert client.delete("/api/packs/gaming_hype_pack", headers=auth_hdr).status_code == 403

    # Export workspace pack, inspect, import, apply, delete
    r_exp = client.post(
        "/api/packs/export",
        headers=auth_hdr,
        json={"name": "My Studio Pack", "pack_id": "my_studio_pack", "author": "@me"},
    )
    assert r_exp.status_code == 200
    assert client.get("/api/packs/my_studio_pack", headers=auth_hdr).status_code == 200

    # Oversized import returns 413
    r_big = client.post(
        "/api/packs/import?filename=big.zip",
        headers={**auth_hdr, "Content-Type": "application/octet-stream"},
        content=b"0" * (MAX_PACK_ARCHIVE_BYTES + 10),
    )
    assert r_big.status_code == 413

    # Valid import succeeds
    custom_zip = serialize_pack_zip(
        OmniClipsPack(
            metadata=PackMetadata(pack_id="imported_pack", name="Imported Pack"),
            vocab_overrides={"hi there": "Hello there"},
        )
    )
    r_imp = client.post(
        "/api/packs/import?filename=imported_pack.ocpack.zip",
        headers={**auth_hdr, "Content-Type": "application/octet-stream"},
        content=custom_zip,
    )
    assert r_imp.status_code == 200
    assert r_imp.json()["pack_id"] == "imported_pack"

    r_app = client.post(
        "/api/packs/imported_pack/apply",
        headers=auth_hdr,
        json={"mode": "merge", "persist_config": True},
    )
    assert r_app.status_code == 200
    assert r_app.json()["applied_components"] == ["vocab"]

    # Delete user pack succeeds
    assert client.delete("/api/packs/imported_pack", headers=auth_hdr).status_code == 200

    # CLI pack commands
    assert cli_main(["--config", str(cfg_path), "pack", "list"]) == 0
    assert "gaming_hype_pack" in capsys.readouterr().out
    assert cli_main(["--config", str(cfg_path), "pack", "inspect", "podcast_story_pack"]) == 0
    assert "Podcast & Story Pack" in capsys.readouterr().out

    export_file = tmp_path / "exported_cli.ocpack.zip"
    assert (
        cli_main(
            [
                "--config",
                str(cfg_path),
                "pack",
                "export",
                "--id",
                "cli_pack",
                "--name",
                "CLI Pack",
                "--output",
                str(export_file),
            ]
        )
        == 0
    )
    assert export_file.is_file()
    assert cli_main(["--config", str(cfg_path), "pack", "delete", "cli_pack"]) == 0

    # Ephemeral --pack dry-run does not modify workspace vocab_overrides.json
    vocab_before = cfg.audio.vocab_overrides_path.read_text(encoding="utf-8")
    dummy_video = tmp_path / "sample.mp4"
    dummy_video.write_bytes(b"fake")
    assert (
        cli_main(
            [
                "--config",
                str(cfg_path),
                "--local",
                str(dummy_video),
                "--pack",
                "gaming_hype_pack",
                "--dry-run",
            ]
        )
        == 0
    )
    assert cfg.audio.vocab_overrides_path.read_text(encoding="utf-8") == vocab_before
