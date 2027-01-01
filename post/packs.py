"""Shareable OmniClips Packs: bundle, validate, share, and apply workspace presets."""

from __future__ import annotations

import io
import json
import logging
import re
import stat
import sys
import zipfile
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import pysubs2
import yaml

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from schemas import (
    AppConfig,
    CaptionStyleConfig,
    OmniClipsPack,
    PackApplyMode,
    PackCaptionBundle,
    PackLexicon,
    PackMetadata,
    PackPublishBundle,
    PublishConfig,
    _atomic_write_text,
)

logger = logging.getLogger("omniclips.post.packs")

MAX_PACK_ARCHIVE_BYTES = 10 * 1024 * 1024
MAX_PACK_EXTRACTED_BYTES = 20 * 1024 * 1024
MAX_PACK_ZIP_ENTRIES = 100
MAX_PACK_VOCAB_ENTRIES = 5000
MAX_PACK_LEXICONS = 30
MAX_LEXICON_PATTERNS = 200
MAX_LEXICON_REGEX = 100
MAX_ASS_TEMPLATE_BYTES = 512 * 1024

_PACK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_LEXICON_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_HEX_COLOR_RE = re.compile(r"^#?([0-9A-Fa-f]{6})$")
_REDOS_NESTED_QUANTIFIER_RE = re.compile(r"\([^)]*[+*][^)]*\)\s*[+*{]")
_REDOS_REPEATED_QUANTIFIER_RE = re.compile(r"([+*?])\1+")
_REDOS_LARGE_BRACE_RE = re.compile(r"\{\s*(\d+)(?:\s*,\s*(\d*))?\s*\}")
_ZIP_READ_CHUNK_BYTES = 64 * 1024
_ALL_COMPONENTS: tuple[str, ...] = ("captions", "vocab", "lexicons", "publish")


class PackTooLargeError(ValueError):
    """Raised when an imported pack archive or decompressed payload exceeds safety caps."""


def validate_pack_id(raw_id: str) -> str:
    """Validate and normalize a pack identifier slug."""
    cleaned = str(raw_id or "").strip().lower()
    if not _PACK_ID_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid pack_id '{raw_id}'. Use 1-64 lowercase letters, digits, hyphens, or underscores."
        )
    return cleaned


def slugify_pack_id(raw: str) -> str:
    """Convert an arbitrary display name into a valid pack_id slug."""
    slug = re.sub(r"[^a-z0-9_-]+", "-", str(raw or "").strip().lower()).strip("-_")
    if not slug:
        return "custom-pack"
    return slug[:64].rstrip("-_") or "custom-pack"


def _has_redos_pattern(pattern: str) -> bool:
    """Heuristically reject catastrophic backtracking (ReDoS) regex patterns."""
    if len(pattern) > 200:
        return True
    if _REDOS_NESTED_QUANTIFIER_RE.search(pattern) or _REDOS_REPEATED_QUANTIFIER_RE.search(pattern):
        return True
    for match in _REDOS_LARGE_BRACE_RE.finditer(pattern):
        lo = int(match.group(1))
        hi = int(match.group(2)) if match.group(2) else lo
        if lo > 50 or hi > 50:
            return True
    return False


def _parse_hex_rgb(hex_color: str | None) -> tuple[int, int, int] | None:
    if not hex_color:
        return None
    match = _HEX_COLOR_RE.match(hex_color.strip())
    if match is None:
        return None
    raw = match.group(1)
    return int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)


def _normalize_yaml_paths(value: Any) -> Any:
    """Convert Path values into forward-slash strings before YAML serialization."""
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {k: _normalize_yaml_paths(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize_yaml_paths(v) for v in value]
    return value


def _pack_components(pack: OmniClipsPack) -> list[str]:
    present: list[str] = []
    if pack.captions is not None:
        present.append("captions")
    if pack.vocab_overrides is not None:
        present.append("vocab")
    if pack.lexicons is not None:
        present.append("lexicons")
    if pack.publish is not None:
        present.append("publish")
    return present


def validate_pack(pack: OmniClipsPack) -> OmniClipsPack:
    """Enforce size, schema, ReDoS, and path-safety limits across all pack sections."""
    validate_pack_id(pack.metadata.pack_id)

    if pack.captions is not None:
        pack.captions.style.fonts_dir = None
        pack.captions.style.multilang.glossary_path = None
        if pack.captions.ass_template is not None:
            ass_bytes = len(pack.captions.ass_template.encode("utf-8"))
            if ass_bytes > MAX_ASS_TEMPLATE_BYTES:
                raise PackTooLargeError(
                    f"ASS template ({ass_bytes} bytes) exceeds limit ({MAX_ASS_TEMPLATE_BYTES} bytes)."
                )

    if pack.vocab_overrides is not None:
        if len(pack.vocab_overrides) > MAX_PACK_VOCAB_ENTRIES:
            raise ValueError(
                f"vocab_overrides has {len(pack.vocab_overrides)} entries (max {MAX_PACK_VOCAB_ENTRIES})."
            )
        cleaned_vocab: dict[str, str] = {}
        for raw_k, raw_v in pack.vocab_overrides.items():
            k = str(raw_k).strip()
            v = str(raw_v).strip()
            if k and v:
                cleaned_vocab[k] = v
        pack.vocab_overrides = cleaned_vocab

    if pack.lexicons is not None:
        if len(pack.lexicons) > MAX_PACK_LEXICONS:
            raise ValueError(f"Pack defines {len(pack.lexicons)} lexicons (max {MAX_PACK_LEXICONS}).")
        seen_names: set[str] = set()
        for lex in pack.lexicons:
            if not _LEXICON_NAME_RE.fullmatch(lex.name):
                raise ValueError(f"Invalid lexicon name '{lex.name}'.")
            key = lex.name.lower()
            if key in seen_names:
                raise ValueError(f"Duplicate lexicon name '{lex.name}' in pack.")
            seen_names.add(key)
            if len(lex.patterns) > MAX_LEXICON_PATTERNS:
                raise ValueError(
                    f"Lexicon '{lex.name}' exceeds max patterns ({MAX_LEXICON_PATTERNS})."
                )
            if len(lex.regex) > MAX_LEXICON_REGEX:
                raise ValueError(
                    f"Lexicon '{lex.name}' exceeds max regex rules ({MAX_LEXICON_REGEX})."
                )
            for rx in lex.regex:
                if _has_redos_pattern(rx):
                    raise ValueError(
                        f"Unsafe or overly complex regex rejected in lexicon '{lex.name}': '{rx[:64]}'"
                    )
                try:
                    re.compile(rx, flags=re.IGNORECASE | re.UNICODE)
                except re.error as exc:
                    raise ValueError(
                        f"Invalid regex '{rx}' in lexicon '{lex.name}': {exc}"
                    ) from exc

    return pack


def build_pack_ass_template(cap_cfg: CaptionStyleConfig) -> str:
    """Emit a portable 1080x1920 `.ass` caption style template with Default and HookTitle styles."""
    subs = pysubs2.SSAFile()
    subs.info["PlayResX"] = "1080"
    subs.info["PlayResY"] = "1920"
    subs.info["ScaledBorderAndShadow"] = "yes"
    subs.info["Title"] = "OmniClips Pack Caption Template"

    active_rgb = _parse_hex_rgb(cap_cfg.active_word_color) or (255, 224, 51)
    subs.styles["Default"] = pysubs2.SSAStyle(
        fontname=cap_cfg.font_name,
        fontsize=cap_cfg.font_size,
        primarycolor=pysubs2.Color(255, 255, 255, 0),
        secondarycolor=pysubs2.Color(*active_rgb, 0),
        outlinecolor=pysubs2.Color(0, 0, 0, 0),
        backcolor=pysubs2.Color(0, 0, 0, 128),
        bold=True,
        outline=cap_cfg.outline,
        shadow=cap_cfg.shadow,
        alignment=pysubs2.Alignment.BOTTOM_CENTER,
        marginl=cap_cfg.fullscreen_margin_l,
        marginr=cap_cfg.fullscreen_margin_r,
        marginv=cap_cfg.fullscreen_margin_v,
    )

    hook_cfg = cap_cfg.hook_overlay
    hook_font = hook_cfg.font_name or cap_cfg.font_name
    if hook_cfg.box_style == "pill":
        subs.styles["HookTitle"] = pysubs2.SSAStyle(
            fontname=hook_font,
            fontsize=hook_cfg.font_size,
            primarycolor=pysubs2.Color(255, 255, 255, 0),
            outlinecolor=pysubs2.Color(15, 15, 20, 32),
            backcolor=pysubs2.Color(0, 0, 0, 96),
            bold=True,
            borderstyle=3,
            outline=14.0,
            shadow=0.0,
            alignment=pysubs2.Alignment.TOP_CENTER,
            marginl=80,
            marginr=80,
            marginv=hook_cfg.fullscreen_margin_v,
        )
    else:
        subs.styles["HookTitle"] = pysubs2.SSAStyle(
            fontname=hook_font,
            fontsize=hook_cfg.font_size,
            primarycolor=pysubs2.Color(255, 255, 255, 0),
            outlinecolor=pysubs2.Color(0, 0, 0, 0),
            backcolor=pysubs2.Color(0, 0, 0, 128),
            bold=True,
            borderstyle=1,
            outline=max(8.0, cap_cfg.outline),
            shadow=max(4.0, cap_cfg.shadow),
            alignment=pysubs2.Alignment.TOP_CENTER,
            marginl=80,
            marginr=80,
            marginv=hook_cfg.fullscreen_margin_v,
        )

    sample_text = "Sample OmniClips caption"
    if cap_cfg.uppercase:
        sample_text = sample_text.upper()
    subs.append(
        pysubs2.SSAEvent(
            start=0,
            end=2500,
            style="Default",
            text=sample_text,
            layer=0,
        )
    )
    return subs.to_string("ass")


def parse_ass_style_overrides(
    ass_text: str,
    base_style: CaptionStyleConfig | None = None,
) -> CaptionStyleConfig:
    """Extract caption and hook style attributes from an `.ass` template into `CaptionStyleConfig`."""
    style = base_style.model_copy(deep=True) if base_style is not None else CaptionStyleConfig()
    style.fonts_dir = None
    style.multilang.glossary_path = None
    subs = pysubs2.SSAFile.from_string(ass_text, format_="ass")

    default_st = subs.styles.get("Default")
    if default_st is not None:
        if default_st.fontname:
            style.font_name = str(default_st.fontname)
        if default_st.fontsize and float(default_st.fontsize) > 8.0:
            style.font_size = float(default_st.fontsize)
        style.outline = max(0.0, float(default_st.outline))
        style.shadow = max(0.0, float(default_st.shadow))
        if default_st.marginl >= 0:
            style.fullscreen_margin_l = int(default_st.marginl)
        if default_st.marginr >= 0:
            style.fullscreen_margin_r = int(default_st.marginr)
        if default_st.marginv >= 0:
            style.fullscreen_margin_v = int(default_st.marginv)
        sec_col = default_st.secondarycolor
        if sec_col is not None and not (sec_col.r == 255 and sec_col.g == 0 and sec_col.b == 0):
            style.active_word_color = f"#{sec_col.r:02X}{sec_col.g:02X}{sec_col.b:02X}"

    hook_st = subs.styles.get("HookTitle")
    if hook_st is not None:
        if hook_st.fontname:
            style.hook_overlay.font_name = str(hook_st.fontname)
        if hook_st.fontsize and float(hook_st.fontsize) > 8.0:
            style.hook_overlay.font_size = float(hook_st.fontsize)
        style.hook_overlay.box_style = "pill" if int(hook_st.borderstyle) == 3 else "outline"
        if hook_st.marginv >= 0:
            style.hook_overlay.fullscreen_margin_v = int(hook_st.marginv)

    return style


def serialize_pack_json(pack: OmniClipsPack) -> bytes:
    """Serialize a validated OmniClips Pack to UTF-8 JSON bytes."""
    validate_pack(pack)
    return pack.model_dump_json(indent=2).encode("utf-8")


def serialize_pack_zip(pack: OmniClipsPack) -> bytes:
    """Serialize a validated OmniClips Pack as a portable `.ocpack.zip` archive in memory."""
    validate_pack(pack)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("pack.json", pack.model_dump_json(indent=2))
        if pack.captions is not None:
            ass_text = pack.captions.ass_template or build_pack_ass_template(pack.captions.style)
            zf.writestr("styles/captions.ass", ass_text)
        if pack.vocab_overrides is not None:
            zf.writestr(
                "vocab_overrides.json",
                json.dumps(pack.vocab_overrides, indent=2, ensure_ascii=False),
            )
        if pack.lexicons is not None:
            for lex in pack.lexicons:
                zf.writestr(
                    f"lexicons/{lex.name}.json",
                    json.dumps(lex.model_dump(mode="json"), indent=2, ensure_ascii=False),
                )
        if pack.publish is not None:
            zf.writestr("publish_rules.json", pack.publish.model_dump_json(indent=2))
    return buf.getvalue()


def _validate_zip_member_name(raw_name: str) -> str:
    if not raw_name or "\x00" in raw_name or "\\" in raw_name:
        raise ValueError(f"Unsafe archive entry path: '{raw_name}'")
    if raw_name.startswith("/") or (len(raw_name) >= 2 and raw_name[1] == ":"):
        raise ValueError(f"Absolute archive entry path rejected: '{raw_name}'")
    posix = PurePosixPath(raw_name)
    if posix.is_absolute() or any(part == ".." for part in posix.parts):
        raise ValueError(f"Path traversal archive entry rejected: '{raw_name}'")
    return str(posix)


def parse_pack_bytes(data: bytes, *, filename: str = "pack.zip") -> OmniClipsPack:
    """Safely parse and validate an OmniClips Pack from JSON or ZIP bytes purely in memory."""
    if len(data) > MAX_PACK_ARCHIVE_BYTES:
        raise PackTooLargeError(
            f"Pack archive ({len(data)} bytes) exceeds max allowed size ({MAX_PACK_ARCHIVE_BYTES} bytes)."
        )
    if not data:
        raise ValueError("Pack payload is empty.")

    lower_name = filename.lower()
    is_zip = data[:2] == b"PK" or lower_name.endswith(".zip")
    if is_zip:
        try:
            zf_ctx = zipfile.ZipFile(io.BytesIO(data), mode="r")
        except zipfile.BadZipFile as exc:
            raise ValueError(f"Invalid pack ZIP archive: {exc}") from exc

        with zf_ctx as zf:
            infos = zf.infolist()
            if len(infos) > MAX_PACK_ZIP_ENTRIES:
                raise PackTooLargeError(
                    f"Pack archive has {len(infos)} entries (max {MAX_PACK_ZIP_ENTRIES})."
                )
            entries: dict[str, bytes] = {}
            total_extracted = 0
            for info in infos:
                mode = (info.external_attr >> 16) & 0o170000
                if mode == stat.S_IFLNK:
                    raise ValueError(f"Symlink entry rejected inside pack archive: '{info.filename}'")
                norm_name = _validate_zip_member_name(info.filename)
                if info.is_dir():
                    continue
                if info.file_size > MAX_PACK_EXTRACTED_BYTES:
                    raise PackTooLargeError(
                        f"Archive entry '{norm_name}' exceeds decompressed byte cap ({MAX_PACK_EXTRACTED_BYTES})."
                    )
                chunks: list[bytes] = []
                with zf.open(info, mode="r") as member_fh:
                    while True:
                        chunk = member_fh.read(_ZIP_READ_CHUNK_BYTES)
                        if not chunk:
                            break
                        total_extracted += len(chunk)
                        if total_extracted > MAX_PACK_EXTRACTED_BYTES:
                            raise PackTooLargeError(
                                f"Pack decompressed payload exceeds limit ({MAX_PACK_EXTRACTED_BYTES} bytes)."
                            )
                        chunks.append(chunk)
                entries[norm_name] = b"".join(chunks)

        if "pack.json" in entries:
            pack = OmniClipsPack.model_validate_json(entries["pack.json"].decode("utf-8-sig"))
        else:
            stem = Path(filename).name
            for suf in (".ocpack.zip", ".ocpack.json", ".zip", ".json"):
                if stem.lower().endswith(suf):
                    stem = stem[: -len(suf)]
                    break
            pack_id = slugify_pack_id(stem)
            pack = OmniClipsPack(
                metadata=PackMetadata(pack_id=pack_id, name=stem.replace("_", " ").replace("-", " ").title() or pack_id)
            )

        if "styles/captions.ass" in entries and pack.captions is None:
            ass_text = entries["styles/captions.ass"].decode("utf-8-sig")
            pack.captions = PackCaptionBundle(
                style=parse_ass_style_overrides(ass_text),
                ass_template=ass_text,
            )
        elif "styles/captions.ass" in entries and pack.captions is not None and not pack.captions.ass_template:
            pack.captions.ass_template = entries["styles/captions.ass"].decode("utf-8-sig")

        if "vocab_overrides.json" in entries and pack.vocab_overrides is None:
            raw_vocab = json.loads(entries["vocab_overrides.json"].decode("utf-8-sig"))
            if not isinstance(raw_vocab, dict):
                raise ValueError("vocab_overrides.json inside pack must be a JSON object.")
            pack.vocab_overrides = {str(k): str(v) for k, v in raw_vocab.items()}

        if pack.lexicons is None:
            lex_list: list[PackLexicon] = []
            for entry_name, raw_bytes in sorted(entries.items()):
                if entry_name.startswith("lexicons/") and entry_name.endswith(".json"):
                    raw_lex = json.loads(raw_bytes.decode("utf-8-sig"))
                    if isinstance(raw_lex, dict):
                        lex_list.append(PackLexicon.model_validate(raw_lex))
            if lex_list:
                pack.lexicons = lex_list

        if "publish_rules.json" in entries and pack.publish is None:
            raw_pub = json.loads(entries["publish_rules.json"].decode("utf-8-sig"))
            if isinstance(raw_pub, dict):
                pack.publish = PackPublishBundle.model_validate(raw_pub)

        return validate_pack(pack)

    try:
        raw_text = data.decode("utf-8-sig")
        pack = OmniClipsPack.model_validate_json(raw_text)
    except Exception as exc:
        raise ValueError(f"Invalid OmniClips Pack JSON: {exc}") from exc
    return validate_pack(pack)


def _resolve_packs_dir(config: AppConfig) -> Path:
    raw = Path(config.packs.packs_dir)
    if raw.is_absolute():
        return raw
    if raw.parts == ("data", "packs"):
        return config.paths.data_dir / "packs"
    return raw


class PackManager:
    """Manages listing, loading, exporting, validating, deleting, and applying OmniClips Packs."""

    def __init__(self, config: AppConfig, *, config_path: Path | None = None) -> None:
        self.config = config
        self.config_path = config_path
        self.packs_dir = _resolve_packs_dir(config)
        self.builtin_dir = Path(config.packs.builtin_dir)
        if not self.builtin_dir.is_dir() and self.builtin_dir == Path("./packs"):
            bundled = Path(__file__).resolve().parent.parent / "packs"
            if bundled.is_dir():
                self.builtin_dir = bundled

    def _iter_pack_files(self, directory: Path) -> list[Path]:
        if not directory.is_dir():
            return []
        files: list[Path] = []
        for pattern in ("*.ocpack.json", "*.json"):
            for cand in sorted(directory.glob(pattern)):
                if cand.is_file() and cand not in files:
                    files.append(cand)
        return files

    def _summarize(self, pack: OmniClipsPack, *, builtin: bool, path: Path) -> dict[str, Any]:
        return {
            **pack.metadata.model_dump(mode="json"),
            "schema_version": pack.schema_version,
            "builtin": builtin,
            "components": _pack_components(pack),
            "vocab_count": len(pack.vocab_overrides or {}),
            "lexicon_count": len(pack.lexicons or []),
            "has_ass_template": bool(pack.captions and pack.captions.ass_template),
            "path": path.as_posix(),
        }

    def list_packs(self) -> list[dict[str, Any]]:
        """List installed user packs and built-in packs sorted by name (user overrides built-in)."""
        by_id: dict[str, dict[str, Any]] = {}
        for path in self._iter_pack_files(self.builtin_dir):
            try:
                pack = validate_pack(OmniClipsPack.load(path))
                by_id[pack.metadata.pack_id] = self._summarize(pack, builtin=True, path=path)
            except Exception as exc:
                logger.warning("[Packs] Skipping invalid built-in pack '%s': %s", path, exc)
        for path in self._iter_pack_files(self.packs_dir):
            try:
                pack = validate_pack(OmniClipsPack.load(path))
                by_id[pack.metadata.pack_id] = self._summarize(pack, builtin=False, path=path)
            except Exception as exc:
                logger.warning("[Packs] Skipping invalid user pack '%s': %s", path, exc)
        return sorted(by_id.values(), key=lambda item: (item["builtin"], item["name"].lower()))

    def load_pack(self, pack_id_or_path: str | Path) -> tuple[OmniClipsPack, bool]:
        """Load a pack from an explicit file path or by `pack_id` (user dir takes precedence)."""
        candidate = Path(pack_id_or_path)
        if candidate.is_file():
            return parse_pack_bytes(candidate.read_bytes(), filename=candidate.name), False

        safe_id = validate_pack_id(str(pack_id_or_path))
        for directory, is_builtin in ((self.packs_dir, False), (self.builtin_dir, True)):
            for suffix in (".ocpack.json", ".json"):
                direct = directory / f"{safe_id}{suffix}"
                if direct.is_file():
                    return validate_pack(OmniClipsPack.load(direct)), is_builtin
            for path in self._iter_pack_files(directory):
                try:
                    pack = validate_pack(OmniClipsPack.load(path))
                except Exception:
                    continue
                if pack.metadata.pack_id == safe_id:
                    return pack, is_builtin
        raise FileNotFoundError(f"OmniClips Pack '{pack_id_or_path}' not found.")

    def build_pack_from_workspace(
        self,
        *,
        pack_id: str,
        name: str,
        version: str = "1.0.0",
        author: str = "",
        description: str = "",
        tags: Sequence[str] = (),
        include_captions: bool = True,
        include_vocab: bool = True,
        include_lexicons: bool = True,
        include_publish: bool = True,
        lexicon_names: Sequence[str] | None = None,
    ) -> OmniClipsPack:
        """Assemble a portable OmniClips Pack from the active workspace configuration and files."""
        meta = PackMetadata(
            pack_id=validate_pack_id(pack_id),
            name=name.strip() or pack_id,
            version=version.strip() or "1.0.0",
            author=author.strip(),
            description=description.strip(),
            tags=list(tags),
            created_at=datetime.now(timezone.utc),
        )

        captions_bundle: PackCaptionBundle | None = None
        if include_captions:
            style_copy = self.config.assembly.captions.model_copy(deep=True)
            style_copy.fonts_dir = None
            style_copy.multilang.glossary_path = None
            captions_bundle = PackCaptionBundle(
                style=style_copy,
                ass_template=build_pack_ass_template(style_copy),
            )

        vocab_bundle: dict[str, str] | None = None
        if include_vocab:
            vocab_path = self.config.audio.vocab_overrides_path
            if vocab_path.is_file():
                raw_vocab = json.loads(vocab_path.read_text(encoding="utf-8-sig"))
                if isinstance(raw_vocab, dict):
                    vocab_bundle = {
                        str(k).strip(): str(v).strip()
                        for k, v in raw_vocab.items()
                        if str(k).strip() and str(v).strip()
                    }
            else:
                vocab_bundle = {}

        lexicons_bundle: list[PackLexicon] | None = None
        if include_lexicons:
            lex_dir = self.config.supercut.lexicon_dir
            allowed_names = {n.strip().lower() for n in lexicon_names} if lexicon_names else None
            loaded_lex: list[PackLexicon] = []
            if lex_dir.is_dir():
                for cand in sorted(lex_dir.glob("*.json")):
                    if not cand.is_file():
                        continue
                    try:
                        raw_lex = json.loads(cand.read_text(encoding="utf-8-sig"))
                        if not isinstance(raw_lex, dict):
                            continue
                        lex_obj = PackLexicon.model_validate(
                            {
                                "name": raw_lex.get("name") or cand.stem,
                                "language": raw_lex.get("language") or "auto",
                                "patterns": list(raw_lex.get("patterns") or []),
                                "regex": list(raw_lex.get("regex") or []),
                            }
                        )
                    except Exception as exc:
                        logger.warning("[Packs] Skipping invalid lexicon '%s': %s", cand, exc)
                        continue
                    if allowed_names is None or lex_obj.name.lower() in allowed_names:
                        loaded_lex.append(lex_obj)
            lexicons_bundle = loaded_lex

        publish_bundle: PackPublishBundle | None = None
        if include_publish:
            pub = self.config.publish
            publish_bundle = PackPublishBundle(
                enabled=pub.enabled,
                min_publish_score=pub.min_publish_score,
                tier_a_score=pub.tier_a_score,
                max_dead_air_ratio=pub.max_dead_air_ratio,
                skip_render_below_min_score=pub.skip_render_below_min_score,
                rules=pub.rules.model_copy(deep=True),
            )

        pack = OmniClipsPack(
            metadata=meta,
            captions=captions_bundle,
            vocab_overrides=vocab_bundle,
            lexicons=lexicons_bundle,
            publish=publish_bundle,
        )
        return validate_pack(pack)

    def save_pack(self, pack: OmniClipsPack) -> Path:
        """Persist a validated user pack to `packs_dir/{pack_id}.ocpack.json`."""
        validate_pack(pack)
        self.packs_dir.mkdir(parents=True, exist_ok=True)
        target = self.packs_dir / f"{pack.metadata.pack_id}.ocpack.json"
        pack.save(target)
        return target

    def delete_pack(self, pack_id: str) -> None:
        """Delete a user-installed pack; raises `PermissionError` for built-in-only packs."""
        safe_id = validate_pack_id(pack_id)
        for suffix in (".ocpack.json", ".json"):
            user_path = self.packs_dir / f"{safe_id}{suffix}"
            if user_path.is_file():
                user_path.unlink()
                return
        for path in self._iter_pack_files(self.packs_dir):
            try:
                pack = OmniClipsPack.load(path)
            except Exception:
                continue
            if pack.metadata.pack_id == safe_id:
                path.unlink()
                return

        for path in self._iter_pack_files(self.builtin_dir):
            try:
                pack = OmniClipsPack.load(path)
            except Exception:
                continue
            if pack.metadata.pack_id == safe_id:
                raise PermissionError(f"Built-in pack '{safe_id}' cannot be deleted.")
        raise FileNotFoundError(f"OmniClips Pack '{safe_id}' not found.")

    def _apply_caption_bundle(self, target_cfg: AppConfig, bundle: PackCaptionBundle) -> None:
        preserved_fonts_dir = target_cfg.assembly.captions.fonts_dir
        preserved_glossary = target_cfg.assembly.captions.multilang.glossary_path
        new_style = bundle.style.model_copy(deep=True)
        new_style.fonts_dir = preserved_fonts_dir
        new_style.multilang.glossary_path = preserved_glossary
        target_cfg.assembly.captions = new_style

    def _apply_publish_bundle(self, target_cfg: AppConfig, bundle: PackPublishBundle) -> None:
        pub_dict = target_cfg.publish.model_dump(mode="python")
        for key in (
            "enabled",
            "min_publish_score",
            "tier_a_score",
            "max_dead_air_ratio",
            "skip_render_below_min_score",
        ):
            val = getattr(bundle, key)
            if val is not None:
                pub_dict[key] = val
        if bundle.rules is not None:
            pub_dict["rules"] = bundle.rules.model_dump(mode="python")
        target_cfg.publish = PublishConfig.model_validate(pub_dict)

    def apply_pack(
        self,
        pack: OmniClipsPack,
        *,
        mode: PackApplyMode = "merge",
        components: Sequence[str] | None = None,
        persist_config: bool = True,
    ) -> dict[str, Any]:
        """Apply selected pack components to the active workspace config and files."""
        validate_pack(pack)
        selected = (
            {c.strip().lower() for c in components if c.strip()}
            if components is not None
            else set(_pack_components(pack))
        )
        unknown = selected - set(_ALL_COMPONENTS)
        if unknown:
            raise ValueError(f"Unknown pack component(s): {', '.join(sorted(unknown))}")

        candidate_cfg = self.config.model_copy(deep=True)
        applied: list[str] = []

        if "captions" in selected and pack.captions is not None:
            self._apply_caption_bundle(candidate_cfg, pack.captions)
            applied.append("captions")

        if "publish" in selected and pack.publish is not None:
            self._apply_publish_bundle(candidate_cfg, pack.publish)
            applied.append("publish")

        validated_cfg = AppConfig.model_validate(candidate_cfg.model_dump(mode="python"))

        vocab_count = 0
        if "vocab" in selected and pack.vocab_overrides is not None:
            vocab_path = validated_cfg.audio.vocab_overrides_path
            existing_vocab: dict[str, str] = {}
            if mode == "merge" and vocab_path.is_file():
                try:
                    raw = json.loads(vocab_path.read_text(encoding="utf-8-sig"))
                    if isinstance(raw, dict):
                        existing_vocab = {str(k): str(v) for k, v in raw.items()}
                except (OSError, ValueError):
                    existing_vocab = {}
            merged_vocab = dict(existing_vocab) if mode == "merge" else {}
            existing_lower = {k.strip().lower(): k for k in merged_vocab}
            for k, v in pack.vocab_overrides.items():
                low = k.strip().lower()
                if low in existing_lower and existing_lower[low] != k:
                    merged_vocab.pop(existing_lower[low], None)
                merged_vocab[k] = v
                existing_lower[low] = k
            vocab_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(vocab_path, json.dumps(merged_vocab, indent=2, ensure_ascii=False))
            vocab_count = len(merged_vocab)
            applied.append("vocab")

        lexicons_written: list[str] = []
        if "lexicons" in selected and pack.lexicons is not None:
            lex_dir = validated_cfg.supercut.lexicon_dir
            lex_dir.mkdir(parents=True, exist_ok=True)
            if mode == "replace":
                for existing_file in lex_dir.glob("*.json"):
                    if existing_file.is_file():
                        existing_file.unlink(missing_ok=True)
            for lex in pack.lexicons:
                target = lex_dir / f"{lex.name}.json"
                _atomic_write_text(target, json.dumps(lex.model_dump(mode="json"), indent=2, ensure_ascii=False))
                lexicons_written.append(lex.name)
            applied.append("lexicons")

        persisted = False
        if persist_config and self.config_path is not None and self.config_path.is_file():
            yaml_payload = yaml.safe_dump(
                _normalize_yaml_paths(validated_cfg.model_dump(mode="json")),
                sort_keys=False,
            )
            _atomic_write_text(self.config_path, yaml_payload)
            persisted = True

        for field_name in AppConfig.model_fields:
            setattr(self.config, field_name, getattr(validated_cfg, field_name))

        return {
            "pack_id": pack.metadata.pack_id,
            "mode": mode,
            "applied_components": applied,
            "vocab_count": vocab_count,
            "lexicons_written": lexicons_written,
            "config_persisted": persisted,
        }

    def apply_pack_ephemeral(self, pack: OmniClipsPack, *, work_dir: Path) -> AppConfig:
        """Apply a pack non-destructively to a deep-copied AppConfig for a single CLI run."""
        validate_pack(pack)
        temp_cfg = self.config.model_copy(deep=True)
        override_root = work_dir / "_pack_override" / pack.metadata.pack_id

        if pack.captions is not None:
            self._apply_caption_bundle(temp_cfg, pack.captions)
        if pack.publish is not None:
            self._apply_publish_bundle(temp_cfg, pack.publish)

        if pack.vocab_overrides is not None:
            override_root.mkdir(parents=True, exist_ok=True)
            merged_vocab: dict[str, str] = {}
            base_vocab_path = self.config.audio.vocab_overrides_path
            if base_vocab_path.is_file():
                try:
                    raw = json.loads(base_vocab_path.read_text(encoding="utf-8-sig"))
                    if isinstance(raw, dict):
                        merged_vocab = {str(k): str(v) for k, v in raw.items()}
                except (OSError, ValueError):
                    merged_vocab = {}
            merged_vocab.update(pack.vocab_overrides)
            temp_vocab = override_root / "vocab_overrides.json"
            _atomic_write_text(temp_vocab, json.dumps(merged_vocab, indent=2, ensure_ascii=False))
            temp_cfg.audio.vocab_overrides_path = temp_vocab

        if pack.lexicons is not None:
            temp_lex_dir = override_root / "lexicons"
            temp_lex_dir.mkdir(parents=True, exist_ok=True)
            base_lex_dir = self.config.supercut.lexicon_dir
            if base_lex_dir.is_dir():
                for existing in base_lex_dir.glob("*.json"):
                    if existing.is_file():
                        (temp_lex_dir / existing.name).write_bytes(existing.read_bytes())
            for lex in pack.lexicons:
                _atomic_write_text(
                    temp_lex_dir / f"{lex.name}.json",
                    json.dumps(lex.model_dump(mode="json"), indent=2, ensure_ascii=False),
                )
            temp_cfg.supercut.lexicon_dir = temp_lex_dir

        return AppConfig.model_validate(temp_cfg.model_dump(mode="python"))
