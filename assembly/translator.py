"""RFC-004 opt-in, timestamp-preserving multi-language caption and hook title translator."""

from __future__ import annotations

import json
import logging
import re
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from pydantic import BaseModel

from assembly.captions import _escape_ass_word, wrap_hook_title_lines
from schemas import AppConfig, LlmConfig
from vision.llm_client import LlmClient, build_hardened_system_instruction, wrap_untrusted_data

logger = logging.getLogger("omniclips.assembly.translator")

_LEADING_TAGS_RE = re.compile(r"^((?:(?<!\\)\{[^}]*\})+)")
_ASS_TAG_BLOCK_RE = re.compile(r"(?<!\\)\{[^}]*\}")
_ASS_LINEBREAK_RE = re.compile(r"(?<!\\)\\[Nn]")
_ACTIVE_WORD_SPAN_RE = re.compile(
    r"((?<!\\)\{[^}]*\\fscy\d+[^}]*\})(.*?)((?<!\\)\{[^}]*\\fscy100[^}]*\})"
)


class _GeminiTranslationResponse(BaseModel):
    translations: list[str]


class BaseCaptionTranslator(ABC):
    """Interface for batch subtitle/hook translation backends."""

    @abstractmethod
    def translate_batch(self, texts: list[str], target_lang: str) -> list[str]:
        """Translate each string in `texts` into `target_lang`, returning equal length list."""


def _load_glossary_mapping(glossary_path: Path | str | None) -> dict[str, Any]:
    if not glossary_path:
        return {}
    path = Path(glossary_path)
    if not path.is_file():
        logger.warning("[Translator] Glossary file not found '%s'; using passthrough fallback.", path)
        return {}
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError(f"Glossary file '{path}' must contain a JSON object.")
    return raw


class LocalGlossaryTranslator(BaseCaptionTranslator):
    """Deterministic $0 offline translator backed by an optional JSON phrase/term glossary."""

    def __init__(
        self,
        *,
        glossary: dict[str, Any] | None = None,
        glossary_path: Path | str | None = None,
    ) -> None:
        loaded = _load_glossary_mapping(glossary_path)
        self.glossary: dict[str, Any] = dict(loaded)
        if glossary:
            self.glossary.update(glossary)

    def _resolve_lang_map(self, target_lang: str) -> dict[str, str]:
        if not self.glossary:
            return {}
        norm_lang = target_lang.strip().lower()
        for key, val in self.glossary.items():
            if key.strip().lower() == norm_lang and isinstance(val, dict):
                return {str(k).strip(): str(v).strip() for k, v in val.items() if str(k).strip()}
        if all(isinstance(v, str) for v in self.glossary.values()):
            return {str(k).strip(): str(v).strip() for k, v in self.glossary.items() if str(k).strip()}
        return {}

    def _translate_one(self, text: str, lang_map: dict[str, str]) -> str:
        cleaned = " ".join(text.split())
        if not cleaned or not lang_map:
            return text

        exact_lookup = {k.lower(): v for k, v in lang_map.items()}
        if cleaned.lower() in exact_lookup:
            return exact_lookup[cleaned.lower()]

        patterns: list[str] = []
        replacements: dict[str, str] = {}
        for src_phrase in sorted(lang_map.keys(), key=len, reverse=True):
            dst_phrase = lang_map[src_phrase]
            tokens = src_phrase.split()
            if not tokens:
                continue
            key_norm = " ".join(tokens).lower()
            replacements[key_norm] = dst_phrase
            patterns.append(r"(?<!\w)" + r"\s+".join(re.escape(tok) for tok in tokens) + r"(?!\w)")
        if not patterns:
            return cleaned
        combined = re.compile("|".join(patterns), flags=re.IGNORECASE)
        return combined.sub(lambda m: replacements.get(" ".join(m.group(0).split()).lower(), m.group(0)), cleaned)

    def translate_batch(self, texts: list[str], target_lang: str) -> list[str]:
        if not texts:
            return []
        lang_map = self._resolve_lang_map(target_lang)
        return [self._translate_one(item, lang_map) for item in texts]


class GeminiCaptionTranslator(BaseCaptionTranslator):
    """Opt-in LLM batch JSON caption translator backed by unified `LlmClient` with fallback."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key_env: str | None = None,
        fallback: BaseCaptionTranslator | None = None,
        client: Any = None,
        config: AppConfig | None = None,
        llm_client: LlmClient | None = None,
    ) -> None:
        self.fallback = fallback or LocalGlossaryTranslator()
        self._client = client
        if llm_client is not None:
            self.llm_client = llm_client
        elif config is not None:
            self.llm_client = LlmClient(config, model_override=model, client=client)
        else:
            llm_cfg = LlmConfig(
                model=model or "gemini-3.8-flash",
                api_key_env=api_key_env or "GEMINI_API_KEY",
            )
            self.llm_client = LlmClient(llm_cfg, client=client)
        chain = self.llm_client.resolve_model_chain()
        self.model = model or (chain[0] if chain else "gemini-3.8-flash")
        self.api_key_env = api_key_env or self.llm_client.llm_config.api_key_env

    def translate_batch(self, texts: list[str], target_lang: str) -> list[str]:
        if not texts:
            return []

        if not self.llm_client.is_available():
            logger.warning(
                "[Translator] %s not set (or LLM endpoint missing); falling back to local glossary/original text.",
                self.api_key_env,
            )
            return self.fallback.translate_batch(texts, target_lang)

        safe_lang = re.sub(r"[^A-Za-z0-9_-]", "", str(target_lang or ""))[:16] or "en"
        wrapped_inputs = wrap_untrusted_data(
            "untrusted_captions",
            json.dumps(texts, ensure_ascii=False),
        )
        prompt = (
            f"Translate each short video caption or hook title into language code '{safe_lang}'. "
            "Keep translations punchy and concise for vertical 9:16 subtitles. "
            "Return JSON matching {\"translations\": [...]} with the exact same number of items in the same order.\n"
            f"Inputs JSON:\n{wrapped_inputs}"
        )

        try:
            resp = self.llm_client.generate_json(
                prompt,
                _GeminiTranslationResponse,
                system_instruction=build_hardened_system_instruction(
                    "You are a concise subtitle translator returning strict JSON matching {\"translations\": [...]}."
                ),
                temperature=0.1,
            )
            translations = list(resp.translations)
            if len(translations) != len(texts):
                raise ValueError(
                    f"Translation count mismatch: expected {len(texts)}, got {len(translations)}"
                )
            return [
                t.strip() if isinstance(t, str) and t.strip() else orig
                for t, orig in zip(translations, texts)
            ]
        except Exception as exc:
            logger.warning(
                "[Translator] LLM translation failed (%s); falling back cleanly.",
                exc,
            )
            return self.fallback.translate_batch(texts, target_lang)


def build_caption_translator(config: AppConfig) -> BaseCaptionTranslator:
    """Construct the configured caption translator (defaults to $0 `LocalGlossaryTranslator`)."""
    ml_cfg = config.assembly.captions.multilang
    local = LocalGlossaryTranslator(glossary_path=ml_cfg.glossary_path)
    if ml_cfg.backend == "gemini":
        return GeminiCaptionTranslator(
            config=config,
            llm_client=LlmClient(config),
            fallback=local,
        )
    return local


def _strip_ass_to_plain(raw: str) -> str:
    no_tags = _ASS_TAG_BLOCK_RE.sub("", raw)
    no_breaks = _ASS_LINEBREAK_RE.sub(" ", no_tags)
    unescaped = no_breaks.replace(r"\{", "{").replace(r"\}", "}").replace(r"\\", "\\")
    return " ".join(unescaped.split())


def translate_ass_file(
    source_ass_path: Path,
    target_lang: str,
    translator: BaseCaptionTranslator,
    output_ass_path: Path,
    *,
    hook_max_chars_per_line: int = 22,
    hook_max_lines: int = 2,
) -> Path:
    """Translate finalized `.ass` dialogue chunks & `HookTitle` preserving exact timings and styles."""
    import pysubs2

    subs = pysubs2.load(str(source_ass_path), encoding="utf-8")

    plans: list[tuple[str, dict[str, Any]]] = []
    unique_texts: list[str] = []
    seen_texts: set[str] = set()

    def _register(plain: str) -> None:
        if plain and plain not in seen_texts:
            seen_texts.add(plain)
            unique_texts.append(plain)

    for ev in subs.events:
        if ev.style == "HookTitle":
            lead_m = _LEADING_TAGS_RE.match(ev.text)
            leading_tags = lead_m.group(1) if lead_m else ""
            body_raw = ev.text[len(leading_tags) :]
            plain = _strip_ass_to_plain(body_raw)
            _register(plain)
            plans.append(("hook", {"leading_tags": leading_tags, "plain": plain}))
            continue

        aw_m = _ACTIVE_WORD_SPAN_RE.search(ev.text)
        if aw_m is not None:
            prefix_words = _strip_ass_to_plain(ev.text[: aw_m.start()]).split()
            active_words = _strip_ass_to_plain(aw_m.group(2)).split()
            suffix_words = _strip_ass_to_plain(ev.text[aw_m.end() :]).split()
            orig_words = prefix_words + active_words + suffix_words
            plain = " ".join(orig_words)
            _register(plain)
            plans.append(
                (
                    "active_word",
                    {
                        "plain": plain,
                        "active_idx": len(prefix_words),
                        "orig_len": len(orig_words),
                        "active_tag": aw_m.group(1),
                        "reset_tag": aw_m.group(3),
                    },
                )
            )
            continue

        lead_m = _LEADING_TAGS_RE.match(ev.text)
        leading_tags = lead_m.group(1) if lead_m else ""
        plain = _strip_ass_to_plain(ev.text[len(leading_tags) :])
        _register(plain)
        plans.append(("plain", {"leading_tags": leading_tags, "plain": plain}))

    translation_map: dict[str, str] = {}
    if unique_texts:
        translated_list = translator.translate_batch(unique_texts, target_lang)
        if len(translated_list) != len(unique_texts):
            translated_list = list(unique_texts)
        translation_map = {
            src: (dst.strip() if isinstance(dst, str) and dst.strip() else src)
            for src, dst in zip(unique_texts, translated_list)
        }

    for ev, (kind, meta) in zip(subs.events, plans):
        plain = meta["plain"]
        if not plain:
            continue
        translated = translation_map.get(plain, plain)

        if kind == "hook":
            wrapped = wrap_hook_title_lines(
                translated,
                max_chars_per_line=hook_max_chars_per_line,
                max_lines=hook_max_lines,
            )
            if wrapped:
                body = r"\N".join(_escape_ass_word(line) for line in wrapped)
                ev.text = f"{meta['leading_tags']}{body}"
        elif kind == "active_word":
            t_words = translated.split()
            if not t_words:
                continue
            orig_len = max(1, int(meta["orig_len"]))
            active_idx = int(meta["active_idx"])
            if orig_len <= 1 or len(t_words) <= 1:
                target_idx = 0
            else:
                target_idx = min(
                    len(t_words) - 1,
                    int(round(active_idx * (len(t_words) - 1) / (orig_len - 1))),
                )
            parts: list[str] = []
            for idx, tok in enumerate(t_words):
                safe = _escape_ass_word(tok)
                if idx == target_idx:
                    parts.append(f"{meta['active_tag']}{safe}{meta['reset_tag']}")
                else:
                    parts.append(safe)
            ev.text = " ".join(parts)
        else:
            ev.text = f"{meta['leading_tags']}{_escape_ass_word(translated)}"

    output_ass_path.parent.mkdir(parents=True, exist_ok=True)
    subs.save(str(output_ass_path), encoding="utf-8")
    return output_ass_path
