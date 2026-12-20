"""Stage 2 audio cleanup, ASR transcription, and speaker diarization package."""

from typing import Any

__all__ = [
    "AudioSubprocessError",
    "DEFAULT_INITIAL_PROMPT_MAX_CHARS",
    "Diarizer",
    "SpeakerTurn",
    "StemCleanResult",
    "StemCleaner",
    "Transcriber",
    "assign_speakers_to_transcript",
    "extract_pcm_wav",
    "normalize_whisper_cpp",
    "normalize_whisper_stable",
    "resolve_executable_path",
    "truncate_initial_prompt",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AudioSubprocessError": ("audio.stem_cleaner", "AudioSubprocessError"),
    "StemCleanResult": ("audio.stem_cleaner", "StemCleanResult"),
    "StemCleaner": ("audio.stem_cleaner", "StemCleaner"),
    "extract_pcm_wav": ("audio.stem_cleaner", "extract_pcm_wav"),
    "resolve_executable_path": ("audio.stem_cleaner", "resolve_executable_path"),
    "DEFAULT_INITIAL_PROMPT_MAX_CHARS": ("audio.transcriber", "DEFAULT_INITIAL_PROMPT_MAX_CHARS"),
    "Transcriber": ("audio.transcriber", "Transcriber"),
    "normalize_whisper_cpp": ("audio.transcriber", "normalize_whisper_cpp"),
    "normalize_whisper_stable": ("audio.transcriber", "normalize_whisper_stable"),
    "truncate_initial_prompt": ("audio.transcriber", "truncate_initial_prompt"),
    "Diarizer": ("audio.diarizer", "Diarizer"),
    "SpeakerTurn": ("audio.diarizer", "SpeakerTurn"),
    "assign_speakers_to_transcript": ("audio.diarizer", "assign_speakers_to_transcript"),
}


def __getattr__(name: str) -> Any:
    """Resolve Stage 2 exports lazily to prevent eager cross-module imports."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = __import__(module_name, fromlist=[attr_name])
    return getattr(module, attr_name)
