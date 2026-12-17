"""kb-voice: turn local voice dictation into concise /no-prose local-kb notes."""

from .errors import (
    InputError,
    KBVoiceError,
    LLMError,
    NoteValidationError,
    OverwriteError,
    SyncError,
)

__version__ = "0.1.0"

__all__ = [
    "InputError",
    "KBVoiceError",
    "LLMError",
    "NoteValidationError",
    "OverwriteError",
    "SyncError",
    "__version__",
]
