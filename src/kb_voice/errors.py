"""Exception hierarchy for kb-voice."""


class KBVoiceError(Exception):
    """Base class for all expected, user-facing kb-voice errors."""


class InputError(KBVoiceError):
    """The transcript could not be read from the selected source."""


class LLMError(KBVoiceError):
    """The local OpenAI-compatible LLM endpoint failed or returned bad data."""


class NoteValidationError(KBVoiceError):
    """The extracted note violates the local-kb schema or /no-prose rules."""


class OverwriteError(KBVoiceError):
    """A note already exists and --force was not passed."""


class SyncError(KBVoiceError):
    """The optional `kb sync` invocation failed."""
