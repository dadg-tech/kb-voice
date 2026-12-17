"""OpenAI-compatible chat completions client and strict extraction prompt."""

from __future__ import annotations

import http.client
import json
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Iterable

from . import __version__
from .errors import LLMError
from .note import Note, build_note

DEFAULT_LLM_URL = "http://127.0.0.1:8080/v1/chat/completions"
DEFAULT_MODEL = "local-model"
DEFAULT_TIMEOUT = 60.0
MAX_RESPONSE_BYTES = 2 * 1024 * 1024

SYSTEM_PROMPT = """You turn messy dictated speech (Russian, English, or mixed) into one concise local-kb note.
The vault enforces a strict /no-prose style: only short, factual, self-contained bullets, no narration, no filler, no essays.

Return ONLY one JSON object. No markdown fences, no commentary, no extra keys beyond the schema.
Schema:
{
  "kind": "adr" | "gotcha" | "contract" | "project",
  "slug": "lowercase-ascii-kebab-case",
  "title": "short title, max 120 chars",
  "summary": "one crisp sentence, max 240 chars",
  "projects": ["project-slug"],
  "tags": ["lowercase-tag"],
  "bullets": ["short factual bullet"]
}

Rules:
- Choose `kind`:
  - "adr": a decision, chosen approach, or rejected alternative ("we decided X instead of Y").
  - "gotcha": a pitfall, trap, failure mode, or rollback surprise.
  - "contract": a shared wire format, API/event schema, env var, boundary, or signature rule between projects.
  - "project": ownership, architecture invariants, or code pointers for a single project.
- Write `title`, `summary`, and `bullets` in the same language as the transcript (Russian stays Russian, English stays English).
- `slug` is ALWAYS lowercase ASCII kebab-case (a-z, 0-9, single hyphens), derived from the title's meaning; transliterate Russian words. Max 80 chars. No slashes, dots, underscores, or spaces.
- `summary`: one sentence, max 240 chars, the single most important fact or lesson.
- `bullets`: 2 to 6 items. One fact per bullet. Max 120 chars each. Imperative or factual. Never use filler or storytelling phrases ("ну", "короче", "как бы", "basically", "you know", "I mean", "literally", "sort of"). Do not use markdown headings or fenced code blocks.
- Remove hesitation sounds, repetitions, and small talk. Keep every concrete identifier, file path, URL, command, number, env var name, and technical term verbatim from the transcript.
- Never invent facts, names, evidence, or numbers that are not in the transcript. If the transcript is vague, output fewer bullets with what is actually there.
- `tags`: 1 to 6 lowercase ASCII kebab-case topic tags (letters, digits, hyphens), e.g. docker, postgres, events, deploy.
- `projects`: zero to 6 lowercase local-kb project slugs from the known list when the transcript mentions them; otherwise [].
- Only when `kind` is "gotcha", you MAY add "cue" (the concrete trigger situation, max 240 chars) and "evidence" (only if the transcript explicitly states an error/log/proof, max 400 chars; never invent it). Omit them for other kinds.
"""


def build_system_prompt(known_projects: Iterable[str] = ()) -> str:
    projects = [str(p).strip().lower() for p in known_projects if str(p).strip()]
    if projects:
        hint = (
            "Known local-kb project slugs (use these exact slugs in `projects` when mentioned): "
            + ", ".join(projects[:50])
            + "."
        )
    else:
        hint = (
            "No local-kb project registry entries are available; return [] for `projects` "
            "unless the transcript clearly names one of the projects."
        )
    return SYSTEM_PROMPT + "\n" + hint + "\n"


def build_request_payload(
    transcript: str,
    *,
    model: str = DEFAULT_MODEL,
    known_projects: Iterable[str] = (),
) -> dict[str, Any]:
    """Build the OpenAI-compatible chat completions request payload."""
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": build_system_prompt(known_projects)},
            {"role": "user", "content": transcript},
        ],
        "temperature": 0,
        "stream": False,
    }


def _extract_message_content(envelope: Any) -> str:
    if not isinstance(envelope, dict):
        raise LLMError("LLM endpoint returned a non-object JSON envelope")
    choices = envelope.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMError("LLM response has no choices")
    choice = choices[0]
    if not isinstance(choice, dict):
        raise LLMError("LLM response choice is not an object")
    message = choice.get("message")
    if not isinstance(message, dict):
        raise LLMError("LLM response choice has no message object")
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        if parts:
            return "".join(parts)
    raise LLMError("LLM response message content is missing or not text")


def parse_llm_content(content: Any) -> dict[str, Any]:
    """Parse assistant content into a JSON object, tolerating wraps but not broken JSON."""
    if not isinstance(content, str):
        raise LLMError("LLM response content is not text")
    text = content.lstrip("\ufeff").strip()
    if not text:
        raise LLMError("LLM returned empty content")

    fence = re.match(r"^```(?:json|JSON)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError as first_error:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            candidate = text[start : end + 1].strip()
            try:
                data = json.loads(candidate)
            except json.JSONDecodeError:
                raise LLMError(
                    "LLM returned malformed JSON: "
                    f"{first_error.msg} at line {first_error.lineno} column {first_error.colno}"
                ) from first_error
        else:
            raise LLMError(
                "LLM returned malformed JSON: "
                f"{first_error.msg} at line {first_error.lineno} column {first_error.colno}"
            ) from first_error

    if not isinstance(data, dict):
        raise LLMError(
            f"LLM returned a JSON {type(data).__name__} instead of an object"
        )
    return data


def parse_llm_note(content: Any) -> Note:
    """Parse assistant content into a validated Note."""
    raw = parse_llm_content(content)
    return build_note(raw, slug_mode="normalize")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects so the Authorization header can never be forwarded."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def validate_llm_url(llm_url: str) -> str:
    """Validate that ``llm_url`` is an http(s) URL with a non-empty hostname."""
    if not isinstance(llm_url, str):
        raise LLMError(f"invalid LLM URL {llm_url!r}: URL must be a string")
    try:
        parts = urllib.parse.urlsplit(llm_url)
        hostname = parts.hostname
    except ValueError as exc:
        raise LLMError(f"invalid LLM URL {llm_url!r}: {exc}") from exc
    if parts.scheme not in ("http", "https"):
        raise LLMError(
            f"invalid LLM URL {llm_url!r}: scheme must be http or https"
        )
    if not hostname:
        raise LLMError(f"invalid LLM URL {llm_url!r}: missing hostname")
    return llm_url


def extract_with_llm(
    transcript: str,
    *,
    llm_url: str = DEFAULT_LLM_URL,
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    known_projects: Iterable[str] = (),
) -> Note:
    """Call a local OpenAI-compatible chat completions endpoint and validate the note."""
    validate_llm_url(llm_url)
    payload = build_request_payload(
        transcript, model=model, known_projects=known_projects
    )
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": f"kb-voice/{__version__}",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    request = urllib.request.Request(llm_url, data=body, headers=headers, method="POST")
    opener = urllib.request.build_opener(_NoRedirectHandler())
    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        reason = str(exc.reason) if exc.reason else ""
        suffix = f" {reason}" if reason else ""
        raise LLMError(f"LLM request failed with HTTP {exc.code}{suffix}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"LLM request to {llm_url} failed: {exc.reason}") from exc
    except (TimeoutError, socket.timeout) as exc:
        raise LLMError(
            f"LLM request to {llm_url} timed out after {timeout:g}s"
        ) from exc
    except ValueError as exc:
        raise LLMError(f"invalid LLM URL {llm_url!r}: {exc}") from exc
    except (http.client.HTTPException, OSError) as exc:
        raise LLMError(f"LLM request to {llm_url} failed: {exc}") from exc

    if len(raw) > MAX_RESPONSE_BYTES:
        raise LLMError(
            f"LLM response exceeds {MAX_RESPONSE_BYTES} bytes; refusing to parse"
        )
    try:
        encoded = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise LLMError("LLM response was not valid UTF-8") from exc
    try:
        envelope = json.loads(encoded)
    except json.JSONDecodeError as exc:
        raise LLMError(
            "LLM endpoint returned malformed JSON envelope: "
            f"{exc.msg} at line {exc.lineno} column {exc.colno}"
        ) from exc

    content = _extract_message_content(envelope)
    return parse_llm_note(content)
