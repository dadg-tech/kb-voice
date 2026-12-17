"""Deterministic offline structuring of RU/EN dictated transcripts (--no-llm)."""

from __future__ import annotations

import re
import textwrap
from typing import Any, Iterable

from .errors import NoteValidationError
from .note import (
    IDENT_RE,
    MAX_BULLETS,
    MAX_BULLET,
    MAX_CUE,
    MAX_EVIDENCE,
    MAX_SLUG,
    MAX_SUMMARY,
    MAX_TITLE,
    clean_bullet,
    collapse_ws,
    slugify,
    strip_fillers,
    truncate_words,
    unique_in_order,
)

# Keyword sets used to classify the note kind from messy spoken text.
KIND_PATTERNS: dict[str, tuple[str, ...]] = {
    "adr": (
        r"\bрешил[иа]?\b",
        r"\bрешили\b",
        r"\bрешение\b",
        r"\bвыбрал[иа]?\b",
        r"\bвместо\b",
        r"\bпринял[иа]?\b",
        r"\bотказал[иь]сь\b",
        r"\bбудем использовать\b",
        r"\bdecision\b",
        r"\bdecided\b",
        r"\bchose\b",
        r"\bchoose\b",
        r"\binstead of\b",
        r"\badr\b",
        r"\brejected\b",
        r"\bapproach\b",
    ),
    "gotcha": (
        r"\bграбл[ия]\b",
        r"\bграбли\b",
        r"\bподвох\b",
        r"\bловушк\w*",
        r"\bне работает\b",
        r"\bломает\w*",
        r"\bпадает\b",
        r"\bошибк\w*",
        r"\bбаг\b",
        r"\bосторожно\b",
        r"\bвнимание\b",
        r"\bgotcha\b",
        r"\bpitfall\w*\b",
        r"\btrap\b",
        r"\bbreaks?\b",
        r"\bfails?\b",
        r"\bcaveat\b",
        r"\bbeware\b",
        r"\brollback\w*\b",
        r"\bоткат\w*",
    ),
    "contract": (
        r"\bконтракт\w*",
        r"\bcontract\w*",
        r"\bдоговор\w*",
        r"\bэндпоинт\w*",
        r"\bendpoint\w*",
        r"\bсхем[аыу]\b",
        r"\bschema\b",
        r"\bформат\b",
        r"\bpayload\b",
        r"\bwebhook\w*",
        r"\bграниц\w*",
        r"\bboundary\b",
        r"\bобщий\b",
        r"\bобщ\w* между\b",
        r"\bshared\b",
        r"\bмежду\b",
        r"\bbetween\b",
        r"\bsignature\b",
        r"\bhmac\b",
        r"\bпеременн\w*",
        r"\benv\b",
    ),
}

# First matching kind in KINDS wins ties; zero matches defaults to project.
KIND_PRIORITY = ("adr", "gotcha", "contract")

TAG_PATTERNS: tuple[tuple[str, str], ...] = (
    ("architecture", r"\bархитектур\w*\b|\barchitecture\b|\barchitectural\b"),
    ("adr", r"\badr\b"),
    ("events", r"\bevents?\b|\bсобыт\w*\b"),
    ("api", r"(?<![a-z0-9-])api(?![a-z0-9-])|\bапи\b|\bendpoint\w*\b|\bэндпоинт\w*\b"),
    ("contract", r"\bcontract\b|\bконтракт\w*\b"),
    (
        "security",
        r"\bsecurity\b|\bбезопасн\w*\b|\bsecret\w*\b|\bhmac\b|\bsignature\b|\bподпис\w*\b",
    ),
    ("postgres", r"\bpostgres\w*\b|\bпостгрес\w*\b"),
    ("redis", r"\bredis\b|\bредис\w*\b"),
    ("queue", r"\bqueue\b|\bочеред\w*\b"),
    ("docker", r"\bdocker\b|\bдокер\w*\b"),
    ("compose", r"\bcompose\b|\bкомпоуз\w*\b|\bкомпоз\w*\b"),
    ("deploy", r"\bdeploy\w*\b|\bдеплой\w*\b|\bвыкат\w*\b|\bрелиз\w*\b"),
    ("rollback", r"\brollback\w*\b|\bоткат\w*\b"),
    ("ci", r"\bci\b|\bgithub actions\b|\bпайплайн\w*\b"),
    ("git", r"\bgit\b|\bгит\w*\b|\bcommit\w*\b|\bкоммит\w*\b"),
    ("migrations", r"\bmigrat\w*\b|\bмиграц\w*\b"),
    ("llm", r"\bllm\b|\bмодел\w*\b"),
    ("mlx", r"\bmlx\b"),
    ("voice", r"\bvoice\b|\bголос\w*\b|\bдиктовк\w*\b"),
    ("python", r"\bpython\b|\bпайтон\w*\b"),
    ("nodejs", r"\bnode\.?js\b|\btypescript\b|\bтайпскрипт\w*\b"),
)

# Sentence splitter: after . ! ?, on newlines, and after semicolons.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+|;\s*")

# URLs that contain ; inside a path/matrix parameter (no whitespace, no trailing ;).
_URL_WITH_SEMICOLON_RE = re.compile(
    r"[A-Za-z][A-Za-z0-9+.-]*://[^\s;]+(?:;[^\s;]+)+"
)

# Common spoken abbreviations that would otherwise be split mid-thought.
_ABBREVIATIONS = (
    (re.compile(r"(?<!\w)т\.\s*е\.(?!\w)", re.IGNORECASE), "то есть"),
    (re.compile(r"(?<!\w)т\.\s*к\.(?!\w)", re.IGNORECASE), "так как"),
    (re.compile(r"(?<!\w)т\.\s*д\.(?!\w)", re.IGNORECASE), "так далее"),
    (re.compile(r"(?<!\w)e\.\s*g\.(?!\w)", re.IGNORECASE), "например"),
    (re.compile(r"(?<!\w)i\.\s*e\.(?!\w)", re.IGNORECASE), "то есть"),
)

_TRIGGER_RE = re.compile(
    r"\b(?:когда|если|после|при|во время|when|if|after|once|on)\b", re.IGNORECASE
)
_EVIDENCE_PREFIX_RE = re.compile(
    r"^(?:evidence|доказательство|пруф)\s*[:\-—]\s*(.+)$", re.IGNORECASE
)
_HASHTAG_RE = re.compile(r"(?<!\w)#([A-Za-z][A-Za-z0-9_-]{1,24})\b")


def detect_kind(text: str) -> str:
    """Classify transcript text as adr, gotcha, contract, or project."""
    scores: dict[str, int] = {}
    for kind, patterns in KIND_PATTERNS.items():
        scores[kind] = sum(1 for pattern in patterns if re.search(pattern, text, re.I))
    best = max(KIND_PRIORITY, key=lambda kind: (scores.get(kind, 0), -KIND_PRIORITY.index(kind)))
    if scores.get(best, 0) <= 0:
        return "project"
    return best


def detect_tags(text: str) -> list[str]:
    """Pick deterministic topic tags from known keyword patterns and #hashtags."""
    tags: list[str] = []
    for tag, pattern in TAG_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            tags.append(tag)
    for match in _HASHTAG_RE.finditer(text):
        candidate = match.group(1).lower().replace("_", "-")
        if IDENT_RE.fullmatch(candidate):
            tags.append(candidate)
    return unique_in_order(tags)[:6]


def detect_projects(text: str, known_projects: Iterable[str]) -> list[str]:
    """Match known registry project slugs (kebab, spaced, or underscored) in text."""
    found: list[str] = []
    lowered = text.lower()
    for slug in known_projects:
        normalized = str(slug).strip().lower()
        if not normalized or not IDENT_RE.fullmatch(normalized):
            continue
        variants = {
            normalized,
            normalized.replace("-", " "),
            normalized.replace("-", "_"),
            normalized.replace("_", " "),
        }
        ordered = sorted(variants, key=len, reverse=True)
        pattern = (
            r"(?<![a-z0-9_-])("
            + "|".join(re.escape(v) for v in ordered)
            + r")(?![a-z0-9_-])"
        )
        if re.search(pattern, lowered) and normalized not in found:
            found.append(normalized)
    return found


def _replace_abbreviations(text: str) -> str:
    result = text
    for pattern, replacement in _ABBREVIATIONS:
        result = pattern.sub(replacement, result)
    return result


def split_segments(text: str) -> list[str]:
    """Split transcript into cleaned, filler-free clauses/bullets."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _replace_abbreviations(normalized)
    sentinel = "\x00"
    while sentinel in normalized:
        sentinel += "\x00"
    normalized = _URL_WITH_SEMICOLON_RE.sub(
        lambda match: match.group(0).replace(";", sentinel), normalized
    )
    segments: list[str] = []
    for raw_segment in _SENTENCE_SPLIT_RE.split(normalized):
        raw_segment = raw_segment.replace(sentinel, ";")
        cleaned = strip_fillers(raw_segment)
        cleaned = collapse_ws(cleaned)
        cleaned = cleaned.strip(" ,;:—–-")
        cleaned = cleaned.rstrip(".!?;:")
        cleaned = cleaned.strip(" ,;:—–-")
        if cleaned and re.search(r"[A-Za-zА-Яа-яЁё0-9]", cleaned):
            segments.append(cleaned)
    return segments


def _wrap_bullet(segment: str) -> list[str]:
    """Split an over-long clause into <= MAX_BULLET chunks without dropping words."""
    if len(segment) <= MAX_BULLET:
        return [segment]
    chunks = textwrap.wrap(
        segment,
        width=MAX_BULLET,
        break_long_words=False,
        break_on_hyphens=False,
        replace_whitespace=True,
        drop_whitespace=True,
    )
    result: list[str] = []
    for chunk in chunks:
        chunk = chunk.strip(" ,;:—–-")
        while len(chunk) > MAX_BULLET:
            result.append(chunk[:MAX_BULLET].strip(" ,;:—–-"))
            chunk = chunk[MAX_BULLET:].strip(" ,;:—–-")
        if chunk:
            result.append(chunk)
    return result


def _extract_evidence(segments: list[str]) -> tuple[list[str], str | None]:
    """Pull an explicit ``evidence: ...`` clause out of the bullets if present."""
    kept: list[str] = []
    evidence: str | None = None
    for segment in segments:
        match = _EVIDENCE_PREFIX_RE.match(segment)
        if match and evidence is None:
            evidence = truncate_words(collapse_ws(match.group(1)), MAX_EVIDENCE) or None
            continue
        kept.append(segment)
    return kept, evidence


def _title_from(segment: str) -> str:
    title = clean_bullet(segment).rstrip(".!?;:,—–-").strip()
    title = truncate_words(title, MAX_TITLE)
    if title:
        title = title[0].upper() + title[1:]
    return title or "Dictated note"


def heuristic_extract(
    text: str, *, known_projects: Iterable[str] = ()
) -> dict[str, Any]:
    """Turn messy RU/EN speech into a raw note mapping using deterministic rules only."""
    if not isinstance(text, str) or not text.strip():
        raise NoteValidationError("transcript is empty")

    segments = split_segments(text)
    if not segments:
        raise NoteValidationError(
            "transcript has no usable content after removing filler words"
        )

    evidence: str | None = None
    if detect_kind(" ".join(segments)) == "gotcha":
        segments, evidence = _extract_evidence(segments)
        if not segments:
            if not evidence:
                raise NoteValidationError("transcript has no usable content")
            segments = [evidence]

    full_text = " ".join(segments)
    kind = detect_kind(full_text)

    bullets: list[str] = []
    for segment in segments:
        bullets.extend(_wrap_bullet(segment))
    bullets = [clean_bullet(b) for b in bullets if clean_bullet(b)]
    bullets = bullets[:MAX_BULLETS]
    if not bullets:
        raise NoteValidationError("transcript has no usable content")

    title = _title_from(bullets[0])
    slug = slugify(title, MAX_SLUG)

    cue: str | None = None
    lesson_index = 0
    if kind == "gotcha":
        cue_index: int | None = None
        for index, bullet in enumerate(bullets):
            if _TRIGGER_RE.search(bullet):
                cue_index = index
                cue = truncate_words(bullet, MAX_CUE)
                break
        if cue_index is not None:
            for index in range(len(bullets)):
                if index != cue_index:
                    lesson_index = index
                    break

    summary = truncate_words(bullets[lesson_index], MAX_SUMMARY)
    if summary and summary[0].isalpha() and summary[0].islower():
        summary = summary[0].upper() + summary[1:]
    tags = detect_tags(full_text) or [kind]
    projects = detect_projects(text, known_projects)

    raw: dict[str, Any] = {
        "kind": kind,
        "slug": slug,
        "title": title,
        "summary": summary,
        "projects": projects,
        "tags": tags,
        "bullets": bullets,
    }
    if kind == "gotcha":
        if cue:
            raw["cue"] = cue
        if evidence:
            raw["evidence"] = evidence
    return raw
