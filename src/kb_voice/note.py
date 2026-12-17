"""Note model, validation, /no-prose checks, rendering, and safe vault writes."""

from __future__ import annotations

import json
import os
import re
import secrets
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .errors import NoteValidationError, OverwriteError

KINDS = ("adr", "gotcha", "contract", "project")

# local-kb vault directory names for each note kind.
KIND_DIRS = {
    "adr": "adr",
    "gotcha": "gotchas",
    "contract": "contracts",
    "project": "projects",
}

SECTION_HEADINGS = {
    "adr": "Decision",
    "gotcha": "Invariants",
    "contract": "Boundary",
    "project": "Invariants",
}

REQUIRED_KEYS = ("kind", "slug", "title", "summary", "projects", "tags", "bullets")

MAX_SLUG = 80
MAX_TITLE = 120
MAX_SUMMARY = 240
MAX_BULLET = 160
MAX_BULLETS = 8
MAX_TAGS = 10
MAX_PROJECTS = 10
MAX_CUE = 240
MAX_EVIDENCE = 400

SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
IDENT_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")

_CYRILLIC_TO_LATIN = {
    "а": "a",
    "б": "b",
    "в": "v",
    "г": "g",
    "д": "d",
    "е": "e",
    "ё": "e",
    "ж": "zh",
    "з": "z",
    "и": "i",
    "й": "y",
    "к": "k",
    "л": "l",
    "м": "m",
    "н": "n",
    "о": "o",
    "п": "p",
    "р": "r",
    "с": "s",
    "т": "t",
    "у": "u",
    "ф": "f",
    "х": "kh",
    "ц": "ts",
    "ч": "ch",
    "ш": "sh",
    "щ": "shch",
    "ъ": "",
    "ы": "y",
    "ь": "",
    "э": "e",
    "ю": "yu",
    "я": "ya",
    "і": "i",
    "ї": "yi",
    "є": "ye",
    "ґ": "g",
}
_TRANSLIT = str.maketrans(_CYRILLIC_TO_LATIN)

# Discourse fillers and hesitation sounds that must never survive into a note.
# Patterns are deliberately word-bounded so words like "нужен" or "эмпатия" stay intact.
FLUFF_PATTERNS = (
    r"\bэ{2,}\b",
    r"\bэм+\b",
    r"\bм{2,}\b",
    r"\bхм+\b",
    r"\bкороче\b",
    r"\bкак бы\b",
    r"\bтипа того\b",
    r"\bтипа\b",
    r"\bв общем\b",
    r"\bну вот\b",
    r"\bвот так вот\b",
    r"\bтак сказать\b",
    r"\bпонимаешь\b",
    r"\bслушай\b",
    r"\bну\b",
    r"\buh+\b",
    r"\bum+\b",
    r"\berm+\b",
    r"\byou know\b",
    r"\bi mean\b",
    r"\bbasically\b",
    r"\bsort of\b",
    r"\bkind of\b",
    r"\bliterally\b",
)
FLUFF_RE = re.compile("|".join(FLUFF_PATTERNS), re.IGNORECASE)

_LEADING_BULLET_RE = re.compile(r"^(?:[-*•–—]+|\d+[.)])\s+")
_WS_RE = re.compile(r"\s+")


def collapse_ws(text: Any) -> str:
    """Collapse all whitespace runs to single spaces and trim."""
    return _WS_RE.sub(" ", str(text)).strip()


def find_fluff(text: str) -> str | None:
    """Return the first filler expression found in ``text``, if any."""
    match = FLUFF_RE.search(text)
    return match.group(0) if match else None


def strip_fillers(text: str) -> str:
    """Remove filler words/interjections and tidy the punctuation they leave behind."""
    cleaned = FLUFF_RE.sub(" ", text)
    cleaned = _WS_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", cleaned)
    cleaned = re.sub(r"^[\s,;:—–-]+", "", cleaned)
    return cleaned.strip()


def clean_line(value: Any) -> str:
    """Collapse a value to a single trimmed line."""
    return collapse_ws(value)


def clean_bullet(value: Any) -> str:
    """Normalize a bullet string: one line, no leading list marker."""
    line = collapse_ws(value)
    line = _LEADING_BULLET_RE.sub("", line)
    return line.strip()


def slugify(text: Any, max_len: int = MAX_SLUG) -> str:
    """Build a safe, lowercase ASCII kebab-case slug from arbitrary RU/EN text."""
    lowered = str(text).lower().translate(_TRANSLIT)
    ascii_text = (
        unicodedata.normalize("NFKD", lowered).encode("ascii", "ignore").decode("ascii")
    )
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text)
    slug = re.sub(r"-{2,}", "-", slug).strip("-")
    if len(slug) > max_len:
        head = slug[: max_len + 1]
        if "-" in head:
            head = head.rsplit("-", 1)[0]
        slug = head[:max_len].rstrip("-")
    return slug or "note"


def normalize_slug(raw: Any) -> str:
    """Normalize an LLM-provided slug and reject anything unsafe.

    Spaces, underscores, uppercase, and Cyrillic are normalized. Path separators,
    dots, traversal segments, and any other unexpected characters are rejected
    rather than silently rewritten.
    """
    if not isinstance(raw, str):
        raise NoteValidationError("slug must be a string")
    text = collapse_ws(raw.lower().translate(_TRANSLIT))
    text = re.sub(r"[\s_]+", "-", text)
    text = re.sub(r"-{2,}", "-", text).strip("-")
    if not text:
        raise NoteValidationError("slug is empty")
    if len(text) > MAX_SLUG:
        raise NoteValidationError(
            f"slug is {len(text)} chars (max {MAX_SLUG}): {raw!r}"
        )
    if not SLUG_RE.fullmatch(text):
        raise NoteValidationError(
            f"unsafe slug {raw!r}: use lowercase ASCII kebab-case only "
            "(letters, digits, single hyphens; no path separators or dots)"
        )
    return text


@dataclass
class Note:
    """A validated local-kb note ready to render."""

    kind: str
    slug: str
    title: str
    summary: str
    projects: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    bullets: list[str] = field(default_factory=list)
    cue: str | None = None
    evidence: str | None = None

    @property
    def id(self) -> str:
        return f"{KIND_DIRS[self.kind]}/{self.slug}"

    @property
    def uri(self) -> str:
        return f"kb://{self.id}"

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "kind": self.kind,
            "slug": self.slug,
            "title": self.title,
            "summary": self.summary,
            "projects": list(self.projects),
            "tags": list(self.tags),
            "bullets": list(self.bullets),
        }
        if self.kind == "gotcha":
            if self.cue:
                data["cue"] = self.cue
            if self.evidence:
                data["evidence"] = self.evidence
        return data


def _normalize_ident_list(
    raw: Any,
    *,
    field_name: str,
    max_items: int,
    required: bool,
    strip_hash: bool = False,
) -> list[str]:
    if not isinstance(raw, (list, tuple)):
        raise NoteValidationError(f"`{field_name}` must be a list of strings")
    result: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            raise NoteValidationError(f"`{field_name}` entries must be strings")
        value = collapse_ws(item).lower()
        if strip_hash:
            value = value.lstrip("#")
        value = re.sub(r"[\s_]+", "-", value)
        if not value:
            continue
        if not IDENT_RE.fullmatch(value):
            raise NoteValidationError(
                f"invalid `{field_name}` entry {item!r}: use lowercase ASCII "
                "letters, digits, dots, underscores, or hyphens"
            )
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    if required and not result:
        raise NoteValidationError(f"`{field_name}` must contain at least one entry")
    if len(result) > max_items:
        raise NoteValidationError(
            f"`{field_name}` has {len(result)} entries (max {max_items})"
        )
    return result


def build_note(raw: dict[str, Any], *, slug_mode: str = "normalize") -> Note:
    """Build and validate a :class:`Note` from a raw extraction mapping.

    ``slug_mode="normalize"`` accepts LLM slugs that need case/space/underscore
    cleanup while still rejecting unsafe characters. ``slug_mode="strict"``
    requires the slug to already match the safe regex.
    """
    if not isinstance(raw, dict):
        raise NoteValidationError("note data must be a JSON object")
    missing = [key for key in REQUIRED_KEYS if key not in raw]
    if missing:
        raise NoteValidationError(
            "missing required field(s): " + ", ".join(missing)
        )

    kind_raw = raw["kind"]
    if not isinstance(kind_raw, str):
        raise NoteValidationError("`kind` must be a string")
    kind = collapse_ws(kind_raw).lower()
    if kind not in KINDS:
        raise NoteValidationError(
            f"invalid kind {kind_raw!r}: must be one of {', '.join(KINDS)}"
        )

    slug_raw = raw["slug"]
    if slug_mode == "normalize":
        slug = normalize_slug(slug_raw)
    elif slug_mode == "strict":
        if not isinstance(slug_raw, str):
            raise NoteValidationError("slug must be a string")
        slug = slug_raw.strip()
    else:  # pragma: no cover - programmer error
        raise ValueError(f"unknown slug_mode: {slug_mode!r}")

    for key in ("title", "summary"):
        if not isinstance(raw[key], str):
            raise NoteValidationError(f"`{key}` must be a string")
    title = clean_line(raw["title"])
    summary = clean_line(raw["summary"])

    projects = _normalize_ident_list(
        raw["projects"], field_name="projects", max_items=MAX_PROJECTS, required=False
    )
    tags = _normalize_ident_list(
        raw["tags"],
        field_name="tags",
        max_items=MAX_TAGS,
        required=True,
        strip_hash=True,
    )

    bullets_raw = raw["bullets"]
    if not isinstance(bullets_raw, (list, tuple)):
        raise NoteValidationError("`bullets` must be a list of strings")
    bullets: list[str] = []
    for item in bullets_raw:
        if not isinstance(item, str):
            raise NoteValidationError("`bullets` entries must be strings")
        cleaned = clean_bullet(item)
        if cleaned:
            bullets.append(cleaned)

    cue: str | None = None
    evidence: str | None = None
    if kind == "gotcha":
        if raw.get("cue") is not None:
            if not isinstance(raw["cue"], str):
                raise NoteValidationError("`cue` must be a string when present")
            cue = clean_line(raw["cue"]) or None
        if raw.get("evidence") is not None:
            if not isinstance(raw["evidence"], str):
                raise NoteValidationError("`evidence` must be a string when present")
            evidence = clean_line(raw["evidence"]) or None

    note = Note(
        kind=kind,
        slug=slug,
        title=title,
        summary=summary,
        projects=projects,
        tags=tags,
        bullets=bullets,
        cue=cue,
        evidence=evidence,
    )
    errors = validate_note(note)
    if errors:
        raise NoteValidationError("; ".join(errors))
    return note


def validate_note(note: Note) -> list[str]:
    """Return a list of schema and /no-prose violations (empty means valid)."""
    errors: list[str] = []

    if note.kind not in KINDS:
        errors.append(f"invalid kind {note.kind!r}: must be one of {', '.join(KINDS)}")

    slug = note.slug if isinstance(note.slug, str) else ""
    if not slug:
        errors.append("slug is required")
    elif len(slug) > MAX_SLUG:
        errors.append(f"slug is {len(slug)} chars (max {MAX_SLUG})")
    elif not SLUG_RE.fullmatch(slug) or ".." in slug:
        errors.append(
            f"unsafe slug {note.slug!r}: must be lowercase ASCII kebab-case "
            "(no path separators, dots, or traversal)"
        )

    def check_text(
        value: Any,
        name: str,
        limit: int,
        *,
        fluff: bool = True,
        allow_markdown: bool = False,
    ) -> None:
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{name} is required")
            return
        if "\n" in value or "\r" in value:
            errors.append(f"{name} must be a single line")
        if value != collapse_ws(value):
            errors.append(f"{name} has irregular whitespace")
        if len(value) > limit:
            errors.append(f"{name} is {len(value)} chars (max {limit})")
        if fluff:
            found = find_fluff(value)
            if found:
                errors.append(f"{name} contains filler/narrative fluff: {found!r}")
        if not allow_markdown and "```" in value:
            errors.append(f"{name} contains a code fence")

    check_text(note.title, "title", MAX_TITLE)
    check_text(note.summary, "summary", MAX_SUMMARY)
    if note.kind == "gotcha":
        if note.cue is not None:
            check_text(note.cue, "cue", MAX_CUE)
        if note.evidence is not None:
            check_text(note.evidence, "evidence", MAX_EVIDENCE, fluff=False)

    if not isinstance(note.projects, list):
        errors.append("projects must be a list")
    else:
        if len(note.projects) > MAX_PROJECTS:
            errors.append(f"projects has {len(note.projects)} entries (max {MAX_PROJECTS})")
        for item in note.projects:
            if not isinstance(item, str) or not IDENT_RE.fullmatch(item):
                errors.append(f"invalid project slug {item!r}")
        if len(set(note.projects)) != len(note.projects):
            errors.append("projects contains duplicates")

    if not isinstance(note.tags, list):
        errors.append("tags must be a list")
    else:
        if not note.tags:
            errors.append("tags must contain at least one entry")
        if len(note.tags) > MAX_TAGS:
            errors.append(f"tags has {len(note.tags)} entries (max {MAX_TAGS})")
        for item in note.tags:
            if not isinstance(item, str) or not IDENT_RE.fullmatch(item):
                errors.append(f"invalid tag {item!r}")
        if len(set(note.tags)) != len(note.tags):
            errors.append("tags contains duplicates")

    if not isinstance(note.bullets, list):
        errors.append("bullets must be a list")
    else:
        if not note.bullets:
            errors.append("bullets must contain at least one entry")
        if len(note.bullets) > MAX_BULLETS:
            errors.append(f"too many bullets: {len(note.bullets)} (max {MAX_BULLETS})")
        for index, bullet in enumerate(note.bullets):
            name = f"bullet[{index}]"
            check_text(bullet, name, MAX_BULLET)
            if isinstance(bullet, str):
                stripped = bullet.lstrip()
                if stripped.startswith("#"):
                    errors.append(f"{name} must not be a markdown heading")
                elif stripped.startswith(">"):
                    errors.append(f"{name} must not be a block quote")

    return errors


def _yaml_str(value: str) -> str:
    """Render a scalar as a JSON double-quoted string (valid YAML double-quoted scalar)."""
    return json.dumps(value, ensure_ascii=False)


# Plain scalars that YAML 1.1/1.2 would resolve as booleans, null, or numbers.
_YAML_AMBIGUOUS_RE = re.compile(
    r"""^(?:
        y|n|yes|no|on|off|true|false|null|~|\.inf|\.nan
        |[-+]?(?:
            0o[0-7]+
            |0x[0-9a-f]+
            |(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:e[-+]?[0-9]+)?
        )
        |[0-9]{4}-[0-9]{1,2}-[0-9]{1,2}(?:[tT ].*)?
    )$""",
    re.IGNORECASE | re.VERBOSE,
)


def _yaml_list_scalar(value: str) -> str:
    """Render a projects/tags list item, quoting YAML-ambiguous plain scalars."""
    if _YAML_AMBIGUOUS_RE.fullmatch(value):
        return _yaml_str(value)
    return value


def render_markdown(note: Note) -> str:
    """Render a validated note with local-kb frontmatter and a compact bullet section."""
    errors = validate_note(note)
    if errors:
        raise NoteValidationError("; ".join(errors))

    lines = [
        "---",
        f"id: {note.id}",
        f"kind: {note.kind}",
        f"title: {_yaml_str(note.title)}",
        f"projects: [{', '.join(_yaml_list_scalar(item) for item in note.projects)}]",
        f"tags: [{', '.join(_yaml_list_scalar(item) for item in note.tags)}]",
        "status: active",
        f"summary: {_yaml_str(note.summary)}",
    ]
    if note.kind == "gotcha":
        if note.cue:
            lines.append(f"cue: {_yaml_str(note.cue)}")
        if note.evidence:
            lines.append(f"evidence: {_yaml_str(note.evidence)}")
    lines.extend(
        [
            "---",
            "",
            f"## {SECTION_HEADINGS[note.kind]}",
        ]
    )
    lines.extend(f"- {bullet}" for bullet in note.bullets)
    return "\n".join(lines) + "\n"


def resolve_note_path(vault: Path | str, note: Note) -> tuple[Path, str]:
    """Return ``(absolute_path, relative_path)`` for a note, refusing any vault escape."""
    if note.kind not in KINDS:
        raise NoteValidationError(f"invalid kind {note.kind!r}")
    if not isinstance(note.slug, str) or not SLUG_RE.fullmatch(note.slug):
        raise NoteValidationError(f"unsafe slug {note.slug!r}: refusing to build a path")
    vault_root = Path(vault).expanduser().resolve()
    candidate = (vault_root / KIND_DIRS[note.kind] / f"{note.slug}.md").resolve()
    try:
        relative = candidate.relative_to(vault_root)
    except ValueError as exc:
        raise NoteValidationError(
            f"note path escapes the vault: {candidate}"
        ) from exc
    if len(relative.parts) != 2 or relative.name != f"{note.slug}.md":
        raise NoteValidationError(f"unexpected note path: {candidate}")
    return candidate, relative.as_posix()


def atomic_write(path: Path, content: str, *, force: bool = False) -> None:
    """Atomically write ``content`` to ``path``; refuse to overwrite unless ``force``.

    The target directory is opened with ``O_NOFOLLOW | O_DIRECTORY`` and every
    file operation goes through its ``dir_fd``, so a symlink swap cannot
    redirect writes outside the vault. Without ``force`` the note is published
    with an exclusive hard link, so concurrent runs cannot clobber each other.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    dir_flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        dir_flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        dir_flags |= os.O_NOFOLLOW
    dir_fd = os.open(str(path.parent), dir_flags)

    file_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        file_flags |= os.O_NOFOLLOW

    tmp_name: str | None = None
    try:
        fd = -1
        for _ in range(128):
            candidate = f".{path.name}.{secrets.token_hex(8)}.tmp"
            try:
                fd = os.open(candidate, file_flags, 0o600, dir_fd=dir_fd)
            except FileExistsError:
                continue
            tmp_name = candidate
            break
        if fd < 0:
            raise FileExistsError("could not create a unique temporary file")

        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())

        if force:
            os.replace(
                tmp_name,
                path.name,
                src_dir_fd=dir_fd,
                dst_dir_fd=dir_fd,
            )
        else:
            try:
                os.link(
                    tmp_name,
                    path.name,
                    src_dir_fd=dir_fd,
                    dst_dir_fd=dir_fd,
                )
            except FileExistsError as exc:
                raise OverwriteError(
                    f"note already exists: {path} (pass --force to overwrite)"
                ) from exc
            os.unlink(tmp_name, dir_fd=dir_fd)
        tmp_name = None
        os.fsync(dir_fd)
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
        os.close(dir_fd)


def discover_projects(vault: Path | str) -> list[str]:
    """Read project slugs from ``<vault>/registry.yaml`` without a YAML dependency."""
    registry = Path(vault).expanduser() / "registry.yaml"
    try:
        content = registry.read_text(encoding="utf-8")
    except OSError:
        return []
    slugs: list[str] = []
    seen: set[str] = set()
    pattern = re.compile(
        r"^\s*(?:-\s*)?slug:\s*[\"']?([A-Za-z0-9][A-Za-z0-9._-]*)[\"']?\s*$",
        re.MULTILINE,
    )
    for match in pattern.finditer(content):
        slug = match.group(1).lower()
        if slug not in seen:
            seen.add(slug)
            slugs.append(slug)
    return slugs[:50]


def truncate_words(text: str, limit: int) -> str:
    """Trim ``text`` to at most ``limit`` chars on a word boundary."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:—–-") or text[:limit]


def unique_in_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result
