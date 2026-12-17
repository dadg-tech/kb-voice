"""Comprehensive stdlib-only unittest suite for kb-voice."""

from __future__ import annotations

import copy
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
BIN = ROOT / "bin" / "kb-voice"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kb_voice.errors import (  # noqa: E402
    LLMError,
    NoteValidationError,
    OverwriteError,
)
from kb_voice.heuristic import (  # noqa: E402
    detect_kind,
    detect_projects,
    detect_tags,
    heuristic_extract,
    split_segments,
)
from kb_voice.llm import (  # noqa: E402
    _extract_message_content,
    build_request_payload,
    parse_llm_content,
    parse_llm_note,
)
from kb_voice.note import (  # noqa: E402
    MAX_BULLET,
    MAX_SLUG,
    MAX_SUMMARY,
    MAX_TITLE,
    Note,
    atomic_write,
    build_note,
    discover_projects,
    normalize_slug,
    render_markdown,
    resolve_note_path,
    slugify,
    strip_fillers,
    validate_note,
)

REGISTRY = """version: 1
vault_name: test-vault
discovery:
  roots: []
  exclude_patterns:
    - "**/.worktrees/**"
projects:
  - slug: orders-api
    name: Orders API
    root_path: ~/projects/orders-api
    cbm_project: orders-api
    summary: Order intake and fulfilment API.
    tags: [nodejs, postgres, api]
  - slug: billing-worker
    name: Billing Worker
    root_path: ~/projects/billing-worker
    cbm_project: billing-worker
    summary: Async billing worker.
    tags: [nodejs, redis, worker]
"""

RU_ADR = (
    "Короче, ну, мы решили использовать transactional outbox вместо двойной записи "
    "в Postgres и Redis для orders-api. Это надёжнее, потому что при падении между "
    "шагами события не теряются."
)
RU_GOTCHA = (
    "Когда деплоишь orders-api через compose, откат опять тянет latest. "
    "Нужно пиннить тег образа в .env перед каждым деплоем."
)
RU_EVIDENCE = (
    "Осторожно, грабли: compose rollback тянет latest. "
    "Пиннить тег в .env. evidence: deploy log api:2026-03-rollback outage 14m"
)
EN_CONTRACT = (
    "The order events contract between orders-api and billing-worker uses an HMAC "
    "signature header and event_id deduplication for 72 hours."
)
EN_PROJECT = (
    "The billing-worker is a Python service that consumes Redis queue events and "
    "writes invoices to Postgres."
)
EN_ADR = (
    "We decided to use SQLite FTS5 instead of a separate search service. "
    "It keeps local-kb simple and fully offline."
)

LLM_NOTE = {
    "kind": "gotcha",
    "slug": "compose-rollback-image-tag",
    "title": "Gotcha: Compose Rollback Pulls :latest Again",
    "summary": "Pin API_IMAGE_TAG in .env before every compose up.",
    "projects": ["orders-api"],
    "tags": ["docker", "compose", "deploy"],
    "bullets": [
        "Set `API_IMAGE_TAG` to an immutable tag in `.env` before `docker compose up -d`.",
        "Never use `:latest` in production compose files.",
    ],
    "cue": "A Docker Compose rollback restores the old image, then compose up recreates it from :latest.",
    "evidence": "deploy log: rollback to api:2026-03-rollback, then compose up recreated api from :latest",
}


def base_note_dict(**overrides):
    data = {
        "kind": "adr",
        "slug": "transactional-outbox",
        "title": "Use a transactional outbox",
        "summary": "Write order state and outgoing events in one Postgres transaction.",
        "projects": ["orders-api"],
        "tags": ["events", "postgres"],
        "bullets": [
            "Insert the order row and outbox row in one transaction.",
            "Publish outbox rows to Redis from a relay loop.",
        ],
    }
    data.update(overrides)
    return data


def cleanup_env():
    env = os.environ.copy()
    for key in (
        "KB_VOICE_LLM_URL",
        "KB_VOICE_MODEL",
        "KB_VOICE_API_KEY",
        "KB_VOICE_TIMEOUT",
        "KB_VAULT_DIR",
    ):
        env.pop(key, None)
    return env


def run_cli(args, *, stdin_text=None, env=None, cwd=None):
    full_env = cleanup_env()
    if env:
        full_env.update(env)
    return subprocess.run(
        [sys.executable, str(BIN), *args],
        input=stdin_text,
        text=True,
        capture_output=True,
        env=full_env,
        cwd=cwd or str(ROOT),
        timeout=30,
        check=False,
    )


def make_vault(root: Path, *, with_registry: bool = True) -> Path:
    vault = root / "vault"
    vault.mkdir(parents=True, exist_ok=True)
    if with_registry:
        (vault / "registry.yaml").write_text(REGISTRY, encoding="utf-8")
    return vault


def parse_frontmatter(markdown: str):
    lines = markdown.splitlines()
    assert lines[0] == "---", lines[:1]
    end = lines.index("---", 1)
    fm = {}
    order = []
    for line in lines[1:end]:
        key, sep, value = line.partition(":")
        assert sep == ":", line
        fm[key.strip()] = value.strip()
        order.append(key.strip())
    body = "\n".join(lines[end + 1 :]).strip("\n")
    return fm, body, order


def parse_flow_list(value: str):
    assert value.startswith("[") and value.endswith("]"), value
    inner = value[1:-1].strip()
    return [item.strip() for item in inner.split(",")] if inner else []


def make_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class MockLLMServer:
    """Tiny local OpenAI-compatible chat completions server for tests."""

    def __init__(
        self,
        content=None,
        *,
        status: int = 200,
        raw_body: bytes | None = None,
        envelope=None,
    ):
        self.content = content
        self.status = status
        self.raw_body = raw_body
        self.envelope = envelope
        self.location = None
        self.requests = []
        self.httpd = None
        self.thread = None
        self.port = None
        self.url = ""

    def __enter__(self):
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length).decode("utf-8", errors="replace")
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    parsed = None
                server_ref.requests.append(
                    {
                        "path": self.path,
                        "headers": {k.lower(): v for k, v in self.headers.items()},
                        "body": parsed,
                        "raw": raw,
                    }
                )
                if server_ref.raw_body is not None:
                    resp = server_ref.raw_body
                else:
                    envelope = (
                        server_ref.envelope
                        if server_ref.envelope is not None
                        else {
                            "id": "chatcmpl-test",
                            "object": "chat.completion",
                            "created": 1,
                            "model": "mock-model",
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": server_ref.content,
                                    },
                                    "finish_reason": "stop",
                                }
                            ],
                        }
                    )
                    resp = json.dumps(envelope, ensure_ascii=False).encode("utf-8")
                self.send_response(server_ref.status)
                self.send_header("Content-Type", "application/json")
                if server_ref.location:
                    self.send_header("Location", server_ref.location)
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, fmt, *args):  # keep test output clean
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/v1/chat/completions"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc_info):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
        if self.thread is not None:
            self.thread.join(timeout=5)


# ---------------------------------------------------------------------------
# Heuristic (--no-llm) structuring
# ---------------------------------------------------------------------------


class HeuristicTests(unittest.TestCase):
    def test_russian_adr_structured_and_valid(self):
        raw = heuristic_extract(RU_ADR, known_projects=["orders-api", "billing-worker"])
        note = build_note(raw, slug_mode="strict")
        self.assertEqual(note.kind, "adr")
        self.assertRegex(note.slug, r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
        self.assertLessEqual(len(note.slug), MAX_SLUG)
        self.assertTrue(note.title.startswith("Мы решили"), note.title)
        self.assertTrue(note.summary.startswith("Мы решили"), note.summary)
        self.assertEqual(len(note.bullets), 2)
        self.assertIn("transactional outbox", note.bullets[0])
        self.assertIn("события не теряются", note.bullets[1])
        self.assertTrue(any("а" <= ch.lower() <= "я" for ch in note.bullets[0]))
        self.assertEqual(note.projects, ["orders-api"])
        self.assertIn("postgres", note.tags)
        self.assertIn("redis", note.tags)
        self.assertIn("events", note.tags)
        self.assertNotIn("Короче", " ".join(note.bullets))
        self.assertNotIn("ну", " ".join(note.bullets).lower().split())
        self.assertEqual(validate_note(note), [])
        markdown = render_markdown(note)
        self.assertIn("## Decision\n- ", markdown)
        self.assertIn(f"id: adr/{note.slug}", markdown)

    def test_russian_gotcha_sets_cue_and_lesson_summary(self):
        raw = heuristic_extract(RU_GOTCHA, known_projects=["orders-api"])
        note = build_note(raw, slug_mode="strict")
        self.assertEqual(note.kind, "gotcha")
        self.assertIsNotNone(note.cue)
        self.assertIn("откат", note.cue.lower())
        self.assertIn("пиннить", note.summary.lower())
        self.assertIn(".env", note.summary)
        self.assertEqual(note.projects, ["orders-api"])
        self.assertRegex(note.slug, r"^[a-z0-9-]+$")
        markdown = render_markdown(note)
        fm, body, _ = parse_frontmatter(markdown)
        self.assertTrue(fm["id"].startswith("gotchas/"))
        self.assertIn("cue", fm)
        self.assertNotIn("evidence", fm)
        self.assertTrue(body.startswith("## Invariants\n- "))

    def test_russian_gotcha_extracts_explicit_evidence(self):
        raw = heuristic_extract(RU_EVIDENCE)
        note = build_note(raw, slug_mode="strict")
        self.assertEqual(note.kind, "gotcha")
        self.assertEqual(note.evidence, "deploy log api:2026-03-rollback outage 14m")
        self.assertFalse(any("deploy log" in b for b in note.bullets))
        self.assertEqual(len(note.bullets), 2)
        fm, _, _ = parse_frontmatter(render_markdown(note))
        self.assertEqual(json.loads(fm["evidence"]), note.evidence)

    def test_english_contract_structured(self):
        raw = heuristic_extract(EN_CONTRACT, known_projects=["orders-api", "billing-worker"])
        note = build_note(raw, slug_mode="strict")
        self.assertEqual(note.kind, "contract")
        self.assertEqual(note.projects, ["orders-api", "billing-worker"])
        self.assertIn("events", note.tags)
        self.assertIn("contract", note.tags)
        self.assertIn("security", note.tags)
        self.assertRegex(note.slug, r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
        self.assertIn("HMAC", note.summary + " " + " ".join(note.bullets))
        markdown = render_markdown(note)
        fm, body, _ = parse_frontmatter(markdown)
        self.assertTrue(fm["id"].startswith("contracts/"))
        self.assertEqual(parse_flow_list(fm["projects"]), ["orders-api", "billing-worker"])
        self.assertTrue(body.startswith("## Boundary\n- "))

    def test_english_project_structured(self):
        raw = heuristic_extract(EN_PROJECT, known_projects=["orders-api", "billing-worker"])
        note = build_note(raw, slug_mode="strict")
        self.assertEqual(note.kind, "project")
        self.assertEqual(note.projects, ["billing-worker"])
        for tag in ("python", "redis", "queue", "events", "postgres"):
            self.assertIn(tag, note.tags)
        fm, body, _ = parse_frontmatter(render_markdown(note))
        self.assertTrue(fm["id"].startswith("projects/"))
        self.assertTrue(body.startswith("## Invariants\n- "))

    def test_english_adr_structured(self):
        raw = heuristic_extract(EN_ADR)
        note = build_note(raw, slug_mode="strict")
        self.assertEqual(note.kind, "adr")
        self.assertIn("SQLite FTS5", note.summary)
        self.assertEqual(len(note.bullets), 2)
        self.assertIn("offline", " ".join(note.bullets))

    def test_fillers_and_spoken_abbreviations_removed(self):
        text = (
            "Ну, эээ, короче, т.е. ставим API_IMAGE_TAG в .env, uh, basically "
            "never use :latest."
        )
        raw = heuristic_extract(text)
        note = build_note(raw, slug_mode="strict")
        joined = " ".join([note.title, note.summary, *note.bullets]).lower()
        for filler in ("эээ", "короче", "basically", " uh", "ну,"):
            self.assertNotIn(filler, joined)
        self.assertIn("то есть", joined)
        self.assertIn("API_IMAGE_TAG", " ".join(note.bullets))
        self.assertIn(".env", " ".join(note.bullets))
        self.assertIn(":latest", " ".join(note.bullets))

    def test_urls_paths_and_identifiers_preserved(self):
        text = (
            "Конфиг лежит в /srv/app/config.yaml и описан на https://example.com/docs/api?x=1. "
            "Запускай `docker compose -f deploy/docker-compose.yml up -d` только после миграции."
        )
        raw = heuristic_extract(text)
        note = build_note(raw, slug_mode="strict")
        joined = " ".join(note.bullets)
        self.assertIn("/srv/app/config.yaml", joined)
        self.assertIn("https://example.com/docs/api?x=1", joined)
        self.assertIn("`docker compose -f deploy/docker-compose.yml up -d`", joined)

    def test_urls_with_semicolons_are_not_split(self):
        url_path = "https://example.com/path;jsessionid=abc;v=2"
        url_matrix = "https://matrix.to/#/@user:server;param=value"
        text = (
            f"Открой {url_path} и {url_matrix} для проверки. "
            "Второй пункт; третий пункт"
        )
        segments = split_segments(text)
        self.assertEqual(len(segments), 3, segments)
        self.assertIn(url_path, segments[0])
        self.assertIn(url_matrix, segments[0])
        self.assertEqual(segments[1], "Второй пункт")
        self.assertEqual(segments[2], "третий пункт")

        raw = heuristic_extract(text)
        note = build_note(raw, slug_mode="strict")
        joined = " ".join(note.bullets)
        self.assertIn(url_path, joined)
        self.assertIn(url_matrix, joined)

    def test_long_sentence_is_wrapped_without_dropping_words(self):
        words = [f"слово{i}" for i in range(60)]
        text = " ".join(words)
        raw = heuristic_extract(text)
        note = build_note(raw, slug_mode="strict")
        self.assertGreater(len(note.bullets), 1)
        self.assertTrue(all(len(b) <= MAX_BULLET for b in note.bullets))
        self.assertEqual(" ".join(note.bullets).split(), words)

    def test_too_many_segments_capped(self):
        text = " ".join(f"Пункт номер {i} про деплой." for i in range(1, 13))
        raw = heuristic_extract(text)
        self.assertEqual(len(raw["bullets"]), 8)
        build_note(raw, slug_mode="strict")

    def test_only_fillers_or_empty_raises(self):
        with self.assertRaises(NoteValidationError):
            heuristic_extract("эээ, эм, ну короче")
        with self.assertRaises(NoteValidationError):
            heuristic_extract("   ")

    def test_kind_detection_ties_and_default(self):
        self.assertEqual(detect_kind("Мы решили не использовать Redis, потому что он ломается."), "adr")
        self.assertEqual(detect_kind("The service exposes a webhook payload schema."), "contract")
        self.assertEqual(detect_kind("Просто расскажи про архитектуру сервиса."), "project")

    def test_project_detection_variants(self):
        known = ["orders-api", "billing-worker"]
        self.assertEqual(
            detect_projects("Сервис Orders API и billing_worker общаются событиями.", known),
            ["orders-api", "billing-worker"],
        )
        self.assertEqual(detect_projects("other-orders-api is unrelated", known), [])

    def test_tags_include_hashtags(self):
        tags = detect_tags("Про #MLX и #voice_pipeline на Python.")
        self.assertIn("mlx", tags)
        self.assertIn("voice-pipeline", tags)
        self.assertIn("python", tags)

    def test_strip_fillers_keeps_real_words(self):
        cleaned = strip_fillers("Ну, нужен нулевой простой, эмпатия и mmap.")
        self.assertIn("нужен", cleaned)
        self.assertIn("нулевой", cleaned)
        self.assertIn("эмпатия", cleaned)
        self.assertIn("mmap", cleaned)
        self.assertNotIn("Ну,", cleaned)


# ---------------------------------------------------------------------------
# Slug sanitization, path traversal prevention, validation, rendering
# ---------------------------------------------------------------------------


class SlugAndValidationTests(unittest.TestCase):
    SAFE_SLUG = r"^[a-z0-9]+(?:-[a-z0-9]+)*$"

    def test_slugify_transliterates_and_cleans(self):
        self.assertEqual(slugify("Привет, мир! Docker Compose"), "privet-mir-docker-compose")
        self.assertEqual(slugify("../../etc/passwd"), "etc-passwd")
        self.assertEqual(slugify(""), "note")
        self.assertEqual(slugify("!!!___???"), "note")
        long_slug = slugify("очень длинный заголовок " * 20)
        self.assertLessEqual(len(long_slug), MAX_SLUG)
        self.assertNotIn("--", long_slug)
        self.assertFalse(long_slug.endswith("-"))
        for raw in ("../../etc/passwd", "/abs/path", "a/b/c", "..\\..\\win", "Привет/мир"):
            slug = slugify(raw)
            self.assertRegex(slug, self.SAFE_SLUG)
            self.assertNotIn("..", slug)
            self.assertNotIn("/", slug)

    def test_normalize_slug_cleans_safe_variants(self):
        self.assertEqual(normalize_slug("Order_Events"), "order-events")
        self.assertEqual(normalize_slug("  Order   Events  "), "order-events")
        self.assertEqual(normalize_slug("my--slug"), "my-slug")
        self.assertEqual(normalize_slug("Правило Отката"), "pravilo-otkata")

    def test_normalize_slug_rejects_traversal_and_unsafe(self):
        bad_values = [
            "../../etc/passwd",
            "../escape",
            "..",
            ".",
            "/abs/path",
            "a/b",
            "a\\b",
            "foo.bar",
            "C:\\evil",
            "foo bar/baz",
            "",
            "   ",
            "---",
            "a" * (MAX_SLUG + 1),
            "evil\x00slug",
            "slug;rm -rf",
            "slug!",
        ]
        for raw in bad_values:
            with self.subTest(raw=raw):
                with self.assertRaises(NoteValidationError):
                    normalize_slug(raw)
        for raw in (None, 123, ["x"], {"a": 1}):
            with self.subTest(raw=raw):
                with self.assertRaises(NoteValidationError):
                    normalize_slug(raw)

    def test_build_note_normalizes_lists_and_bullets(self):
        raw = base_note_dict(
            projects=["Orders-API", "orders-api", "billing_worker"],
            tags=["#Docker", "deploy", "deploy"],
            bullets=["- first fact", "• second fact", "3. third fact"],
            cue="ignored for non-gotcha",
        )
        note = build_note(raw, slug_mode="normalize")
        self.assertEqual(note.projects, ["orders-api", "billing-worker"])
        self.assertEqual(note.tags, ["docker", "deploy"])
        self.assertEqual(note.bullets, ["first fact", "second fact", "third fact"])
        self.assertIsNone(note.cue)
        self.assertIsNone(note.evidence)

    def test_build_note_gotcha_keeps_cue_and_evidence(self):
        raw = base_note_dict(kind="gotcha", cue="rollback pulls :latest", evidence="log line")
        note = build_note(raw, slug_mode="normalize")
        self.assertEqual(note.cue, "rollback pulls :latest")
        self.assertEqual(note.evidence, "log line")
        self.assertEqual(note.to_dict()["cue"], "rollback pulls :latest")
        self.assertNotIn("cue", build_note(base_note_dict()).to_dict())

    def test_build_note_missing_required_fields(self):
        for key in ("kind", "slug", "title", "summary", "projects", "tags", "bullets"):
            raw = base_note_dict()
            del raw[key]
            with self.subTest(key=key):
                with self.assertRaisesRegex(NoteValidationError, key):
                    build_note(raw)

    def test_build_note_rejects_bad_types(self):
        bad_variants = [
            {"kind": 3},
            {"slug": ["x"]},
            {"title": None},
            {"summary": ["x"]},
            {"projects": "orders-api"},
            {"projects": [1]},
            {"tags": "deploy"},
            {"tags": []},
            {"tags": ["deploy", 2]},
            {"bullets": "one"},
            {"bullets": ["ok", 3]},
            {"bullets": []},
            {"kind": "gotcha", "cue": 5},
            {"kind": "gotcha", "evidence": ["x"]},
        ]
        for overrides in bad_variants:
            with self.subTest(overrides=overrides):
                with self.assertRaises(NoteValidationError):
                    build_note(base_note_dict(**overrides))

    def test_build_note_rejects_invalid_identifiers(self):
        for overrides in (
            {"tags": ["Bad!Tag"]},
            {"tags": ["tag/with/slash"]},
            {"tags": ["tag!"]},
            {"projects": ["../evil"]},
            {"projects": ["orders/api"]},
            {"projects": ["orders@api"]},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises(NoteValidationError):
                    build_note(base_note_dict(**overrides))

    def test_strict_slug_mode_rejects_unclean_slug(self):
        with self.assertRaises(NoteValidationError):
            build_note(base_note_dict(slug="Order_Events"), slug_mode="strict")
        note = build_note(base_note_dict(slug="order-events"), slug_mode="strict")
        self.assertEqual(note.slug, "order-events")

    def test_validate_note_enforces_no_prose_limits(self):
        valid = build_note(base_note_dict())
        self.assertEqual(validate_note(valid), [])

        cases = [
            ("title too long", {"title": "T" * (MAX_TITLE + 1)}),
            ("empty title", {"title": ""}),
            ("newline title", {"title": "line one\nline two"}),
            ("code fence title", {"title": "```code```"}),
            ("fluff title", {"title": "Короче, деплоим"}),
            ("summary too long", {"summary": "S" * (MAX_SUMMARY + 1)}),
            ("newline summary", {"summary": "one\ntwo"}),
            ("fluff summary", {"summary": "Basically it works fine."}),
            ("bullet too long", {"bullets": ["B" * (MAX_BULLET + 1)]}),
            ("too many bullets", {"bullets": [f"Fact {i}" for i in range(9)]}),
            ("empty bullets", {"bullets": []}),
            ("fluff bullet ru", {"bullets": ["Короче, надо деплоить"]}),
            ("fluff bullet en", {"bullets": ["Um, just restart the pod"]}),
            ("fluff bullet nu", {"bullets": ["Ну поставь тег в .env"]}),
            ("heading bullet", {"bullets": ["## Not a bullet"]}),
            ("quote bullet", {"bullets": ["> quoted prose"]}),
            ("fence bullet", {"bullets": ["```bash\nrm -rf\n```"]}),
            ("unsafe slug dotdot", {"slug": "../escape"}),
            ("unsafe slug slash", {"slug": "a/b"}),
            ("unsafe slug uppercase", {"slug": "Order-Events"}),
            ("unsafe slug dots", {"slug": "a.b"}),
            ("unsafe slug long", {"slug": "a" * (MAX_SLUG + 1)}),
            ("empty slug", {"slug": ""}),
            ("invalid kind", {"kind": "note"}),
            ("empty tags", {"tags": []}),
            ("duplicate tags", {"tags": ["deploy", "deploy"]}),
            ("invalid tag", {"tags": ["deploy!"]}),
            ("duplicate projects", {"projects": ["orders-api", "orders-api"]}),
            ("invalid project", {"projects": ["orders api"]}),
            ("newline bullet", {"bullets": ["one\ntwo"]}),
        ]
        for label, overrides in cases:
            with self.subTest(case=label):
                data = valid.to_dict()
                data.update(overrides)
                broken = Note(**data)
                self.assertNotEqual(validate_note(broken), [], label)

    def test_gotcha_cue_and_evidence_limits(self):
        valid = build_note(base_note_dict(kind="gotcha", cue="trigger", evidence="proof"))
        self.assertEqual(validate_note(valid), [])
        for overrides, name in (
            ({"cue": "C" * 241}, "cue"),
            ({"evidence": "E" * 401}, "evidence"),
            ({"cue": "a\nb"}, "cue"),
            ({"evidence": "a\nb"}, "evidence"),
        ):
            with self.subTest(field=name):
                data = valid.to_dict()
                data.update(overrides)
                errors = validate_note(Note(**data))
                self.assertTrue(any(name in err for err in errors), errors)

    def test_resolve_note_path_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            vault.mkdir()
            for slug in ("../escape", "../../escape", "a/b", "/etc/passwd", "..\\escape", "bad.slug"):
                note = Note(
                    kind="adr",
                    slug=slug,
                    title="t",
                    summary="s",
                    tags=["x"],
                    bullets=["b"],
                )
                with self.subTest(slug=slug):
                    with self.assertRaises(NoteValidationError):
                        resolve_note_path(vault, note)

    def test_resolve_note_path_rejects_symlink_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            outside = Path(tmp) / "outside"
            vault.mkdir()
            outside.mkdir()
            (vault / "adr").symlink_to(outside, target_is_directory=True)
            note = Note(
                kind="adr",
                slug="good-slug",
                title="t",
                summary="s",
                tags=["x"],
                bullets=["b"],
            )
            with self.assertRaisesRegex(NoteValidationError, "escapes"):
                resolve_note_path(vault, note)

    def test_resolve_note_path_normal(self):
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            vault.mkdir()
            for kind, dirname in (
                ("adr", "adr"),
                ("gotcha", "gotchas"),
                ("contract", "contracts"),
                ("project", "projects"),
            ):
                note = build_note(base_note_dict(kind=kind))
                path, relative = resolve_note_path(vault, note)
                self.assertEqual(path, (vault / dirname / f"{note.slug}.md").resolve())
                self.assertEqual(relative, f"{dirname}/{note.slug}.md")

    def test_render_markdown_frontmatter_and_sections(self):
        raw = base_note_dict(
            title='He said "hi": ok',
            summary='Path C:\\tmp and "quotes" stay one line.',
        )
        note = build_note(raw)
        markdown = render_markdown(note)
        self.assertTrue(markdown.endswith("\n"))
        self.assertFalse(markdown.endswith("\n\n"))
        fm, body, order = parse_frontmatter(markdown)
        self.assertEqual(
            order,
            ["id", "kind", "title", "projects", "tags", "status", "summary"],
        )
        self.assertEqual(fm["id"], f"adr/{note.slug}")
        self.assertEqual(fm["kind"], "adr")
        self.assertEqual(json.loads(fm["title"]), 'He said "hi": ok')
        self.assertEqual(json.loads(fm["summary"]), note.summary)
        self.assertEqual(fm["projects"], "[orders-api]")
        self.assertEqual(fm["tags"], "[events, postgres]")
        self.assertEqual(fm["status"], "active")
        lines = body.splitlines()
        self.assertEqual(lines[0], "## Decision")
        self.assertEqual(lines[1], f"- {note.bullets[0]}")
        self.assertEqual(lines[2], f"- {note.bullets[1]}")
        self.assertEqual(len(lines), 3)

    def test_render_markdown_kind_directories_and_headings(self):
        expected = {
            "adr": ("adr", "Decision"),
            "gotcha": ("gotchas", "Invariants"),
            "contract": ("contracts", "Boundary"),
            "project": ("projects", "Invariants"),
        }
        for kind, (dirname, heading) in expected.items():
            with self.subTest(kind=kind):
                note = build_note(base_note_dict(kind=kind))
                markdown = render_markdown(note)
                fm, body, _ = parse_frontmatter(markdown)
                self.assertEqual(fm["id"], f"{dirname}/{note.slug}")
                self.assertEqual(note.uri, f"kb://{dirname}/{note.slug}")
                self.assertEqual(body.splitlines()[0], f"## {heading}")

    def test_render_rejects_invalid_note(self):
        broken = Note(kind="adr", slug="../bad", title="t", summary="s", tags=["x"], bullets=["b"])
        with self.assertRaises(NoteValidationError):
            render_markdown(broken)

    def test_discover_projects_reads_registry(self):
        with tempfile.TemporaryDirectory() as tmp:
            vault = make_vault(Path(tmp))
            self.assertEqual(discover_projects(vault), ["orders-api", "billing-worker"])
            self.assertEqual(discover_projects(Path(tmp) / "missing"), [])

    def test_render_markdown_quotes_ambiguous_yaml_list_scalars(self):
        raw = base_note_dict(
            projects=["true", "1.20", "orders-api"],
            tags=["true", "false", "null", "yes", "no", "1.20", "0x1f", "1e5", "ok"],
        )
        note = build_note(raw)
        fm, _, _ = parse_frontmatter(render_markdown(note))
        self.assertEqual(fm["projects"], '["true", "1.20", orders-api]')
        self.assertEqual(
            fm["tags"],
            '["true", "false", "null", "yes", "no", "1.20", "0x1f", "1e5", ok]',
        )

    def test_atomic_write_refuses_overwrite_without_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "adr" / "note.md"
            atomic_write(target, "first\n")
            self.assertEqual(target.read_text(encoding="utf-8"), "first\n")
            with self.assertRaises(Exception) as ctx:
                atomic_write(target, "second\n")
            self.assertIn("already exists", str(ctx.exception))
            self.assertEqual(target.read_text(encoding="utf-8"), "first\n")
            atomic_write(target, "second\n", force=True)
            self.assertEqual(target.read_text(encoding="utf-8"), "second\n")
            self.assertEqual(sorted(p.name for p in target.parent.iterdir()), ["note.md"])

    def test_atomic_write_concurrent_without_force_has_single_winner(self):
        workers = 8
        barrier = threading.Barrier(workers)
        successes = []
        failures = []
        lock = threading.Lock()

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "adr" / "note.md"

            def attempt(index):
                barrier.wait()
                try:
                    atomic_write(target, f"content-{index}\n")
                except BaseException as exc:  # noqa: BLE001 - recorded for assertion
                    with lock:
                        failures.append(exc)
                else:
                    with lock:
                        successes.append(index)

            threads = [
                threading.Thread(target=attempt, args=(i,)) for i in range(workers)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10)

            self.assertEqual(len(successes), 1, (successes, failures))
            self.assertEqual(len(failures), workers - 1)
            self.assertTrue(all(isinstance(exc, OverwriteError) for exc in failures))
            self.assertEqual(
                target.read_text(encoding="utf-8"), f"content-{successes[0]}\n"
            )
            self.assertEqual(
                sorted(p.name for p in target.parent.iterdir()), ["note.md"]
            )

    def test_atomic_write_rejects_symlinked_target_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "outside"
            outside.mkdir()
            vault = root / "vault"
            vault.mkdir()
            (vault / "adr").symlink_to(outside, target_is_directory=True)
            target = vault / "adr" / "note.md"
            with self.assertRaises(OSError):
                atomic_write(target, "escaped\n")
            self.assertEqual(list(outside.iterdir()), [])

    def test_atomic_write_force_replaces_symlink_without_following(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "outside.txt"
            outside.write_text("SECRET\n", encoding="utf-8")
            target = root / "vault" / "adr" / "note.md"
            target.parent.mkdir(parents=True)
            target.symlink_to(outside)
            with self.assertRaises(OverwriteError):
                atomic_write(target, "normal\n")
            self.assertEqual(outside.read_text(encoding="utf-8"), "SECRET\n")
            atomic_write(target, "replaced\n", force=True)
            self.assertFalse(target.is_symlink())
            self.assertEqual(target.read_text(encoding="utf-8"), "replaced\n")
            self.assertEqual(outside.read_text(encoding="utf-8"), "SECRET\n")


# ---------------------------------------------------------------------------
# CLI input sources
# ---------------------------------------------------------------------------


class InputSourceCliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.vault = self.tmp / "vault"

    def tearDown(self):
        self._tmp.cleanup()

    def assert_heuristic_result(self, proc, *, kind="adr"):
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["ok"])
        self.assertEqual(data["kind"], kind)
        self.assertEqual(data["source"], "heuristic")
        self.assertIsNone(data["model"])
        self.assertTrue(data["dry_run"])
        self.assertFalse(data["written"])
        return data

    def test_text_source(self):
        proc = run_cli(
            ["--no-llm", "--dry-run", "--json", "--vault", str(self.vault), "--text", RU_ADR]
        )
        data = self.assert_heuristic_result(proc)
        self.assertIn("transactional outbox", data["summary"])
        self.assertFalse(self.vault.exists())

    def test_file_source_and_dash_stdin(self):
        transcript = self.tmp / "dictation.txt"
        transcript.write_text(EN_PROJECT, encoding="utf-8")
        proc = run_cli(
            ["--no-llm", "--dry-run", "--json", "--vault", str(self.vault), "--file", str(transcript)]
        )
        data = self.assert_heuristic_result(proc, kind="project")
        self.assertIn("Python", data["bullets"][0])

        proc_dash = run_cli(
            ["--no-llm", "--dry-run", "--json", "--vault", str(self.vault), "--file", "-"],
            stdin_text=EN_ADR,
        )
        data_dash = self.assert_heuristic_result(proc_dash)
        self.assertIn("SQLite FTS5", data_dash["summary"])
        self.assertEqual(len(data_dash["bullets"]), 2)
        self.assertNotEqual(data_dash["slug"], data["slug"])

    def test_stdin_source(self):
        proc = run_cli(
            ["--no-llm", "--dry-run", "--json", "--vault", str(self.vault)],
            stdin_text=EN_CONTRACT,
        )
        data = self.assert_heuristic_result(proc, kind="contract")
        self.assertIn("HMAC", data["summary"] + " ".join(data["bullets"]))

    def test_clipboard_source_uses_pbpaste(self):
        fake_bin = self.tmp / "fake-bin"
        fake_bin.mkdir()
        clip_file = fake_bin / "clipboard.txt"
        clip_file.write_text(RU_ADR, encoding="utf-8")
        make_executable(
            fake_bin / "pbpaste",
            '#!/bin/sh\ncat "$(dirname "$0")/clipboard.txt"\n',
        )
        env = {"PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"}
        proc = run_cli(
            ["--no-llm", "--dry-run", "--json", "--vault", str(self.vault), "--clipboard"],
            env=env,
        )
        data = self.assert_heuristic_result(proc)
        self.assertIn("transactional outbox", data["summary"])

    def test_clipboard_missing_pbpaste_errors(self):
        empty_bin = self.tmp / "empty-bin"
        empty_bin.mkdir()
        proc = run_cli(
            ["--no-llm", "--dry-run", "--vault", str(self.vault), "--clipboard"],
            env={"PATH": str(empty_bin)},
        )
        self.assertEqual(proc.returncode, 1)
        self.assertIn("pbpaste", proc.stderr)
        self.assertEqual(proc.stdout, "")

    def test_missing_file_errors(self):
        proc = run_cli(
            [
                "--no-llm",
                "--dry-run",
                "--vault",
                str(self.vault),
                "--file",
                str(self.tmp / "nope.txt"),
            ]
        )
        self.assertEqual(proc.returncode, 1)
        self.assertIn("cannot read transcript file", proc.stderr)
        self.assertEqual(proc.stdout, "")

    def test_empty_transcript_errors(self):
        for args, stdin_text in (
            (["--text", "   "], None),
            ([], ""),
            ([], "   \n\t "),
        ):
            with self.subTest(args=args, stdin_text=stdin_text):
                proc = run_cli(
                    ["--no-llm", "--dry-run", "--vault", str(self.vault), *args],
                    stdin_text=stdin_text,
                )
                self.assertEqual(proc.returncode, 1)
                self.assertIn("transcript is empty", proc.stderr)

    def test_help_and_version(self):
        proc = run_cli(["--help"])
        self.assertEqual(proc.returncode, 0)
        for flag in ("--text", "--file", "--clipboard", "--llm-url", "--model", "--no-llm", "--dry-run", "--json", "--force", "--sync"):
            self.assertIn(flag, proc.stdout)
        proc_v = run_cli(["--version"])
        self.assertEqual(proc_v.returncode, 0)
        self.assertIn("kb-voice 0.1.0", proc_v.stdout)

    def test_mutually_exclusive_sources(self):
        proc = run_cli(
            ["--no-llm", "--text", "x", "--file", "y", "--vault", str(self.vault)]
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("not allowed with argument", proc.stderr)


# ---------------------------------------------------------------------------
# Dry-run, write, force protection, frontmatter
# ---------------------------------------------------------------------------


class DryRunAndWriteTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.vault = make_vault(self.tmp)

    def tearDown(self):
        self._tmp.cleanup()

    def test_dry_run_creates_no_files_and_prints_markdown(self):
        fresh_vault = self.tmp / "fresh-vault"
        proc = run_cli(
            ["--no-llm", "--dry-run", "--json", "--vault", str(fresh_vault), "--text", RU_ADR]
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["dry_run"])
        self.assertFalse(data["written"])
        self.assertFalse(data["existing"])
        self.assertFalse(fresh_vault.exists())
        self.assertTrue(data["path"].startswith(str(fresh_vault.resolve())))
        self.assertEqual(data["source"], "heuristic")
        self.assertTrue(data["markdown"].startswith("---\nid: adr/"))

        proc_md = run_cli(
            ["--no-llm", "--dry-run", "--vault", str(fresh_vault), "--text", RU_ADR]
        )
        self.assertEqual(proc_md.returncode, 0, proc_md.stderr)
        self.assertEqual(proc_md.stdout, data["markdown"])
        self.assertEqual(proc_md.stderr, "")
        self.assertFalse(fresh_vault.exists())

    def test_write_creates_valid_local_kb_note(self):
        dry = run_cli(
            ["--no-llm", "--dry-run", "--json", "--vault", str(self.vault), "--text", RU_ADR]
        )
        self.assertEqual(dry.returncode, 0, dry.stderr)
        expected = json.loads(dry.stdout)

        proc = run_cli(
            ["--no-llm", "--json", "--vault", str(self.vault), "--text", RU_ADR]
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["ok"])
        self.assertTrue(data["written"])
        self.assertFalse(data["dry_run"])
        self.assertFalse(data["existing"])
        self.assertEqual(data["uri"], f"kb://{data['id']}")
        self.assertEqual(data["relative_path"], f"adr/{data['slug']}.md")
        target = self.vault / "adr" / f"{data['slug']}.md"
        self.assertEqual(Path(data["path"]), target.resolve())
        self.assertTrue(target.is_file())
        self.assertEqual(target.read_text(encoding="utf-8"), data["markdown"])
        self.assertEqual(target.read_text(encoding="utf-8"), expected["markdown"])
        self.assertEqual(sorted(p.name for p in target.parent.iterdir()), [target.name])

        fm, body, order = parse_frontmatter(target.read_text(encoding="utf-8"))
        self.assertEqual(
            order,
            ["id", "kind", "title", "projects", "tags", "status", "summary"],
        )
        self.assertEqual(fm["id"], f"adr/{data['slug']}")
        self.assertEqual(fm["kind"], "adr")
        self.assertEqual(json.loads(fm["title"]), data["title"])
        self.assertEqual(parse_flow_list(fm["projects"]), ["orders-api"])
        self.assertEqual(parse_flow_list(fm["tags"]), data["tags"])
        self.assertEqual(fm["status"], "active")
        self.assertEqual(json.loads(fm["summary"]), data["summary"])
        self.assertTrue(body.startswith("## Decision\n- "))
        self.assertEqual(
            [line for line in body.splitlines() if line.startswith("- ")],
            [f"- {b}" for b in data["bullets"]],
        )

    def test_write_english_contract_note(self):
        proc = run_cli(
            ["--no-llm", "--vault", str(self.vault), "--text", EN_CONTRACT]
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(proc.stdout.startswith("Wrote kb://contracts/"))
        files = list((self.vault / "contracts").glob("*.md"))
        self.assertEqual(len(files), 1)
        fm, body, _ = parse_frontmatter(files[0].read_text(encoding="utf-8"))
        self.assertEqual(fm["kind"], "contract")
        self.assertEqual(parse_flow_list(fm["projects"]), ["orders-api", "billing-worker"])
        self.assertTrue(body.startswith("## Boundary\n- "))

    def test_write_gotcha_frontmatter_includes_cue(self):
        proc = run_cli(
            ["--no-llm", "--json", "--vault", str(self.vault), "--text", RU_GOTCHA]
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["kind"], "gotcha")
        target = self.vault / "gotchas" / f"{data['slug']}.md"
        self.assertTrue(target.is_file())
        fm, _, order = parse_frontmatter(target.read_text(encoding="utf-8"))
        self.assertTrue(fm["id"].startswith("gotchas/"))
        self.assertIn("cue", order)
        self.assertNotIn("evidence", order)
        self.assertIsNotNone(data["cue"])
        self.assertEqual(json.loads(fm["cue"]), data["cue"])

    def test_existing_note_refused_without_force(self):
        first = run_cli(["--no-llm", "--vault", str(self.vault), "--text", EN_ADR])
        self.assertEqual(first.returncode, 0, first.stderr)
        target = next((self.vault / "adr").glob("*.md"))
        target.write_text("SENTINEL\n", encoding="utf-8")

        second = run_cli(["--no-llm", "--vault", str(self.vault), "--text", EN_ADR])
        self.assertEqual(second.returncode, 1)
        self.assertIn("already exists", second.stderr)
        self.assertIn("--force", second.stderr)
        self.assertEqual(second.stdout, "")
        self.assertEqual(target.read_text(encoding="utf-8"), "SENTINEL\n")

        second_json = run_cli(
            ["--no-llm", "--json", "--vault", str(self.vault), "--text", EN_ADR]
        )
        self.assertEqual(second_json.returncode, 1)
        self.assertIn("already exists", second_json.stderr)
        self.assertEqual(target.read_text(encoding="utf-8"), "SENTINEL\n")

    def test_force_overwrites_existing_note(self):
        run_cli(["--no-llm", "--vault", str(self.vault), "--text", EN_ADR])
        target = next((self.vault / "adr").glob("*.md"))
        target.write_text("SENTINEL\n", encoding="utf-8")

        forced = run_cli(
            ["--no-llm", "--force", "--json", "--vault", str(self.vault), "--text", EN_ADR]
        )
        self.assertEqual(forced.returncode, 0, forced.stderr)
        data = json.loads(forced.stdout)
        self.assertTrue(data["written"])
        self.assertTrue(data["existing"])
        self.assertTrue(data["would_overwrite"])
        content = target.read_text(encoding="utf-8")
        self.assertNotEqual(content, "SENTINEL\n")
        self.assertEqual(content, data["markdown"])
        fm, _, _ = parse_frontmatter(content)
        self.assertEqual(fm["id"], f"adr/{data['slug']}")
        self.assertEqual(sorted(p.name for p in target.parent.iterdir()), [target.name])

    def test_dry_run_on_existing_note_does_not_write_or_fail(self):
        run_cli(["--no-llm", "--vault", str(self.vault), "--text", EN_ADR])
        target = next((self.vault / "adr").glob("*.md"))
        target.write_text("SENTINEL\n", encoding="utf-8")
        proc = run_cli(
            ["--no-llm", "--dry-run", "--json", "--vault", str(self.vault), "--text", EN_ADR]
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["dry_run"])
        self.assertFalse(data["written"])
        self.assertTrue(data["existing"])
        self.assertEqual(target.read_text(encoding="utf-8"), "SENTINEL\n")

    def test_vault_env_var_and_default(self):
        proc = run_cli(
            ["--no-llm", "--json", "--text", EN_ADR],
            env={"KB_VAULT_DIR": str(self.vault)},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(Path(data["path"]).is_file())
        self.assertTrue(data["path"].startswith(str(self.vault.resolve())))


# ---------------------------------------------------------------------------
# Mocked local OpenAI-compatible LLM server
# ---------------------------------------------------------------------------


class LLMServerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.vault = make_vault(self.tmp)

    def tearDown(self):
        self._tmp.cleanup()

    def test_llm_round_trip_dry_run(self):
        no_registry_vault = self.tmp / "no-registry-vault"
        with MockLLMServer(json.dumps(LLM_NOTE, ensure_ascii=False)) as server:
            proc = run_cli(
                [
                    "--text",
                    "Когда делаешь откат compose, он опять тянет latest, надо пиннить тег в .env",
                    "--llm-url",
                    server.url,
                    "--model",
                    "qwen-test",
                    "--vault",
                    str(no_registry_vault),
                    "--dry-run",
                    "--json",
                ]
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["ok"])
        self.assertTrue(data["dry_run"])
        self.assertFalse(data["written"])
        self.assertEqual(data["source"], "llm")
        self.assertEqual(data["model"], "qwen-test")
        self.assertEqual(data["kind"], "gotcha")
        self.assertEqual(data["slug"], "compose-rollback-image-tag")
        self.assertEqual(data["id"], "gotchas/compose-rollback-image-tag")
        self.assertEqual(data["uri"], "kb://gotchas/compose-rollback-image-tag")
        self.assertEqual(data["title"], LLM_NOTE["title"])
        self.assertEqual(data["summary"], LLM_NOTE["summary"])
        self.assertEqual(data["projects"], ["orders-api"])
        self.assertEqual(data["tags"], ["docker", "compose", "deploy"])
        self.assertEqual(data["bullets"], LLM_NOTE["bullets"])
        self.assertEqual(data["cue"], LLM_NOTE["cue"])
        self.assertEqual(data["evidence"], LLM_NOTE["evidence"])
        self.assertIn('cue: "', data["markdown"])
        self.assertIn('evidence: "', data["markdown"])
        self.assertIn("## Invariants\n- ", data["markdown"])
        self.assertFalse(no_registry_vault.exists())

        self.assertEqual(len(server.requests), 1)
        request = server.requests[0]
        self.assertEqual(request["path"], "/v1/chat/completions")
        self.assertEqual(request["headers"]["content-type"], "application/json")
        self.assertNotIn("authorization", request["headers"])
        body = request["body"]
        self.assertEqual(body["model"], "qwen-test")
        self.assertEqual(body["temperature"], 0)
        self.assertFalse(body["stream"])
        self.assertEqual(len(body["messages"]), 2)
        self.assertEqual(body["messages"][0]["role"], "system")
        self.assertIn("local-kb", body["messages"][0]["content"])
        self.assertIn("No local-kb project registry entries", body["messages"][0]["content"])
        self.assertIn("JSON", body["messages"][0]["content"])
        self.assertIn("bullets", body["messages"][0]["content"])
        self.assertEqual(body["messages"][1]["role"], "user")
        self.assertIn("откат compose", body["messages"][1]["content"])

    def test_llm_env_config_known_projects_and_bearer_token(self):
        env = {
            "KB_VOICE_LLM_URL": "http://127.0.0.1:1/wrong",
            "KB_VOICE_MODEL": "env-model",
            "KB_VOICE_API_KEY": "env-secret-token",
            "KB_VOICE_TIMEOUT": "15",
        }
        with MockLLMServer(json.dumps(LLM_NOTE, ensure_ascii=False)) as server:
            proc = run_cli(
                ["--text", "диктовка про orders-api", "--vault", str(self.vault), "--dry-run", "--json"],
                env={**env, "KB_VOICE_LLM_URL": server.url},
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["model"], "env-model")
        request = server.requests[0]
        self.assertEqual(request["body"]["model"], "env-model")
        self.assertEqual(request["headers"]["authorization"], "Bearer env-secret-token")
        system_prompt = request["body"]["messages"][0]["content"]
        self.assertIn("orders-api", system_prompt)
        self.assertIn("billing-worker", system_prompt)

        # CLI flags override env values, including the API key.
        with MockLLMServer(json.dumps(LLM_NOTE, ensure_ascii=False)) as server2:
            proc2 = run_cli(
                [
                    "--text",
                    "диктовка",
                    "--llm-url",
                    server2.url,
                    "--model",
                    "cli-model",
                    "--api-key",
                    "cli-token",
                    "--vault",
                    str(self.vault),
                    "--dry-run",
                    "--json",
                ],
                env=env,
            )
        self.assertEqual(proc2.returncode, 0, proc2.stderr)
        self.assertEqual(json.loads(proc2.stdout)["model"], "cli-model")
        self.assertEqual(server2.requests[0]["body"]["model"], "cli-model")
        self.assertEqual(server2.requests[0]["headers"]["authorization"], "Bearer cli-token")

    def test_llm_round_trip_writes_note(self):
        with MockLLMServer(json.dumps(LLM_NOTE, ensure_ascii=False)) as server:
            proc = run_cli(
                [
                    "--text",
                    "rollback compose pulls latest again",
                    "--llm-url",
                    server.url,
                    "--vault",
                    str(self.vault),
                    "--json",
                ]
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["written"])
        self.assertFalse(data["dry_run"])
        self.assertEqual(data["relative_path"], "gotchas/compose-rollback-image-tag.md")
        target = self.vault / "gotchas" / "compose-rollback-image-tag.md"
        self.assertTrue(target.is_file())
        content = target.read_text(encoding="utf-8")
        self.assertEqual(content, data["markdown"])
        fm, body, order = parse_frontmatter(content)
        self.assertEqual(fm["id"], "gotchas/compose-rollback-image-tag")
        self.assertEqual(fm["kind"], "gotcha")
        self.assertEqual(json.loads(fm["title"]), LLM_NOTE["title"])
        self.assertEqual(parse_flow_list(fm["projects"]), ["orders-api"])
        self.assertEqual(parse_flow_list(fm["tags"]), ["docker", "compose", "deploy"])
        self.assertEqual(json.loads(fm["summary"]), LLM_NOTE["summary"])
        self.assertEqual(order, ["id", "kind", "title", "projects", "tags", "status", "summary", "cue", "evidence"])
        self.assertEqual(json.loads(fm["cue"]), LLM_NOTE["cue"])
        self.assertEqual(json.loads(fm["evidence"]), LLM_NOTE["evidence"])
        self.assertTrue(body.startswith("## Invariants\n- "))
        self.assertIn(f"- {LLM_NOTE['bullets'][0]}", body)
        self.assertEqual(len(server.requests), 1)

    def test_llm_normalizes_uppercase_underscore_slug(self):
        note = copy.deepcopy(LLM_NOTE)
        note["slug"] = "Compose_Rollback_Image_Tag"
        with MockLLMServer(json.dumps(note)) as server:
            proc = run_cli(
                ["--text", "x", "--llm-url", server.url, "--vault", str(self.vault), "--json"]
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["slug"], "compose-rollback-image-tag")
        self.assertEqual(data["relative_path"], "gotchas/compose-rollback-image-tag.md")

    def test_llm_fenced_json_response(self):
        fenced = "```json\n" + json.dumps(LLM_NOTE, ensure_ascii=False, indent=2) + "\n```"
        with MockLLMServer(fenced) as server:
            proc = run_cli(
                ["--text", "x", "--llm-url", server.url, "--vault", str(self.vault), "--dry-run", "--json"]
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["slug"], "compose-rollback-image-tag")

    def test_llm_content_parts_array_response(self):
        envelope = {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": json.dumps(LLM_NOTE)}],
                    },
                }
            ]
        }
        with MockLLMServer(envelope=envelope) as server:
            proc = run_cli(
                ["--text", "x", "--llm-url", server.url, "--vault", str(self.vault), "--dry-run", "--json"]
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["kind"], "gotcha")

    def test_parse_llm_content_units(self):
        self.assertEqual(parse_llm_content('{"a": 1}'), {"a": 1})
        self.assertEqual(
            parse_llm_content("```json\n{\"a\": 2}\n```"), {"a": 2}
        )
        self.assertEqual(
            parse_llm_content('Here is the note:\n{"a": 3}\nThanks!'), {"a": 3}
        )
        for content in ("not json at all", '{"a": 1', "```json\n{oops}\n```"):
            with self.subTest(content=content):
                with self.assertRaisesRegex(LLMError, "malformed JSON"):
                    parse_llm_content(content)
        with self.assertRaisesRegex(LLMError, "instead of an object"):
            parse_llm_content("[1, 2, 3]")
        with self.assertRaisesRegex(LLMError, "instead of an object"):
            parse_llm_content('"just a string"')
        with self.assertRaisesRegex(LLMError, "empty content"):
            parse_llm_content("   ")
        with self.assertRaisesRegex(LLMError, "not text"):
            parse_llm_content(None)

    def test_parse_llm_note_validation_units(self):
        note = parse_llm_note(json.dumps(LLM_NOTE))
        self.assertEqual(note.slug, "compose-rollback-image-tag")
        bad_cases = [
            ({k: v for k, v in LLM_NOTE.items() if k != "summary"}, "missing required field"),
            ({**LLM_NOTE, "kind": "note"}, "invalid kind"),
            ({**LLM_NOTE, "slug": "../../etc/passwd"}, "unsafe slug"),
            ({**LLM_NOTE, "summary": "S" * 241}, "max 240"),
            ({**LLM_NOTE, "bullets": ["Короче, просто перезапусти сервис"]}, "fluff"),
            ({**LLM_NOTE, "bullets": ["B" * 161]}, "max 160"),
            ({**LLM_NOTE, "bullets": []}, "at least one"),
            ({**LLM_NOTE, "tags": []}, "at least one"),
        ]
        for raw, expected in bad_cases:
            with self.subTest(expected=expected, raw_keys=list(raw.keys())):
                with self.assertRaisesRegex(NoteValidationError, expected):
                    parse_llm_note(json.dumps(raw))

    def test_extract_message_content_units(self):
        self.assertEqual(
            _extract_message_content({"choices": [{"message": {"content": "hi"}}]}), "hi"
        )
        self.assertEqual(
            _extract_message_content(
                {"choices": [{"message": {"content": [{"text": "a"}, {"text": "b"}]}}]}
            ),
            "ab",
        )
        for envelope, expected in (
            ({}, "no choices"),
            ({"choices": []}, "no choices"),
            ({"choices": ["x"]}, "not an object"),
            ({"choices": [{}]}, "no message"),
            ({"choices": [{"message": {"content": None}}]}, "not text"),
            ([], "non-object"),
        ):
            with self.subTest(envelope=envelope):
                with self.assertRaisesRegex(LLMError, expected):
                    _extract_message_content(envelope)

    def test_malformed_json_from_server_fails_cleanly(self):
        bad_contents = [
            ("not json at all", "malformed JSON"),
            ('{"kind": "adr", "slug": "x"', "malformed JSON"),
            ("```json\n{oops}\n```", "malformed JSON"),
            ("[1, 2, 3]", "instead of an object"),
            ("   ", "empty content"),
        ]
        with MockLLMServer() as server:
            for index, (content, expected) in enumerate(bad_contents):
                server.content = content
                vault = self.tmp / f"bad-vault-{index}"
                with self.subTest(content=content):
                    proc = run_cli(
                        [
                            "--text",
                            "some dictation",
                            "--llm-url",
                            server.url,
                            "--vault",
                            str(vault),
                            "--json",
                        ]
                    )
                    self.assertEqual(proc.returncode, 1)
                    self.assertIn(expected, proc.stderr)
                    self.assertNotIn("Traceback", proc.stderr)
                    self.assertEqual(proc.stdout, "")
                    self.assertFalse(vault.exists())

    def test_invalid_extracted_note_fails_without_writing(self):
        bad_notes = [
            ({**LLM_NOTE, "slug": "../../etc/passwd"}, "unsafe slug"),
            ({**LLM_NOTE, "slug": "a/b"}, "unsafe slug"),
            ({**LLM_NOTE, "bullets": ["Короче, надо деплоить"]}, "fluff"),
            ({**LLM_NOTE, "bullets": ["x" * 161]}, "max 160"),
            ({**LLM_NOTE, "summary": "s" * 241}, "max 240"),
            ({**LLM_NOTE, "kind": "note"}, "invalid kind"),
            ({**LLM_NOTE, "tags": []}, "at least one"),
            ({k: v for k, v in LLM_NOTE.items() if k != "title"}, "missing required field"),
        ]
        with MockLLMServer() as server:
            for index, (note, expected) in enumerate(bad_notes):
                server.content = json.dumps(note, ensure_ascii=False)
                vault = self.tmp / f"invalid-vault-{index}"
                with self.subTest(expected=expected, index=index):
                    proc = run_cli(
                        [
                            "--text",
                            "dictation",
                            "--llm-url",
                            server.url,
                            "--vault",
                            str(vault),
                            "--json",
                        ]
                    )
                    self.assertEqual(proc.returncode, 1)
                    self.assertIn(expected, proc.stderr)
                    self.assertNotIn("Traceback", proc.stderr)
                    self.assertEqual(proc.stdout, "")
                    self.assertFalse(vault.exists())

    def test_llm_slug_traversal_attempt_never_escapes_vault(self):
        note = copy.deepcopy(LLM_NOTE)
        note["slug"] = "../../../tmp/evil"
        with MockLLMServer(json.dumps(note)) as server:
            proc = run_cli(
                [
                    "--text",
                    "dictation",
                    "--llm-url",
                    server.url,
                    "--vault",
                    str(self.vault),
                    "--force",
                ]
            )
        self.assertEqual(proc.returncode, 1)
        self.assertIn("unsafe slug", proc.stderr)
        self.assertEqual(list(self.vault.rglob("*.md")), [])

    def test_http_and_envelope_errors(self):
        with MockLLMServer() as server:
            server.status = 500
            server.raw_body = b'{"error": "echoed transcript SECRET-KEY"}'
            proc = run_cli(
                ["--text", "x", "--llm-url", server.url, "--vault", str(self.vault), "--dry-run"]
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("HTTP 500", proc.stderr)
            self.assertIn("Internal Server Error", proc.stderr)
            self.assertNotIn("echoed transcript", proc.stderr)
            self.assertNotIn("SECRET-KEY", proc.stderr)

            server.status = 200
            server.raw_body = b"<html>not json</html>"
            proc = run_cli(
                ["--text", "x", "--llm-url", server.url, "--vault", str(self.vault), "--dry-run"]
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("malformed JSON envelope", proc.stderr)

            server.raw_body = None
            server.envelope = {"choices": []}
            proc = run_cli(
                ["--text", "x", "--llm-url", server.url, "--vault", str(self.vault), "--dry-run"]
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("no choices", proc.stderr)

            server.envelope = {
                "choices": [{"message": {"content": None}}]
            }
            proc = run_cli(
                ["--text", "x", "--llm-url", server.url, "--vault", str(self.vault), "--dry-run"]
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("content is missing or not text", proc.stderr)

    def test_invalid_llm_urls_rejected_before_request(self):
        for url in (
            "file:///etc/passwd",
            "ftp://127.0.0.1/v1/chat/completions",
            "127.0.0.1:8080/v1/chat/completions",
            "//127.0.0.1:8080/v1/chat/completions",
            "http://",
            "https://",
        ):
            with self.subTest(url=url):
                proc = run_cli(
                    [
                        "--text",
                        "x",
                        "--llm-url",
                        url,
                        "--vault",
                        str(self.vault),
                        "--dry-run",
                    ]
                )
                self.assertEqual(proc.returncode, 1)
                self.assertIn("invalid LLM URL", proc.stderr)
                self.assertNotIn("Traceback", proc.stderr)
                self.assertEqual(proc.stdout, "")

    def test_llm_redirect_is_refused_without_leaking_auth(self):
        with MockLLMServer(json.dumps(LLM_NOTE)) as target:
            with MockLLMServer(json.dumps(LLM_NOTE)) as redirector:
                redirector.status = 302
                redirector.location = target.url
                for status in (301, 302, 303, 307, 308):
                    redirector.status = status
                    with self.subTest(status=status):
                        proc = run_cli(
                            [
                                "--text",
                                "x",
                                "--llm-url",
                                redirector.url,
                                "--api-key",
                                "top-secret-token",
                                "--vault",
                                str(self.vault),
                                "--dry-run",
                            ]
                        )
                        self.assertEqual(proc.returncode, 1)
                        self.assertIn(f"HTTP {status}", proc.stderr)
                        self.assertNotIn("Traceback", proc.stderr)
                        self.assertNotIn("top-secret-token", proc.stderr)
                        self.assertEqual(target.requests, [])

    def test_unreachable_endpoint_fails_cleanly(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        proc = run_cli(
            [
                "--text",
                "x",
                "--llm-url",
                url,
                "--timeout",
                "2",
                "--vault",
                str(self.vault),
                "--json",
            ]
        )
        self.assertEqual(proc.returncode, 1)
        self.assertIn("LLM request", proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)
        self.assertFalse((self.vault / "gotchas").exists())

    def test_invalid_timeout_env_and_flag(self):
        with MockLLMServer(json.dumps(LLM_NOTE)) as server:
            proc = run_cli(
                ["--text", "x", "--llm-url", server.url, "--vault", str(self.vault), "--dry-run"],
                env={"KB_VOICE_TIMEOUT": "soon"},
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("invalid KB_VOICE_TIMEOUT", proc.stderr)
            proc2 = run_cli(
                ["--text", "x", "--llm-url", server.url, "--timeout", "0", "--vault", str(self.vault), "--dry-run"]
            )
            self.assertEqual(proc2.returncode, 1)
            self.assertIn("timeout must be positive", proc2.stderr)
            self.assertEqual(server.requests, [])

    def test_build_request_payload_shape(self):
        payload = build_request_payload("привет", model="m", known_projects=["orders-api"])
        self.assertEqual(payload["model"], "m")
        self.assertEqual(payload["temperature"], 0)
        self.assertFalse(payload["stream"])
        self.assertEqual([m["role"] for m in payload["messages"]], ["system", "user"])
        self.assertIn("orders-api", payload["messages"][0]["content"])
        self.assertEqual(payload["messages"][1]["content"], "привет")


# ---------------------------------------------------------------------------
# Optional --sync integration
# ---------------------------------------------------------------------------


class SyncTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.vault = make_vault(self.tmp)

    def tearDown(self):
        self._tmp.cleanup()

    def make_fake_kb(self, *, exit_code: int = 0, stderr: str = ""):
        fake_bin = self.tmp / f"fake-bin-{exit_code}-{len(list(self.tmp.iterdir()))}"
        fake_bin.mkdir()
        log = fake_bin / "args.log"
        env_log = fake_bin / "env.log"
        script = (
            "#!/bin/sh\n"
            f"printf '%s\\n' \"$@\" > '{log}'\n"
            f"printf '%s' \"$KB_VAULT_DIR\" > '{env_log}'\n"
            + (f"echo '{stderr}' >&2\n" if stderr else "")
            + ("echo 'Synced vault: ok'\n" if exit_code == 0 else "")
            + f"exit {exit_code}\n"
        )
        make_executable(fake_bin / "kb", script)
        return fake_bin, log, env_log

    def test_sync_runs_kb_when_on_path(self):
        fake_bin, log, env_log = self.make_fake_kb()
        proc = run_cli(
            ["--no-llm", "--sync", "--json", "--vault", str(self.vault), "--text", EN_ADR],
            env={"PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["written"])
        self.assertTrue(data["synced"])
        self.assertTrue(data["sync"]["requested"])
        self.assertTrue(data["sync"]["ran"])
        self.assertFalse(data["sync"]["skipped"])
        self.assertEqual(data["sync"]["command"][0], str(fake_bin / "kb"))
        self.assertEqual(data["sync"]["command"][1:], ["sync", "--vault", str(self.vault.resolve())])
        self.assertEqual(data["sync"]["stdout"], "Synced vault: ok")
        self.assertEqual(log.read_text(encoding="utf-8").splitlines(), ["sync", "--vault", str(self.vault.resolve())])
        self.assertEqual(env_log.read_text(encoding="utf-8"), str(self.vault.resolve()))
        self.assertEqual(proc.stderr, "")

    def test_sync_plain_output(self):
        fake_bin, _, _ = self.make_fake_kb()
        proc = run_cli(
            ["--no-llm", "--sync", "--vault", str(self.vault), "--text", EN_ADR],
            env={"PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Wrote kb://adr/", proc.stdout)
        self.assertIn("Synced vault: ok", proc.stdout)
        self.assertEqual(proc.stderr, "")

    def test_sync_skipped_when_kb_missing(self):
        empty_bin = self.tmp / "empty-bin"
        empty_bin.mkdir()
        proc = run_cli(
            ["--no-llm", "--sync", "--json", "--vault", str(self.vault), "--text", EN_ADR],
            env={"PATH": str(empty_bin)},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["written"])
        self.assertFalse(data["synced"])
        self.assertTrue(data["sync"]["requested"])
        self.assertFalse(data["sync"]["ran"])
        self.assertTrue(data["sync"]["skipped"])
        self.assertEqual(data["sync"]["reason"], "kb not found on PATH")

        proc_plain = run_cli(
            ["--no-llm", "--sync", "--force", "--vault", str(self.vault), "--text", EN_ADR],
            env={"PATH": str(empty_bin)},
        )
        self.assertEqual(proc_plain.returncode, 0, proc_plain.stderr)
        self.assertIn("--sync skipped: kb not found on PATH", proc_plain.stderr)

    def test_sync_failure_reports_error_but_keeps_written_note(self):
        fake_bin, _, _ = self.make_fake_kb(exit_code=3, stderr="index lock busy")
        proc = run_cli(
            ["--no-llm", "--sync", "--json", "--vault", str(self.vault), "--text", EN_ADR],
            env={"PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"},
        )
        self.assertEqual(proc.returncode, 1)
        self.assertIn("kb sync exited with code 3", proc.stderr)
        self.assertIn("index lock busy", proc.stderr)
        self.assertEqual(proc.stdout, "")
        self.assertEqual(len(list((self.vault / "adr").glob("*.md"))), 1)

    def test_sync_skipped_on_dry_run(self):
        fake_bin, log, _ = self.make_fake_kb()
        proc = run_cli(
            ["--no-llm", "--dry-run", "--sync", "--json", "--vault", str(self.vault), "--text", EN_ADR],
            env={"PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["dry_run"])
        self.assertFalse(data["written"])
        self.assertTrue(data["sync"]["requested"])
        self.assertTrue(data["sync"]["skipped"])
        self.assertEqual(data["sync"]["reason"], "dry-run")
        self.assertFalse(data["synced"])
        self.assertFalse(log.exists())
        self.assertFalse((self.vault / "adr").exists())

    def test_sync_not_requested_by_default(self):
        proc = run_cli(
            ["--no-llm", "--dry-run", "--json", "--vault", str(self.vault), "--text", EN_ADR]
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertFalse(data["synced"])
        self.assertFalse(data["sync"]["requested"])
        self.assertFalse(data["sync"]["ran"])
        self.assertFalse(data["sync"]["skipped"])
        self.assertIsNone(data["sync"]["reason"])


if __name__ == "__main__":
    unittest.main()
