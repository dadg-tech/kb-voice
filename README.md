# kb-voice

[![CI](https://github.com/TaWerKa111/kb-voice/actions/workflows/ci.yml/badge.svg)](https://github.com/TaWerKa111/kb-voice/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Turn local voice dictation (RU/EN) into a concise `/no-prose` [local-kb](https://github.com/TaWerKa111/local-kb) note.**

`kb-voice` sits between any dictation source — Handy/GigaAM, Whisper, clipboard, a file, or stdin — and your `local-kb` vault. It sends the messy spoken transcript to a local OpenAI-compatible chat completions endpoint with a strict JSON extraction prompt, validates the result against the `local-kb` note schema and no-prose rules, and writes one Markdown note to `<vault>/<kind-dir>/<slug>.md`. With `--no-llm` it works fully offline using deterministic RU/EN heuristics.

- **Zero third-party runtime dependencies** — Python 3.10+ standard library only (`urllib`, `json`, `argparse`, `unittest`).
- **Local by default** — default LLM endpoint is `http://127.0.0.1:8080/v1/chat/completions`; no telemetry.
- **Strict validation** — short bullets, no filler/narrative fluff, safe ASCII slugs, vault-escape prevention, atomic writes, refuse overwrite without `--force`.
- **`--no-llm` fallback** — deterministic structuring of Russian or English speech without any server running.

## Requirements

- Python **>= 3.10**
- A `local-kb` vault (`KB_VAULT_DIR`, default `~/kb-vault`)
- For default extraction: any local OpenAI-compatible `/v1/chat/completions` server (Qwen/MLX, Ollama, llama.cpp, LM Studio, handy-ru-mlx local-editor, etc.)
- Optional: `kb` on `PATH` to use `--sync`, and macOS `pbpaste` to use `--clipboard`

## Quickstart

Use the repo-local launcher — no install step required:

```bash
git clone https://github.com/TaWerKa111/kb-voice.git
cd kb-voice

export KB_VAULT_DIR=~/kb-vault
export KB_VOICE_LLM_URL=http://127.0.0.1:8080/v1/chat/completions
export KB_VOICE_MODEL=local-model

# Preview a note from text (no writes)
./bin/kb-voice --text "Короче, мы решили использовать transactional outbox вместо двойной записи в Postgres и Redis для orders-api." --dry-run

# Deterministic offline mode — no LLM server needed
./bin/kb-voice --no-llm --dry-run --text "The order events contract between orders-api and billing-worker uses an HMAC signature header."

# Read dictation from the macOS clipboard and write + index it
./bin/kb-voice --clipboard --sync --json
```

Optional editable install:

```bash
python3 -m pip install -e .
kb-voice --help
```

## Usage

```text
kb-voice [--text TEXT | --file PATH | --clipboard]
         [--vault DIR]
         [--no-llm] [--llm-url URL] [--model NAME] [--api-key TOKEN] [--timeout SECONDS]
         [--dry-run] [--json] [--force] [--sync]
```

### Input sources

| Source | How |
| --- | --- |
| `--text "..."` | Inline transcript. |
| `--file <path>` | Read UTF-8 transcript from a file; `--file -` reads stdin. |
| `--clipboard` | Read the macOS clipboard via `pbpaste`. |
| stdin | Pipe text with no source flag: `pbpaste \| kb-voice ...` or `kb-voice ... < note.txt`. |

Empty transcripts, unreadable files, and missing `pbpaste` fail cleanly with exit code `1`.

### Options and environment

| Flag | Environment | Default | Purpose |
| --- | --- | --- | --- |
| `--vault DIR` | `KB_VAULT_DIR` | `~/kb-vault` | `local-kb` vault root. |
| `--no-llm` | — | off | Deterministic offline structuring; no network calls. |
| `--llm-url URL` | `KB_VOICE_LLM_URL` | `http://127.0.0.1:8080/v1/chat/completions` | OpenAI-compatible chat completions endpoint. |
| `--model NAME` | `KB_VOICE_MODEL` | `local-model` | Model name sent in the request. |
| `--api-key TOKEN` | `KB_VOICE_API_KEY` | unset | Optional `Authorization: Bearer <token>` header. |
| `--timeout SECONDS` | `KB_VOICE_TIMEOUT` | `60` | LLM request timeout. |
| `--dry-run` | — | off | Validate and print the note; write nothing. |
| `--json` | — | off | Emit a machine-readable JSON result. |
| `--force` | — | off | Overwrite an existing note at the target path. |
| `--sync` | — | off | After writing, run `kb sync --vault <vault>` if `kb` is on `PATH`. |

CLI flags override environment variables.

### Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Success (including `--dry-run`, and `--sync` skipped because `kb` is not on `PATH`). |
| `1` | Input error, LLM/network error, malformed JSON, note validation error, overwrite refusal, or failed `kb sync`. |
| `2` | CLI usage error (for example, mutually exclusive input flags). |

On exit `1` nothing is written (unless the write already succeeded and `--sync` itself failed) and the error goes to stderr.

## Extraction modes

### Local LLM (default)

`kb-voice` POSTs an OpenAI-compatible chat completions request:

```json
{
  "model": "local-model",
  "messages": [
    {"role": "system", "content": "...strict local-kb extraction prompt..."},
    {"role": "user", "content": "<transcript>"}
  ],
  "temperature": 0,
  "stream": false
}
```

The system prompt asks for **only** one JSON object with these required fields:

| Field | Rules |
| --- | --- |
| `kind` | One of `adr`, `gotcha`, `contract`, `project`. |
| `slug` | Lowercase ASCII kebab-case, max 80 chars; transliterate Russian; no slashes/dots/spaces. |
| `title` | Short title in the transcript's language, max 120 chars. |
| `summary` | One crisp sentence, max 240 chars. |
| `projects` | Zero or more known `local-kb` project slugs from `<vault>/registry.yaml` (otherwise `[]`). |
| `tags` | 1–6 lowercase ASCII kebab-case topic tags. |
| `bullets` | 1–8 short factual bullets, each max 160 chars, one fact per bullet, no filler or markdown headings/fences. |

For `kind: "gotcha"` the model may also return optional `cue` (max 240 chars) and `evidence` (max 400 chars, only if stated in the transcript; never invented). Those become `cue:` / `evidence:` frontmatter fields.

The assistant content is parsed as JSON (a single surrounding ```json fence or leading/trailing commentary is tolerated); broken JSON, missing fields, wrong types, unsafe slugs, fluff, or over-limit text are rejected with a clear error. Cyrillic, uppercase, underscores, and spaces in slugs are normalized; path separators, dots, and traversal segments are rejected.

### Offline heuristic (`--no-llm`)

No server, no network, no model weights. Deterministic rules:

- Splits speech on sentence punctuation, newlines, and semicolons; strips RU/EN fillers (`эээ`, `эм`, `ну`, `короче`, `как бы`, `типа`, `uh`, `um`, `basically`, `you know`, `I mean`, `kind of`, …) and expands spoken abbreviations (`т.е.` → `то есть`, `e.g.` → `например`).
- Classifies kind by RU/EN keyword scores (`решили`/`decided` → `adr`; `откат`/`грабли`/`rollback`/`breaks`/`fails` → `gotcha`; `контракт`/`schema`/`payload`/`signature`/`hmac`/`between` → `contract`; default `project`).
- Derives a safe slug by transliterating Russian and slugifying the first bullet; wraps long clauses to ≤160 chars, caps bullets at 8, and picks topic tags from keyword patterns and `#hashtags`.
- Matches known registry project slugs (kebab, spaced, or underscored variants) from `<vault>/registry.yaml`.
- For gotchas, uses a trigger clause (`когда`/`если`/`после`/`when`/`if`/`after`/…) as `cue`, another bullet as `summary`, and extracts an explicit `evidence: …` clause if present.
- Preserves URLs, paths, commands, identifiers, and numbers verbatim.

The heuristic is intentionally simpler than an LLM: for long rambling dictation prefer the LLM mode.

## Output, validation, and `/no-prose` rules

A written note matches the `local-kb` vault layout and style:

```text
<vault>/
├── registry.yaml
├── adr/<slug>.md          # kind: adr       → "## Decision"
├── gotchas/<slug>.md      # kind: gotcha    → "## Invariants" (+ cue/evidence)
├── contracts/<slug>.md    # kind: contract  → "## Boundary"
└── projects/<slug>.md     # kind: project   → "## Invariants"
```

Example `kb-voice` output:

```markdown
---
id: gotchas/compose-rollback-image-tag
kind: gotcha
title: "Gotcha: Compose Rollback Pulls :latest Again"
projects: [orders-api]
tags: [docker, compose, deploy]
status: active
summary: "Pin API_IMAGE_TAG in .env before every compose up."
cue: "A Docker Compose rollback restores the old image, then compose up recreates it from :latest."
evidence: "deploy log: rollback to api:2026-03-rollback, then compose up recreated api from :latest"
---

## Invariants
- Set `API_IMAGE_TAG` to an immutable tag in `.env` before `docker compose up -d`.
- Never use `:latest` in production compose files.
```

Validation before any write:

- Frontmatter fields: `id: <kind-dir>/<slug>`, `kind`, `title`, `projects`, `tags`, `status: active`, `summary`; strings are JSON-quoted (valid YAML double-quoted scalars), identifiers are restricted to `[a-z0-9][a-z0-9._-]*`.
- Limits: title ≤120, summary ≤240, bullets 1–8 each ≤160 chars and single-line, tags ≥1, projects optional; no code fences, markdown headings, block quotes, or filler/narrative phrases in titles, summaries, cues, or bullets.
- Slug must match `^[a-z0-9]+(?:-[a-z0-9]+)*$` and is checked again when resolving the path: `<vault>/<kind-dir>/<slug>.md` must stay inside the resolved vault, including through symlinked kind directories. Escapes raise an error.
- Writes are atomic (temp file in the kind directory + `os.replace`) and refuse to overwrite an existing note unless `--force` is passed.
- `--dry-run` never creates the vault or any file; it prints the Markdown note (or JSON with `"markdown"`).

### JSON output

With `--json`, stdout is one object:

```json
{
  "ok": true,
  "dry_run": false,
  "written": true,
  "existing": false,
  "would_overwrite": false,
  "kind": "gotcha",
  "slug": "compose-rollback-image-tag",
  "id": "gotchas/compose-rollback-image-tag",
  "uri": "kb://gotchas/compose-rollback-image-tag",
  "path": "/abs/vault/gotchas/compose-rollback-image-tag.md",
  "relative_path": "gotchas/compose-rollback-image-tag.md",
  "title": "Gotcha: Compose Rollback Pulls :latest Again",
  "summary": "Pin API_IMAGE_TAG in .env before every compose up.",
  "projects": ["orders-api"],
  "tags": ["docker", "compose", "deploy"],
  "bullets": ["..."],
  "cue": "...",
  "evidence": "...",
  "source": "llm",
  "model": "local-model",
  "markdown": "---\nid: gotchas/...\n...",
  "synced": true,
  "sync": {
    "requested": true,
    "ran": true,
    "skipped": false,
    "command": ["/path/to/kb", "sync", "--vault", "/abs/vault"],
    "returncode": 0,
    "stdout": "Synced vault (...)"
  }
}
```

`source` is `"llm"` or `"heuristic"`; `cue`/`evidence` are `null` when not set. Without `--json`: `--dry-run` prints the bare Markdown note, and a write prints `Wrote kb://... -> /abs/path` (plus `kb sync` output when it ran).

## Integration with handy-ru-mlx

[handy-ru-mlx](https://github.com/TaWerKa111/handy-ru-mlx) gives you fully local RU/EN developer dictation on macOS (Handy + GigaAM-Multilingual-v2 + IT terminology hooks). `kb-voice` does not capture audio itself — it consumes the recognized text that Handy produces.

1. **Clipboard pipeline (recommended):** dictate with Handy, copy the recognized text (`pbpaste` reads the macOS clipboard), then:

   ```bash
   kb-voice --clipboard --sync
   ```

   Or pipe it directly:

   ```bash
   pbpaste | kb-voice --sync
   ```

2. **Reuse the handy-ru-mlx local-editor endpoint:** handy-ru-mlx runs an authenticated OpenAI-compatible server on `http://127.0.0.1:61966/v1/chat/completions`. Point `kb-voice` at it and pass the local token from `~/Library/Application Support/com.pais.handy/LocalEditor/local.json`:

   ```bash
   TOKEN=$(python3 -c 'import json, pathlib; print(json.loads((pathlib.Path.home()/"Library/Application Support/com.pais.handy/LocalEditor/local.json").read_text())["token"])')
   kb-voice --llm-url http://127.0.0.1:61966/v1/chat/completions --api-key "$TOKEN" --clipboard --sync
   ```

   Any other local OpenAI-compatible server works the same way via `KB_VOICE_LLM_URL` / `--llm-url`. If no server is running, use `--no-llm`.

3. **Stay offline:** `--no-llm --clipboard` needs neither a server nor a network.

## Integration with local-kb

- Uses the standard vault layout (`adr/`, `gotchas/`, `contracts/`, `projects/`) and frontmatter fields from `local-kb`.
- Reads project slugs from `<vault>/registry.yaml` (dependency-free regex scan of `slug:` entries) to guide the LLM prompt and heuristic project matching. Projects are never fabricated by the heuristic; the LLM is told to use only known slugs it sees mentioned.
- `--sync` runs `kb sync --vault <vault>` with `KB_VAULT_DIR` set to the vault. If `kb` is not on `PATH`, the note is still written and `--sync` is reported as skipped (JSON: `"synced": false`, `"sync": {"skipped": true, "reason": "kb not found on PATH"}`; plain mode prints a warning to stderr). If `kb sync` exits non-zero, the note stays on disk and `kb-voice` exits `1` with the error.
- `kb lint <note>` works on generated notes; gotchas without `cue`/`evidence` may still receive local-kb's normal warnings.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

The suite (`tests/test_kb_voice.py`, 73 tests) covers:

- RU/EN `--no-llm` structuring, filler removal, kind detection, project/tag detection, long-clause wrapping.
- A mocked local HTTP OpenAI-compatible server round-trip (request payload, system/user messages, model, API key header, fenced JSON, content-parts array, write).
- Malformed JSON, invalid envelopes, HTTP errors, unreachable endpoints, invalid timeout values, and invalid extracted notes (no file written, no traceback).
- Slug sanitization, transliteration, strict LLM slug normalization, traversal rejection, and symlink escape prevention.
- `--dry-run` (creates nothing), `--force` overwrite protection, atomic writes, valid `local-kb` frontmatter per kind.
- Input sources: `--text`, `--file`, `--file -`, stdin, mocked `pbpaste` (`--clipboard`), missing inputs, help/version.
- `--sync`: fake `kb` on `PATH` receives `sync --vault <vault>`, missing `kb` skip, sync failure handling, dry-run skip.

CI runs the same command on Python 3.11 and 3.12 (`.github/workflows/ci.yml`).

## Privacy

- **No telemetry, no analytics, no update checks.**
- **Network:** the only outbound request is the `POST` to the configured `--llm-url` (`KB_VOICE_LLM_URL`) when LLM mode is active. The default is loopback (`127.0.0.1`). `--no-llm` makes **zero** network requests.
- **Transcript handling:** the raw transcript is sent only to that endpoint in LLM mode; it is never logged, echoed to stderr, or stored. Only the validated note Markdown is written to the vault (via an atomic temp file in the same directory). Error messages report parsing/validation details, not transcript contents.
- **API key:** read from `--api-key` or `KB_VOICE_API_KEY` and sent only as a Bearer header to that endpoint; never printed or stored.
- **Filesystem:** only reads the selected transcript source, `<vault>/registry.yaml`, and writes the single target note (plus temp file in the same directory) inside the vault when not in `--dry-run`. No caches or history files are created.

## Limitations

- No audio capture/ASR: use Handy/GigaAM, Whisper, or another dictation tool to produce text first.
- One note per run; updating an existing note requires `--force` (no diff/merge).
- `--no-llm` heuristics are deliberately simple and English/Russian-focused; use an LLM for nuanced or long dictation.
- `registry.yaml` reading extracts project slugs only; it is not a general YAML parser.

## License

[MIT](LICENSE) © 2026 Gleb / TaWerKa111
