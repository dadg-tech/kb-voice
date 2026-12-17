"""Command-line entry point for kb-voice."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence, TextIO

from . import __version__
from .errors import InputError, KBVoiceError, OverwriteError, SyncError
from .heuristic import heuristic_extract
from .llm import (
    DEFAULT_LLM_URL,
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT,
    extract_with_llm,
)
from .note import (
    Note,
    atomic_write,
    build_note,
    discover_projects,
    render_markdown,
    resolve_note_path,
)

DEFAULT_VAULT = "~/kb-vault"
DEFAULT_SYNC_TIMEOUT = 120.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kb-voice",
        description=(
            "Turn local voice dictation (RU/EN) into a concise /no-prose local-kb note. "
            "Reads text from --text, --file, --clipboard, or stdin; extracts with a local "
            "OpenAI-compatible LLM by default, or deterministically with --no-llm."
        ),
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="Dictated transcript as a string.")
    source.add_argument(
        "--file", metavar="PATH", help="Read transcript from a file ('-' reads stdin)."
    )
    source.add_argument(
        "--clipboard",
        action="store_true",
        help="Read transcript from the macOS clipboard via pbpaste.",
    )
    parser.add_argument(
        "--vault",
        metavar="DIR",
        help=(
            "local-kb vault root (env KB_VAULT_DIR, default: ~/kb-vault). "
            "Note path: <vault>/<kind-dir>/<slug>.md"
        ),
    )

    llm = parser.add_argument_group("LLM extraction")
    llm.add_argument(
        "--no-llm",
        action="store_true",
        help="Use deterministic offline heuristic structuring instead of an LLM.",
    )
    llm.add_argument(
        "--llm-url",
        metavar="URL",
        help=(
            "OpenAI-compatible chat completions URL (env KB_VOICE_LLM_URL, "
            f"default: {DEFAULT_LLM_URL})"
        ),
    )
    llm.add_argument(
        "--model",
        metavar="NAME",
        help=(
            "Model name sent to the endpoint (env KB_VOICE_MODEL, "
            f"default: {DEFAULT_MODEL})"
        ),
    )
    llm.add_argument(
        "--api-key",
        metavar="TOKEN",
        help="Optional Bearer token for the endpoint (env KB_VOICE_API_KEY).",
    )
    llm.add_argument(
        "--timeout",
        type=float,
        metavar="SECONDS",
        help=(
            "LLM request timeout in seconds (env KB_VOICE_TIMEOUT, "
            f"default: {DEFAULT_TIMEOUT:g})"
        ),
    )

    output = parser.add_argument_group("output and vault")
    output.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the note without writing it to the vault.",
    )
    output.add_argument(
        "--json",
        action="store_true",
        help="Emit a machine-readable JSON result.",
    )
    output.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing note at <vault>/<kind-dir>/<slug>.md.",
    )
    output.add_argument(
        "--sync",
        action="store_true",
        help="Run `kb sync --vault <vault>` after writing when `kb` is on PATH.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def _resolve_vault(args: argparse.Namespace, env: Mapping[str, str]) -> Path:
    raw = args.vault or env.get("KB_VAULT_DIR") or DEFAULT_VAULT
    return Path(os.path.expanduser(raw)).resolve()


def _resolve_timeout(args: argparse.Namespace, env: Mapping[str, str]) -> float:
    if args.timeout is not None:
        timeout = args.timeout
    else:
        raw = env.get("KB_VOICE_TIMEOUT", "").strip()
        if not raw:
            timeout = DEFAULT_TIMEOUT
        else:
            try:
                timeout = float(raw)
            except ValueError as exc:
                raise InputError(
                    f"invalid KB_VOICE_TIMEOUT value {raw!r}: expected a number of seconds"
                ) from exc
    if timeout <= 0:
        raise InputError(f"timeout must be positive, got {timeout:g}")
    return timeout


def _read_clipboard() -> str:
    pbpaste = shutil.which("pbpaste")
    if not pbpaste:
        raise InputError("--clipboard requires macOS `pbpaste` on PATH")
    try:
        proc = subprocess.run(
            [pbpaste], capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise InputError(f"failed to run pbpaste: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip()
        raise InputError(
            "pbpaste failed" + (f": {detail}" if detail else f" with code {proc.returncode}")
        )
    return proc.stdout


def read_transcript(args: argparse.Namespace, stdin: TextIO) -> str:
    """Read the transcript from the selected source (text, file, clipboard, or stdin)."""
    if args.text is not None:
        return args.text
    if args.file is not None:
        if args.file == "-":
            return stdin.read()
        path = Path(os.path.expanduser(args.file))
        try:
            return path.read_text(encoding="utf-8")
        except OSError as exc:
            reason = exc.strerror or str(exc)
            raise InputError(f"cannot read transcript file {path}: {reason}") from exc
        except UnicodeDecodeError as exc:
            raise InputError(f"transcript file {path} is not valid UTF-8") from exc
    if args.clipboard:
        return _read_clipboard()
    return stdin.read()


def run_kb_sync(
    vault: Path,
    *,
    env: Mapping[str, str] | None = None,
    timeout: float = DEFAULT_SYNC_TIMEOUT,
) -> dict[str, Any]:
    """Run ``kb sync --vault <vault>`` if ``kb`` is on PATH; otherwise report a skip."""
    kb_bin = shutil.which("kb")
    if not kb_bin:
        return {
            "requested": True,
            "ran": False,
            "skipped": True,
            "reason": "kb not found on PATH",
        }
    command = [kb_bin, "sync", "--vault", str(vault)]
    run_env = dict(os.environ if env is None else env)
    run_env.setdefault("KB_VAULT_DIR", str(vault))
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=run_env,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SyncError(f"kb sync failed to run: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise SyncError(
            f"kb sync exited with code {proc.returncode}" + (f": {detail}" if detail else "")
        )
    return {
        "requested": True,
        "ran": True,
        "skipped": False,
        "command": command,
        "returncode": proc.returncode,
        "stdout": (proc.stdout or "").strip(),
    }


def build_result(
    note: Note,
    *,
    vault: Path,
    source: str,
    model: str | None,
    markdown: str,
    dry_run: bool,
    written: bool,
    existing: bool,
    force: bool,
    sync: dict[str, Any],
) -> dict[str, Any]:
    path, relative = resolve_note_path(vault, note)
    return {
        "ok": True,
        "dry_run": dry_run,
        "written": written,
        "existing": existing,
        "would_overwrite": bool(existing and written and force),
        "kind": note.kind,
        "slug": note.slug,
        "id": note.id,
        "uri": note.uri,
        "path": str(path),
        "relative_path": relative,
        "title": note.title,
        "summary": note.summary,
        "projects": list(note.projects),
        "tags": list(note.tags),
        "bullets": list(note.bullets),
        "cue": note.cue,
        "evidence": note.evidence,
        "source": source,
        "model": model,
        "markdown": markdown,
        "synced": bool(sync.get("ran")),
        "sync": sync,
    }


def run(
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr
    env = os.environ if env is None else env

    try:
        transcript = read_transcript(args, stdin)
        if not isinstance(transcript, str) or not transcript.strip():
            raise InputError(
                "transcript is empty: pass --text, --file, --clipboard, or pipe text on stdin"
            )

        vault = _resolve_vault(args, env)
        known_projects = discover_projects(vault)

        if args.no_llm:
            raw = heuristic_extract(transcript, known_projects=known_projects)
            note = build_note(raw, slug_mode="strict")
            source = "heuristic"
            model: str | None = None
        else:
            llm_url = args.llm_url or env.get("KB_VOICE_LLM_URL") or DEFAULT_LLM_URL
            model = args.model or env.get("KB_VOICE_MODEL") or DEFAULT_MODEL
            api_key = (
                args.api_key if args.api_key is not None else env.get("KB_VOICE_API_KEY")
            )
            timeout = _resolve_timeout(args, env)
            note = extract_with_llm(
                transcript,
                llm_url=llm_url,
                model=model,
                api_key=api_key,
                timeout=timeout,
                known_projects=known_projects,
            )
            source = "llm"

        path, relative = resolve_note_path(vault, note)
        markdown = render_markdown(note)
        existing = path.exists()
        written = False

        if not args.dry_run:
            if existing and not args.force:
                raise OverwriteError(
                    f"note already exists: {path} (pass --force to overwrite)"
                )
            atomic_write(path, markdown, force=args.force)
            written = True

        if args.sync:
            if args.dry_run:
                sync: dict[str, Any] = {
                    "requested": True,
                    "ran": False,
                    "skipped": True,
                    "reason": "dry-run",
                }
            else:
                sync = run_kb_sync(vault, env=env)
        else:
            sync = {
                "requested": False,
                "ran": False,
                "skipped": False,
                "reason": None,
            }

        result = build_result(
            note,
            vault=vault,
            source=source,
            model=model,
            markdown=markdown,
            dry_run=args.dry_run,
            written=written,
            existing=existing,
            force=args.force,
            sync=sync,
        )
        # Keep relative_path consistent with the resolved write target.
        result["relative_path"] = relative

        if args.json:
            stdout.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        elif args.dry_run:
            stdout.write(markdown)
        else:
            stdout.write(f"Wrote {note.uri} -> {path}\n")
            if sync.get("ran") and sync.get("stdout"):
                stdout.write(f"{sync['stdout']}\n")
        if sync.get("requested") and sync.get("skipped") and not args.json:
            stderr.write(f"kb-voice: warning: --sync skipped: {sync.get('reason')}\n")
        return 0
    except KBVoiceError as exc:
        stderr.write(f"kb-voice: error: {exc}\n")
        return 1
    except OSError as exc:
        stderr.write(f"kb-voice: error: {exc}\n")
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    return run(argv)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
