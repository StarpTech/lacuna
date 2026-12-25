"""Unix-pipeable CLI for Lacuna (Zero-PyTorch ONNX + NumPy CRF by default).

Default mode (fail-fast check / block):
  echo 'smtp.login(user, "hunter2")' | lacuna
  -> Exits immediately with code 1 and prints a zero-raw-secret SHA-256 alert to stderr.
  -> If clean, passes text to stdout (unless -q/--quiet) and exits 0.

Redaction mode (-r / --redact):
  echo 'smtp.login(user, "hunter2") # dev' | lacuna --redact
  -> Prints surgically redacted text to stdout and exits 0 (ready to pipe into any LLM/tool).

Helper subcommands:
  lacuna download
  lacuna benchmark --suites fast --compare betterleaks,gitleaks
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from lacuna import Lacuna, __version__
from lacuna.taxonomy import ActionMode, PolicyConfig


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lacuna",
        description=(
            "100% pure-neural multilingual secret scanner & redactor (zero PyTorch required). "
            "By default, exits immediately (code 1) if any secret is detected. "
            "Pass --redact (-r) to output surgically redacted text (code 0)."
        ),
    )
    parser.add_argument("-V", "--version", action="version", version=f"lacuna {__version__}")
    parser.add_argument(
        "files",
        nargs="*",
        help="Optional file path(s) to scan. Reads from stdin when omitted (and --text is not set).",
    )
    parser.add_argument(
        "-r",
        "--redact",
        action="store_true",
        help="Redact detected secrets (<REDACTED_LABEL_N>) to stdout and exit 0 instead of blocking.",
    )
    parser.add_argument(
        "-t",
        "--text",
        default=None,
        help="Scan an inline text string directly instead of reading stdin or files.",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress passthrough stdout in check mode (exit code 0 if clean, 1 if secret detected).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON output (never includes raw secrets in audit findings).",
    )
    parser.add_argument(
        "--backend",
        default="onnx",
        choices=["onnx", "torch"],
        help="Inference backend (default: onnx — zero PyTorch, ~298 MB INT8 mmBERT-base, ~6-15ms CPU).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
        help="Device when using --backend torch (default: auto).",
    )
    parser.add_argument(
        "--onnx-file",
        default=None,
        help="Specific ONNX model filename inside model dir (e.g. model_int8.onnx or model.onnx).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional custom model/checkpoint directory (overrides LACUNA_MODEL_DIR / cache).",
    )
    parser.add_argument(
        "--context",
        default=None,
        help="Optional 1-line command context header (e.g. '$ git rev-parse HEAD') for short shell outputs.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Persistent warm NDJSON worker mode over stdin/stdout (loads model once, serves ~6-15ms scans).",
    )
    return parser


def _handle_download(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog="lacuna download",
        description="Pre-download SHA-256-verified model weights from Hugging Face Hub (default: leverage-computer/lacuna).",
    )
    p.add_argument("--repo", default=None, help="Hugging Face model repo ID (default: leverage-computer/lacuna; override via LACUNA_HF_REPO).")
    p.add_argument("--revision", default=None, help="Pinned git commit SHA or tag (default: pinned v10 commit).")
    p.add_argument("--variant", default="int8", choices=["int8", "fp32"], help="Weight variant to download (default: int8 ~308 MB).")
    p.add_argument("--dest", type=Path, default=None, help="Destination directory (default: ~/.cache/lacuna/v10_onnx).")
    args = p.parse_args(argv)
    from lacuna.onnx_crf_engine import download_model_bundle

    dest = download_model_bundle(repo_id=args.repo, revision=args.revision, target_dir=args.dest, variant=args.variant)
    print(f"[lacuna] Model bundle ready at {dest}")
    return 0


def _iter_inputs(args: argparse.Namespace) -> list[tuple[str, str]]:
    if args.text is not None:
        return [("<arg>", args.text)]
    if args.files:
        items: list[tuple[str, str]] = []
        for fstr in args.files:
            p = Path(fstr)
            if not p.is_file():
                print(f"[lacuna] Error: file not found: {fstr}", file=sys.stderr)
                raise SystemExit(2)
            items.append((fstr, p.read_text(encoding="utf-8", errors="replace")))
        return items
    if not sys.stdin.isatty():
        return [("<stdin>", sys.stdin.read())]
    print("Usage: echo '...' | lacuna [--redact]  (or pass file path(s) / --text / download / benchmark)", file=sys.stderr)
    raise SystemExit(2)


def _run_serve_loop(shield: Lacuna) -> int:
    sys.stdout.write(json.dumps({"ready": True, "version": __version__}, ensure_ascii=False) + "\n")
    sys.stdout.flush()

    redact_policy = PolicyConfig(mode=ActionMode.REDACT)
    block_policy = PolicyConfig(mode=ActionMode.BLOCK)

    for line in sys.stdin:
        trimmed = line.strip()
        if not trimmed:
            continue
        try:
            req = json.loads(trimmed)
        except Exception as exc:
            sys.stdout.write(json.dumps({"id": None, "error": f"invalid JSON request: {exc}"}) + "\n")
            sys.stdout.flush()
            continue

        if not isinstance(req, dict) or not isinstance(req.get("text"), str):
            req_id = req.get("id") if isinstance(req, dict) else None
            sys.stdout.write(json.dumps({"id": req_id, "error": "request must be an object with string field 'text'"}) + "\n")
            sys.stdout.flush()
            continue

        req_id = req.get("id")
        text = req["text"]
        is_block = req.get("mode") == "block"
        raw_ctx = req.get("context")
        context = raw_ctx if isinstance(raw_ctx, str) else None
        policy = block_policy if is_block else redact_policy

        try:
            dec = shield.scan(text, policy, context=context)
            findings = [asdict(f) for f in dec.audit_findings]
            if is_block and dec.action == "block":
                payload: dict[str, object] = {
                    "id": req_id,
                    "action": "block",
                    "blocked_reason": dec.blocked_reason,
                    "sanitized_text": "",
                    "latency_ms": dec.latency_ms,
                    "findings": findings,
                    "redaction_count": len(dec.spans),
                }
            else:
                payload = {
                    "id": req_id,
                    "action": dec.action,
                    "sanitized_text": dec.sanitized_text,
                    "latency_ms": dec.latency_ms,
                    "findings": findings,
                    "redaction_count": len(dec.spans),
                }
            sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        except Exception as exc:
            sys.stdout.write(json.dumps({"id": req_id, "error": str(exc)}, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    if raw_argv and raw_argv[0] == "download":
        return _handle_download(raw_argv[1:])

    if raw_argv and raw_argv[0] == "benchmark":
        repo_root = str(Path(__file__).resolve().parents[2])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from eval.run_benchmarks import run_cli

        run_cli(raw_argv[1:])
        return 0

    args = _build_parser().parse_args(raw_argv)
    if args.serve:
        shield = Lacuna(
            checkpoint_dir=args.checkpoint,
            backend=args.backend,
            device=args.device,
            onnx_file=args.onnx_file,
        )
        return _run_serve_loop(shield)

    inputs = _iter_inputs(args)

    shield = Lacuna(
        checkpoint_dir=args.checkpoint,
        backend=args.backend,
        device=args.device,
        onnx_file=args.onnx_file,
    )
    policy = PolicyConfig(mode=ActionMode.REDACT if args.redact else ActionMode.BLOCK)

    json_results: list[dict[str, object]] = []

    for source_name, content in inputs:
        dec = shield.scan(content, policy, context=args.context)

        # Default mode: fail-fast immediately on the first detected secret!
        if not args.redact and dec.action == "block":
            labels = sorted({f.label for f in dec.audit_findings}) or ["CONTEXTUAL_SECRET"]
            hashes = [f.secret_sha256_prefix for f in dec.audit_findings]
            if args.as_json:
                print(
                    json.dumps(
                        {
                            "source": source_name,
                            "action": "block",
                            "blocked_reason": dec.blocked_reason,
                            "latency_ms": dec.latency_ms,
                            "findings": [asdict(f) for f in dec.audit_findings],
                            "redaction_count": len(dec.spans),
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                )
            else:
                hash_info = f" sha256={','.join(hashes)}" if hashes else ""
                print(
                    f"[lacuna] BLOCKED ({source_name}): detected {', '.join(labels)}"
                    f"{hash_info} ({dec.latency_ms:.1f}ms)",
                    file=sys.stderr,
                )
            return 1

        # Clean input (in check mode) OR redacted input (in --redact mode)
        if args.as_json:
            json_results.append(
                {
                    "source": source_name,
                    "action": dec.action,
                    "sanitized_text": dec.sanitized_text,
                    "latency_ms": dec.latency_ms,
                    "findings": [asdict(f) for f in dec.audit_findings],
                    "redaction_count": len(dec.spans),
                }
            )
        elif not args.quiet:
            out_text = dec.sanitized_text if args.redact else content
            sys.stdout.write(out_text)
            if content.endswith("\n") and not out_text.endswith("\n"):
                sys.stdout.write("\n")

    if args.as_json:
        payload: object = json_results[0] if len(json_results) == 1 else json_results
        print(json.dumps(payload, indent=2, ensure_ascii=False))

    return 0


def _entrypoint() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    _entrypoint()
