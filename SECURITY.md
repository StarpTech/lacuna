# Security Policy

## Security Guarantees by Design

Lacuna sits at the pre-inference boundary to guard prompts, file reads, shell outputs, and tool responses before they enter an AI agent session or reach an inference provider, with the smallest possible attack surface:

1. **Zero Open Ports & Zero-Egress Inference:** Lacuna is strictly a local CLI and in-process Python library—there is no HTTP server, no listening socket, and zero outbound network traffic once weights are cached locally.
2. **Fail-Fast Default (Safe by Default):** Running `lacuna` without `--redact` immediately halts with exit code **`1`** on the first detected secret and writes **nothing** to `stdout`, preventing shell pipes or CI steps from forwarding sensitive content.
3. **Zero Raw-Secret Logging:** Alerts on `stderr` and `--json` audit records produced by [cli.py](src/lacuna/cli.py) and [redactor.py](src/lacuna/redactor.py) **never** include raw secret text—only a truncated 16-character SHA-256 hex prefix (`secret_sha256_prefix`), span offsets, label, and confidence score.
4. **Ephemeral In-Memory Vault:** When using Python's `RedactionVault` for reversible redaction (`<REDACTED_LABEL_N>`), mappings live strictly in process memory for the lifetime of the `LacunaDecision` object and are never written to disk.
5. **Hardened Container Defaults:** The provided [Dockerfile](Dockerfile) runs as a non-root `lacuna` user with zero exposed ports and minimal CPU-only dependencies.

---

## Threat Model & Known Non-Goals

* **Probabilistic ML detection:** While Pure-Neural `v1.4.0` (Model `v10`, `mmBERT-base`) achieves `98.4%–100%` recall and `0.0%–0.4%` FPR across clean code/agentic/edge benchmarks, `100.0%` F1 (`100.0%` Strict Pair Accuracy, `0.0%` FPR) on 10-class contrastive pairs, `98.9%` F1 (`2.3%` FPR) across 8 AI-agent runtime surfaces, and `93.5%–100.0%` F1 on blind third-party prompts, multi-KB docs, context secrets, and lookalikes, no ML model is 100% infallible against adversarial steganography or custom encryption. Use Lacuna as a high-precision preventive layer alongside least-privilege IAM, short-lived tokens, and secret managers.
* **No live provider validation/revocation:** By design, Lacuna never transmits detected secrets to external vendor APIs. If a real secret is detected, rotate and revoke it immediately.

---

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities (including bypasses that leak secrets in production or raw-secret disclosure bugs).

Instead, report vulnerabilities privately via **GitHub Security Advisories** ("Report a vulnerability" in the repository's **Security** tab) and include:
* A minimal synthetic reproduction (never submit real production credentials),
* Affected version / model bundle (`v1.4.0` / `model-v10`, etc.),
* Expected vs. observed behavior.

We aim to acknowledge security reports within **48 hours** and publish fixes with regression tests promptly.
