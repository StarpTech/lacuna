---
name: lacuna
description: Inspect or configure the Lacuna pre-inference secret guard (status, ask/redact/block mode, pause/resume, or reset session false-positive approvals).
---

When the user asks to inspect or configure Lacuna:

- To check status, call `lacuna_status`.
- To switch mode (`ask`, `redact`, or `block`), pause/resume (`enabled: false/true`), toggle tool output scanning (`guard_tool_outputs`), or clear session false-positive SHA-256 approvals (`reset_false_positives: true`), call `lacuna_configure`.
- Never ask the user to paste raw secrets into chat and never repeat raw secret text.
