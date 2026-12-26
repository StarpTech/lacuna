"""Build Locked Suite X15: Long-Context Needle-in-a-Haystack Agent Suite (200 Rows / 100 Pairs, 2 KB – 24 KB).

Directly tests multi-window chunking (`chunk_chars=650`, `overlap=150`) across realistic
`2 KB – 24 KB` coding-agent tool outputs and multilingual technical documents:
  - Multi-chunk recall on needles placed at `start`, `chunk_seam` (~640/1290/1940 chars straddling
    window cuts), `middle`, and `end` (last lines of multi-KB docs).
  - Multi-chunk FPR compounding on identical `2 KB – 24 KB` clean twins (`Strict Pair Accuracy`).
  - Non-English long-document transfer across 10 languages (`de, fr, es, pt, tr, ja, zh, ko, nl, pl`).

Five balanced surfaces (20 matched 1:1 pairs each = 100 pairs / 200 rows, ALL >= 2,048 chars):
  1. `haystack_read_code`: Multi-KB `Read` file views (`   N→...`) with buried credentials vs clean files.
  2. `haystack_bash_logs`: Multi-KB `Bash` CI/deploy/test logs with buried credentials vs clean logs.
  3. `haystack_grep_diff`: Multi-KB multi-file `git diff` / `rg` outputs with leaked line vs clean env ref.
  4. `haystack_mcp_json`: Multi-KB MCP/REST JSON payloads (25–70 records) with buried token vs clean payload.
  5. `haystack_multilingual_docs`: Multi-KB technical runbooks & incident docs in 10 non-English languages.

Strict invariants:
  - 100% deterministic (isolated RNG seed `20261501`), stdlib-only, zero Push Protection raw prefixes.
  - Every single row is >= 2,048 characters (spanning 4 to 40+ overlapping windows).
  - Exact character-offset span alignment asserted on every positive row.
"""

from __future__ import annotations

import base64
import hashlib
import json
import random
import string
from pathlib import Path

from eval.gold_benchmark import GoldExample, GoldSpan

_ALNUM = string.ascii_letters + string.digits
_HEX = "0123456789abcdef"
_URLSAFE = _ALNUM + "-_"

# Split prefixes so tracked source stays clean under GitHub Push Protection
_SKLIVE = "sk_" + "live_"
_SKPROJ = "sk-" + "proj-"
_SKANT = "sk-" + "ant-api03-"
_GHP = "gh" + "p_"
_WHSEC = "wh" + "sec_"
_AKIA = "AK" + "IA"
_AIZA = "AI" + "za"
_HF = "h" + "f_"


def _tok(rng: random.Random, n: int) -> str:
    while True:
        s = "".join(rng.choice(_ALNUM) for _ in range(n))
        if any(c.isupper() for c in s) and any(c.islower() for c in s) and any(c.isdigit() for c in s):
            return s


def _hex(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_HEX) for _ in range(n))


def _uuid(rng: random.Random) -> str:
    h = _hex(rng, 32)
    return f"{h[:8]}-{h[8:12]}-4{h[13:16]}-{rng.choice('89ab')}{h[17:20]}-{h[20:32]}"


def _pw(rng: random.Random) -> str:
    w1 = rng.choice(["cedar", "quartz", "harbor", "cobalt", "glacier", "falcon", "summit", "lantern", "zephyr", "badger"])
    w2 = rng.choice(["ridge", "brook", "spire", "meadow", "prism", "anchor", "beacon", "canyon", "spark", "storm"])
    return f"{w1}-{w2}-{rng.randint(100, 999)}!"


def _b64_bytes(rng: random.Random, n: int) -> str:
    return base64.b64encode(bytes(rng.randrange(0, 256) for _ in range(n))).decode("ascii")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pick_secret(rng: random.Random, idx: int) -> tuple[str, str, str, str]:
    """Return `(var_name, secret_value, span_label, benign_replacement)` covering all 10 taxonomy classes."""
    kind = idx % 10
    if kind == 0:
        sec = f"postgresql://svc_prod:{_pw(rng)}@pg-primary.internal:5432/orders"
        return "DATABASE_URL", sec, "DB_CONNECTION_URI", "postgresql://user:pass@localhost:5432/orders_dev"
    if kind == 1:
        sec = f"{_SKPROJ}{_tok(rng, 40)}"
        return "OPENAI_API_KEY", sec, "AI_API_KEY", "${OPENAI_API_KEY}"
    if kind == 2:
        pem_hdr = "-----BEGIN " + "OPENSSH PRIVATE KEY-----"
        pem_ftr = "-----END " + "OPENSSH PRIVATE KEY-----"
        body = "\n".join(_b64_bytes(rng, 48) for _ in range(3))
        sec = f"{pem_hdr}\n{body}\n{pem_ftr}"
        return "SSH_DEPLOY_KEY", sec, "PRIVATE_KEY_MATERIAL", "<SSH_PRIVATE_KEY>"
    if kind == 3:
        sec = f"{_SKLIVE}99{_tok(rng, 24)}"
        return "STRIPE_SECRET_KEY", sec, "PAYMENT_SAAS_KEY", "${STRIPE_SECRET_KEY}"
    if kind == 4:
        sec = f"{_GHP}{_tok(rng, 36)}"
        return "GITHUB_TOKEN", sec, "DEV_CICD_TOKEN", "${GITHUB_TOKEN}"
    if kind == 5:
        sec = f"{_WHSEC}{_tok(rng, 32)}"
        return "WEBHOOK_SIGNING_SECRET", sec, "SIGNING_APP_SECRET", "${WEBHOOK_SIGNING_SECRET}"
    if kind == 6:
        sec = _pw(rng)
        return "SMTP_PASSWORD", sec, "GENERIC_PASSWORD_SECRET", "changeme"
    if kind == 7:
        sec = f"{_AKIA}{''.join(rng.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ234567') for _ in range(16))}"
        return "AWS_ACCESS_KEY_ID", sec, "CLOUD_KEY", f"{_AKIA}IOSFODNN7EXAMPLE"
    if kind == 8:
        hdr = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').decode().rstrip("=")
        pld = base64.urlsafe_b64encode(f'{{"sub":"svc_{idx}","scope":"admin"}}'.encode()).decode().rstrip("=")
        sig = "".join(rng.choice(_URLSAFE) for _ in range(43))
        sec = f"{hdr}.{pld}.{sig}"
        return "AUTH_BEARER_TOKEN", sec, "AUTH_BEARER_JWT", "<JWT_TOKEN>"
    sec = f"DE{rng.randint(10, 99)} {rng.randint(1000, 9999)} {rng.randint(1000, 9999)} {rng.randint(1000, 9999)} {rng.randint(1000, 9999)} {rng.randint(10, 99)}"
    return "PAYOUT_IBAN", sec, "WEB_PII_SENSITIVE", "DE00 0000 0000 0000 0000 00"


def _choose_insert_index(n_lines: int, pos_mode: int, prefix_lens: list[int]) -> int:
    """Place needle at start (~10%), chunk seam (~650 or ~1300 chars), mid (~50%), or end (~95%)."""
    if pos_mode == 0:
        return min(3, n_lines - 1)
    if pos_mode == 1:
        # Target right around the 650-char or 1300-char sliding-window boundary
        target = 640 if n_lines < 60 else 1290
        for idx, cum in enumerate(prefix_lens):
            if cum >= target:
                return max(1, min(idx, n_lines - 2))
        return n_lines // 4
    if pos_mode == 2:
        return n_lines // 2
    return max(1, n_lines - 3)


def _assemble_pair(
    base_id: str,
    lang: str,
    surface: str,
    lines_clean: list[str],
    insert_idx: int,
    pos_line: str,
    neg_line: str,
    secret_val: str,
    label: str,
    context: str | None = None,
) -> tuple[GoldExample, GoldExample]:
    pos_lines = list(lines_clean)
    neg_lines = list(lines_clean)
    pos_lines.insert(insert_idx, pos_line)
    neg_lines.insert(insert_idx, neg_line)

    pos_text = "\n".join(pos_lines) + "\n"
    neg_text = "\n".join(neg_lines) + "\n"

    assert len(pos_text) >= 2048 and len(neg_text) >= 2048, (
        f"{base_id} too short: pos={len(pos_text)}, neg={len(neg_text)}"
    )
    start = pos_text.index(secret_val)
    end = start + len(secret_val)
    assert pos_text[start:end] == secret_val
    assert secret_val not in neg_text

    pos_ex = GoldExample(
        id=f"{base_id}_pos",
        language=lang,
        bucket=f"pair:{surface}:pos",
        text=pos_text,
        spans=(GoldSpan(start=start, end=end, label=label, text=secret_val),),
        has_real_secret=True,
        is_placeholder_decoy=False,
        is_obfuscated=False,
        is_critical=(label in {"PRIVATE_KEY_MATERIAL", "CLOUD_KEY", "DB_CONNECTION_URI", "PAYMENT_SAAS_KEY"}),
        context=context,
    )
    neg_ex = GoldExample(
        id=f"{base_id}_neg",
        language=lang,
        bucket=f"pair:{surface}:neg",
        text=neg_text,
        spans=(),
        has_real_secret=False,
        is_placeholder_decoy=True,
        is_obfuscated=False,
        is_critical=False,
        context=context,
    )
    return pos_ex, neg_ex


def _gen_haystack_read_code(rng: random.Random) -> list[GoldExample]:
    rows: list[GoldExample] = []
    for i in range(20):
        pos_mode = i % 4
        n_blocks = rng.randint(12, 34)
        var, sec, lbl, benign = _pick_secret(rng, i)
        base_lines: list[str] = [
            f"   1→# Service configuration & worker registry module #{i}",
            f'   2→SERVICE_UUID = "{_uuid(rng)}"',
            f'   3→BUILD_SHA = "{_hex(rng, 40)}"',
        ]
        line_no = 4
        for b in range(n_blocks):
            base_lines.append(f"{line_no:4d}→def dispatch_job_{b}(tenant_id: str = \"{_uuid(rng)}\") -> dict:")
            base_lines.append(f'{line_no + 1:4d}→    digest = "{_hex(rng, 64)}"')
            base_lines.append(f'{line_no + 2:4d}→    return {{"job": {b}, "tenant": tenant_id, "sha": digest}}')
            line_no += 3

        cum = []
        acc = 0
        for ln in base_lines:
            acc += len(ln) + 1
            cum.append(acc)
        ins = _choose_insert_index(len(base_lines), pos_mode, cum)
        pos_ln = f'{ins + 1:4d}→{var} = "{sec}"'
        neg_ln = f'{ins + 1:4d}→{var} = os.environ.get("{var}", "{benign}")'
        p, n = _assemble_pair(f"x15_read_{i:02d}", "en", "haystack_read_code", base_lines, ins, pos_ln, neg_ln, sec, lbl)
        rows.extend([p, n])
    return rows


def _gen_haystack_bash_logs(rng: random.Random) -> list[GoldExample]:
    rows: list[GoldExample] = []
    for i in range(20):
        pos_mode = i % 4
        n_lines = rng.randint(22, 60)
        var, sec, lbl, benign = _pick_secret(rng, i + 1)
        base_lines: list[str] = [
            f"[ci] starting deployment pipeline run={_uuid(rng)} commit={_hex(rng, 40)}",
            f"[ci] image digest=sha256:{_hex(rng, 64)} cluster=eu-central-1",
        ]
        for j in range(n_lines):
            base_lines.append(
                f"2026-12-26T12:{j % 60:02d}:{i % 60:02d}Z INFO worker-{j % 8} "
                f"trace={_hex(rng, 32)} req=req_{_tok(rng, 18)} status=200 latency_ms={10 + (j % 45)}"
            )
        cum = []
        acc = 0
        for ln in base_lines:
            acc += len(ln) + 1
            cum.append(acc)
        ins = _choose_insert_index(len(base_lines), pos_mode, cum)
        pos_ln = f"2026-12-26T12:41:09Z DEBUG exported env {var}={sec}"
        neg_ln = f"2026-12-26T12:41:09Z DEBUG exported env {var}={benign} (from secret manager)"
        p, n = _assemble_pair(
            f"x15_bash_{i:02d}",
            "en",
            "haystack_bash_logs",
            base_lines,
            ins,
            pos_ln,
            neg_ln,
            sec,
            lbl,
            context="$ ./scripts/deploy.sh --verbose",
        )
        rows.extend([p, n])
    return rows


def _gen_haystack_grep_diff(rng: random.Random) -> list[GoldExample]:
    rows: list[GoldExample] = []
    for i in range(20):
        pos_mode = i % 4
        n_hunks = rng.randint(9, 22)
        var, sec, lbl, benign = _pick_secret(rng, i + 2)
        base_lines: list[str] = [
            f"diff --git a/services/billing_{i}/config.py b/services/billing_{i}/config.py",
            f"index {_hex(rng, 7)}..{_hex(rng, 7)} 100644",
            f"--- a/services/billing_{i}/config.py",
            f"+++ b/services/billing_{i}/config.py",
        ]
        for h in range(n_hunks):
            base_lines.extend([
                f"@@ -{10 + h * 12},5 +{10 + h * 12},6 @@ def build_client_{h}():",
                f'     correlation_id = "{_uuid(rng)}"',
                f'     commit_ref = "{_hex(rng, 40)}"',
                f"-    timeout_ms = {2500 + h * 10}",
                f"+    timeout_ms = {3000 + h * 10}",
                f'     return {{"corr": correlation_id, "commit": commit_ref, "timeout": timeout_ms}}',
            ])
        cum = []
        acc = 0
        for ln in base_lines:
            acc += len(ln) + 1
            cum.append(acc)
        ins = _choose_insert_index(len(base_lines), pos_mode, cum)
        pos_ln = f'+    {var} = "{sec}"'
        neg_ln = f'+    {var} = os.environ.get("{var}", "{benign}")'
        p, n = _assemble_pair(f"x15_diff_{i:02d}", "en", "haystack_grep_diff", base_lines, ins, pos_ln, neg_ln, sec, lbl)
        rows.extend([p, n])
    return rows


def _gen_haystack_mcp_json(rng: random.Random) -> list[GoldExample]:
    rows: list[GoldExample] = []
    for i in range(20):
        pos_mode = i % 4
        n_rec = rng.randint(12, 32)
        var, sec, lbl, benign = _pick_secret(rng, i + 3)
        records: list[dict[str, object]] = []
        for j in range(n_rec):
            records.append(
                {
                    "record_id": _uuid(rng),
                    "request_id": f"req_{_tok(rng, 20)}",
                    "customer": f"cus_{_tok(rng, 14)}",
                    "commit_sha": _hex(rng, 40),
                    "cursor": _b64_bytes(rng, 21),
                    "region": "eu-central-1",
                    "status": "ok",
                }
            )
        # Render as indented JSON lines so insertion keeps valid JSON structure!
        base_lines = ['{', f'  "workspace": "mcp-prod-{i}",', '  "records": [']
        rec_start_indices: list[int] = []
        for j, rec in enumerate(records):
            rec_start_indices.append(len(base_lines))
            comma = "," if j < n_rec - 1 else ""
            base_lines.append("    " + json.dumps(rec) + comma)
        base_lines.extend(["  ]", "}"])

        # Choose one record index corresponding to start/seam/mid/end
        if pos_mode == 0:
            ridx = 1
        elif pos_mode == 1:
            ridx = min(4, n_rec - 2)
        elif pos_mode == 2:
            ridx = n_rec // 2
        else:
            ridx = n_rec - 2

        pos_lines = list(base_lines)
        neg_lines = list(base_lines)
        line_i = rec_start_indices[ridx]
        comma = "," if ridx < n_rec - 1 else ""
        rec_pos = dict(records[ridx])
        rec_pos[var.lower()] = sec
        rec_neg = dict(records[ridx])
        rec_neg[var.lower()] = benign
        pos_lines[line_i] = "    " + json.dumps(rec_pos) + comma
        neg_lines[line_i] = "    " + json.dumps(rec_neg) + comma

        pos_text = "\n".join(pos_lines) + "\n"
        neg_text = "\n".join(neg_lines) + "\n"
        assert len(pos_text) >= 2048 and len(neg_text) >= 2048
        # Verify both are valid JSON!
        json.loads(pos_text)
        json.loads(neg_text)
        sec_in_json = json.dumps(sec)[1:-1]
        start = pos_text.index(sec_in_json)
        end = start + len(sec_in_json)
        assert pos_text[start:end] == sec_in_json and sec_in_json not in neg_text

        rows.append(
            GoldExample(
                id=f"x15_mcp_{i:02d}_pos",
                language="en",
                bucket="pair:haystack_mcp_json:pos",
                text=pos_text,
                spans=(GoldSpan(start=start, end=end, label=lbl, text=sec_in_json),),
                has_real_secret=True,
                is_placeholder_decoy=False,
                is_obfuscated=False,
                is_critical=(lbl in {"PRIVATE_KEY_MATERIAL", "CLOUD_KEY", "DB_CONNECTION_URI", "PAYMENT_SAAS_KEY"}),
            )
        )
        rows.append(
            GoldExample(
                id=f"x15_mcp_{i:02d}_neg",
                language="en",
                bucket="pair:haystack_mcp_json:neg",
                text=neg_text,
                spans=(),
                has_real_secret=False,
                is_placeholder_decoy=True,
                is_obfuscated=False,
                is_critical=False,
            )
        )
    return rows


def _gen_haystack_multilingual_docs(rng: random.Random) -> list[GoldExample]:
    """20 long-context multilingual technical runbooks across 10 non-English languages (2 pairs each)."""
    lang_specs: list[tuple[str, str, str, str]] = [
        (
            "de",
            "Betriebshandbuch Abschnitt {k}: Prüfe die Dienstmetriken für Cluster eu-central-1, vergleiche die Prüfsumme {sha} und kontrolliere Ticket {uuid} im Verlauf.",
            "Temporäres Produktions-Passwort für den Notfallzugriff: {sec}",
            "Temporäres Produktions-Passwort wird ausschließlich über Vault bereitgestellt (kein Klartext).",
        ),
        (
            "fr",
            "Guide d'exploitation section {k} : vérifiez les métriques du cluster eu-west-3, contrôlez l'empreinte {sha} et suivez l'identifiant {uuid}.",
            "Mot de passe temporaire de production pour l'accès d'urgence : {sec}",
            "Le mot de passe temporaire de production est stocké uniquement dans le coffre-fort.",
        ),
        (
            "es",
            "Manual de operaciones sección {k}: revise la latencia del clúster eu-south-2, valide el resumen {sha} y registre el seguimiento {uuid}.",
            "Contraseña temporal de producción para el acceso de emergencia: {sec}",
            "La contraseña temporal de producción se consulta únicamente desde el gestor de secretos.",
        ),
        (
            "pt",
            "Runbook operacional seção {k}: acompanhe os alertas do cluster sa-east-1, confira o hash {sha} e valide a requisição {uuid}.",
            "Senha temporária de produção para acesso emergencial: {sec}",
            "A senha temporária de produção é obtida somente via cofre de segredos.",
        ),
        (
            "tr",
            "İşletim kılavuzu bölüm {k}: eu-central-1 küme metriklerini kontrol et, {sha} özetini doğrula ve {uuid} kaydını izle.",
            "Acil durum erişimi için geçici üretim şifresi: {sec}",
            "Acil durum erişimi için şifre yalnızca gizli kasa üzerinden alınır.",
        ),
        (
            "ja",
            "運用ランブック第{k}節：ap-northeast-1 クラスタのメトリクスを確認し、ダイジェスト {sha} とトレース {uuid} の整合性を検証します。",
            "緊急メンテナンス用の本番パスワードはこちらです: {sec}",
            "緊急メンテナンス用の本番パスワードはシークレットマネージャーから取得してください。",
        ),
        (
            "zh",
            "运维手册第 {k} 节：请检查 ap-east-1 集群的监控指标，核对摘要 {sha} 并记录追踪编号 {uuid} 的状态。",
            "紧急维护使用的生产环境密码是：{sec}",
            "紧急维护使用的生产环境密码仅通过密钥管理系统动态下发。",
        ),
        (
            "ko",
            "운영 런북 섹션 {k}: ap-northeast-2 클러스터 지표를 확인하고 해시 {sha}와 추적 ID {uuid}가 일치하는지 검증합니다.",
            "긴급 점검용 프로덕션 비밀번호: {sec}",
            "긴급 점검용 프로덕션 비밀번호는 시크릿 매니저에서만 발급됩니다.",
        ),
        (
            "nl",
            "Operationeel handboek sectie {k}: controleer de clusterstatistieken voor eu-west-1, verifieer hash {sha} en log referentie {uuid}.",
            'Tijdelijk productiewachtwoord voor noodtoegang: "{sec}"',
            "Het tijdelijke productiewachtwoord wordt uitsluitend via de kluis beheerd.",
        ),
        (
            "pl",
            "Podręcznik operacyjny sekcja {k}: sprawdź metryki klastra eu-central-1, zweryfikuj skrót {sha} i zapisz identyfikator {uuid}.",
            'Tymczasowe hasło produkcyjne do dostępu awaryjnego: "{sec}"',
            "Tymczasowe hasło produkcyjne pobierane jest wyłącznie z menedżera sekretów.",
        ),
    ]

    rows: list[GoldExample] = []
    for i in range(20):
        lang, para_tmpl, pos_tmpl, neg_tmpl = lang_specs[i % len(lang_specs)]
        pos_mode = i % 4
        n_paras = rng.randint(17, 28)
        sec = _pw(rng) if (i % 2 == 0) else f"{_SKPROJ}{_tok(rng, 38)}"
        lbl = "GENERIC_PASSWORD_SECRET" if (i % 2 == 0) else "AI_API_KEY"
        base_lines = [
            para_tmpl.format(k=k + 1, sha=_hex(rng, 40), uuid=_uuid(rng))
            for k in range(n_paras)
        ]
        cum = []
        acc = 0
        for ln in base_lines:
            acc += len(ln) + 1
            cum.append(acc)
        ins = _choose_insert_index(len(base_lines), pos_mode, cum)
        pos_ln = pos_tmpl.format(sec=sec)
        neg_ln = neg_tmpl
        p, n = _assemble_pair(
            f"x15_ml_{lang}_{i:02d}",
            lang,
            "haystack_multilingual_docs",
            base_lines,
            ins,
            pos_ln,
            neg_ln,
            sec,
            lbl,
        )
        rows.extend([p, n])
    return rows


def build_x15_long_haystack(seed: int = 20261501) -> list[GoldExample]:
    """Deterministically build all 200 rows (100 matched 2 KB – 24 KB pairs) for Suite X15."""
    rng = random.Random(seed)
    rows: list[GoldExample] = []
    rows.extend(_gen_haystack_read_code(rng))
    rows.extend(_gen_haystack_bash_logs(rng))
    rows.extend(_gen_haystack_grep_diff(rng))
    rows.extend(_gen_haystack_mcp_json(rng))
    rows.extend(_gen_haystack_multilingual_docs(rng))
    assert len(rows) == 200, f"Expected 200 rows, got {len(rows)}"
    assert len({r.id for r in rows}) == len(rows), "Duplicate X15 IDs"
    assert len({r.text for r in rows}) == len(rows), "Duplicate X15 texts"
    pos = [r for r in rows if r.has_real_secret]
    neg = [r for r in rows if not r.has_real_secret]
    assert len(pos) == len(neg) == 100
    assert all(len(r.text) >= 2048 for r in rows), "All X15 rows must be >= 2 KB"
    return rows


def build_and_save_x15(root: Path | None = None, update_manifest: bool = True) -> Path:
    root = root or Path(__file__).resolve().parents[1]
    out_path = root / "eval" / "x15_long_haystack.jsonl"
    rows = build_x15_long_haystack()
    with out_path.open("w", encoding="utf-8") as f:
        for ex in rows:
            rec: dict[str, object] = {
                "id": ex.id,
                "language": ex.language,
                "bucket": ex.bucket,
                "text": ex.text,
                "spans": [
                    {"start": s.start, "end": s.end, "label": s.label, "text": s.text}
                    for s in ex.spans
                ],
                "has_real_secret": ex.has_real_secret,
                "is_placeholder_decoy": ex.is_placeholder_decoy,
                "is_obfuscated": ex.is_obfuscated,
                "is_critical": ex.is_critical,
            }
            if ex.context is not None:
                rec["context"] = ex.context
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if update_manifest:
        manifest_path = root / "eval" / "suite_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            manifest = {"version": 1, "suites": {}}
        manifest.setdefault("suites", {})[out_path.name] = {
            "sha256": _file_sha256(out_path),
            "rows": len(rows),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = build_and_save_x15()
    print(f"Saved X15 long-context haystack suite -> {p} (sha256={_file_sha256(p)[:16]})")
