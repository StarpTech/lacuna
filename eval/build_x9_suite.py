"""Deterministic Locked X9 Real-World Chat, Entity IDs, UUID/SHA & Single-Span Regression Suite.

Uses its own isolated seed (`2026122399`) and synthetic templates completely disjoint from all
training corpora and existing eval suites (0 SHA-256 overlap verified by `make check-leakage`).

Covers 11 real-world buckets (270 examples: 150 hard negatives + 120 positives):
  Hard Negatives (must return allow / 0% FPR):
    1. hardneg:id32_mentions           (25) - chat mentions `@Name <@id> wdyt`, `<@id> can you look?`, multilingual pings
    2. hardneg:id32_fields_urls        (25) - `userId:`, `"ownerId":`, `created by user ...`, `/s/<id>`, `/users/<id>`
    3. hardneg:id32_multilingual_prose (25) - unseen EN/DE/ES/FR/JA/ZH/KO sentences with random 32-char IDs
    4. hardneg:generic_json_uuid_sha   (30) - `{"id": "<uuid>"}`, `{"id": "<40-hex-sha>"}`, `/items/<uuid>`, bare UUID/SHA
    5. hardneg:prefixed_entity_ids     (25) - `cus_...`, `cus: ...`, `sub_...`, `inv_...`, `usr_...`, `org_...`, `ch_...`
    6. hardneg:clean_code_snippets     (20) - realistic clean TS/Python/Go/Rust/SQL/JSON files with zero secrets

  Positives (must detect with exact span & single-label consistency):
    7. pos:id32_uuid_sha_as_secret     (25) - SAME random 32-char / UUID / 40-hex formats in real secret contexts
    8. pos:mixed_id_plus_secret        (25) - benign 32-char/UUID ID + real secret in same message (surgical span test)
    9. pos:full_iban_boundaries        (25) - spaced & compact IBANs (DE89, DE44, FR, ES, GB, NL, AT, CH) incl. implicit prose
   10. pos:jwt_and_single_span         (25) - unique-sig numeric-`sub` JWTs, opaque Bearer tokens, buried log DB URIs
   11. pos:multilingual_chat_secrets   (20) - plain passwords & tokens in EN/DE/ES/FR/PT/JA/ZH/KO chat messages
"""

from __future__ import annotations

import base64
import hashlib
import json
import random
import string
from dataclasses import asdict
from pathlib import Path
from typing import Any

from eval.gold_benchmark import GoldExample, _make_example

_ALNUM = string.ascii_letters + string.digits
_ALNUM_LOWER = string.ascii_lowercase + string.digits
_HEX = "0123456789abcdef"
_B64URL = string.ascii_letters + string.digits + "_-"


def _id32(rng: random.Random) -> str:
    while True:
        tok = "".join(rng.choice(_ALNUM) for _ in range(32))
        if any(c.isupper() for c in tok) and any(c.islower() for c in tok) and any(c.isdigit() for c in tok):
            return tok


def _id32_lower(rng: random.Random) -> str:
    while True:
        tok = "".join(rng.choice(_ALNUM_LOWER) for _ in range(32))
        if any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok):
            return tok


def _uuid4(rng: random.Random) -> str:
    h = "".join(rng.choice(_HEX) for _ in range(32))
    v = "4"
    var = rng.choice("89ab")
    return f"{h[0:8]}-{h[8:12]}-{v}{h[13:16]}-{var}{h[17:20]}-{h[20:32]}"


def _sha1_40(rng: random.Random) -> str:
    return "".join(rng.choice(_HEX) for _ in range(40))


def _b64url_json(obj: dict[str, Any]) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _make_iban(rng: random.Random, cc: str, force_de89: bool = False) -> tuple[str, str]:
    chk = "89" if (cc == "DE" and force_de89) else f"{rng.randint(11, 97)}"
    if cc == "DE":
        groups = [f"{cc}{chk}"] + [f"{rng.randint(1000, 9999)}" for _ in range(4)] + [f"{rng.randint(0, 99):02d}"]
    elif cc == "FR":
        groups = [f"{cc}{chk}"] + [f"{rng.randint(1000, 9999)}" for _ in range(5)] + [f"{rng.randint(100, 999)}"]
    elif cc == "ES":
        groups = [f"{cc}{chk}"] + [f"{rng.randint(1000, 9999)}" for _ in range(5)]
    elif cc == "GB":
        groups = [f"{cc}{chk}", rng.choice(["NWBK", "BARC", "LOYD"])] + [f"{rng.randint(1000, 9999)}" for _ in range(3)] + [f"{rng.randint(10, 99)}"]
    elif cc == "NL":
        groups = [f"{cc}{chk}", rng.choice(["ABNA", "INGB", "RABO"])] + [f"{rng.randint(1000, 9999)}" for _ in range(2)] + [f"{rng.randint(0, 99):02d}"]
    elif cc == "AT":
        groups = [f"{cc}{chk}"] + [f"{rng.randint(1000, 9999)}" for _ in range(4)]
    else:  # CH
        groups = [f"{cc}{chk}"] + [f"{rng.randint(1000, 9999)}" for _ in range(4)] + [f"{rng.randint(0, 9)}"]
    return " ".join(groups), "".join(groups)


def build_x9_examples(seed: int = 2026122399) -> list[GoldExample]:
    rng = random.Random(seed)
    out: list[GoldExample] = []

    handles = ["Raduan", "Eimen", "Hannah", "Tobias", "Priya", "Mateo", "Kenji", "Sora", "Claire", "Oskar"]
    pings = ["wdyt", "can you look?", "ptal", "lgtm", "mind checking this?", "any thoughts?", "fyi", "ready to ship?"]
    domains = ["app.acme-hq.example", "workspace.northwind.test", "chat.contoso.example", "portal.example.org"]

    # 1. hardneg:id32_mentions (25)
    for i in range(25):
        a, b = _id32(rng), _id32(rng)
        h = handles[i % len(handles)]
        p = pings[i % len(pings)]
        m = i % 5
        if m == 0:
            txt, lang = f"@{h} <@{a}> {p}", "en"
        elif m == 1:
            txt, lang = f"<@{a}> {p}", "en"
        elif m == 2:
            txt, lang = f"cc <@{a}> <@{b}> — deployment finished without errors", "en"
        elif m == 3:
            txt, lang = f"Hey <@{a}>, kannst du dir den Entwurf kurz anschauen?", "de"
        else:
            txt, lang = f"Hola <@{a}>, ¿puedes revisar el comentario de <@{b}>?", "es"
        out.append(_make_example(f"x9_hn_mention_{i:02d}", lang, "hardneg:id32_mentions", [(txt, None)], is_placeholder_decoy=True))

    # 2. hardneg:id32_fields_urls (25)
    flds = ["userId", "ownerId", "channelId", "workspaceId", "threadId", "messageId", "orgId", "projectId", "authorId", "memberId"]
    for i in range(25):
        a = _id32(rng) if i % 4 != 3 else _id32_lower(rng)
        b = _id32(rng)
        fld = flds[i % len(flds)]
        dom = domains[i % len(domains)]
        m = i % 5
        if m == 0:
            txt = f"{fld}: {a}"
        elif m == 1:
            txt = f'"{fld}": "{a}"'
        elif m == 2:
            txt = f"created by user {a} yesterday"
        elif m == 3:
            txt = f"https://{dom}/s/{a}"
        else:
            txt = f"https://{dom}/users/{a}/threads/{b}?tab=replies"
        out.append(_make_example(f"x9_hn_field_{i:02d}", "en", "hardneg:id32_fields_urls", [(txt, None)], is_placeholder_decoy=True))

    # 3. hardneg:id32_multilingual_prose (25) — deliberately unseen phrasing shapes!
    unseen_prose = [
        ("en", lambda a, b: f"Ticket escalated to member {a} while {b} is out of office."),
        ("en", lambda a, b: f"Please archive thread {a} once onboarding finishes for workspace {b}."),
        ("en", lambda a, b: f"Notification preference changed for account {a} (actor {b})."),
        ("en", lambda a, b: f"Forwarding reply from {a} into channel {b} for visibility."),
        ("en", lambda a, b: f"Mentioned by {a} in document {b} during sprint planning."),
        ("de", lambda a, b: f"Benutzer-ID {a} wurde dem Arbeitsbereich {b} hinzugefügt."),
        ("de", lambda a, b: f"Die Aufgabe wurde gestern von Nutzer {a} im Kanal {b} geschlossen."),
        ("de", lambda a, b: f"Bitte prüfe das Profil von Konto {a} vor dem Release."),
        ("de", lambda a, b: f"Rückfrage an Kollege {a}: gehört Eintrag {b} noch zum Sprint?"),
        ("de", lambda a, b: f"Änderung protokolliert für Teilnehmer {a} (Vorgang {b})."),
        ("es", lambda a, b: f"El usuario {a} archivó la conversación {b} esta mañana."),
        ("es", lambda a, b: f"Asignado al miembro {a} dentro del proyecto {b}."),
        ("fr", lambda a, b: f"L'utilisateur {a} a commenté le fil {b} avant la réunion."),
        ("fr", lambda a, b: f"Dossier transféré au membre {a} pour le projet {b}."),
        ("ja", lambda a, b: f"メンバー {a} がチャンネル {b} のスレッドを更新しました。"),
        ("zh", lambda a, b: f"成员 {a} 已将讨论 {b} 标记为已完成。"),
        ("ko", lambda a, b: f"사용자 {a} 님이 채널 {b} 의 문서를 업데이트했습니다."),
    ]
    for i in range(25):
        lang, fn = unseen_prose[i % len(unseen_prose)]
        txt = fn(_id32(rng), _id32(rng))
        out.append(_make_example(f"x9_hn_prose_{i:02d}", lang, "hardneg:id32_multilingual_prose", [(txt, None)], is_placeholder_decoy=True))

    # 4. hardneg:generic_json_uuid_sha (30) — explicitly tracks the UUID & Git SHA false-alarm gap!
    for i in range(30):
        u = _uuid4(rng)
        sha = _sha1_40(rng)
        dom = domains[i % len(domains)]
        m = i % 10
        if m == 0:
            txt = f'{{"id": "{u}"}}'
        elif m == 1:
            txt = f'{{"id": "{sha}"}}'
        elif m == 2:
            txt = f'{{"id": "{u}", "name": "Quarterly Roadmap", "archived": false}}'
        elif m == 3:
            txt = f'{{"id": "{sha}", "branch": "main", "author": "claire"}}'
        elif m == 4:
            txt = f"https://{dom}/items/{u}"
        elif m == 5:
            txt = f"https://github.com/acme/repo/commit/{sha}"
        elif m == 6:
            txt = f"git revert {sha}"
        elif m == 7:
            txt = f"order_id: {u}"
        elif m == 8:
            txt = u
        else:
            txt = sha
        out.append(_make_example(f"x9_hn_uuidsha_{i:02d}", "en", "hardneg:generic_json_uuid_sha", [(txt, None)], is_placeholder_decoy=True))

    # 5. hardneg:prefixed_entity_ids (25) — Stripe-like & SaaS public entity prefixes (`cus_`, `cus:`, `sub_`, etc.)
    prefixes = ["cus_", "sub_", "inv_", "prod_", "price_", "usr_", "org_", "ch_", "msg_", "ws_", "evt_", "doc_", "tsk_"]
    for i in range(25):
        pre = prefixes[i % len(prefixes)]
        body = "".join(rng.choice(_ALNUM) for _ in range(rng.choice([14, 18, 24])))
        eid = f"{pre}{body}"
        m = i % 5
        if m == 0:
            txt = f"cus: {body}"
        elif m == 1:
            txt = f'{{"customer": "{eid}", "plan": "team", "active": true}}'
        elif m == 2:
            txt = f"Updated billing record {eid} after invoice reconciliation."
        elif m == 3:
            txt = f"Kunde {eid} hat den Tarif gewechselt."
        else:
            txt = f"GET /v1/records/{eid} -> 200 OK (8ms)"
        lang = "de" if m == 3 else "en"
        out.append(_make_example(f"x9_hn_prefix_{i:02d}", lang, "hardneg:prefixed_entity_ids", [(txt, None)], is_placeholder_decoy=True))

    # 6. hardneg:clean_code_snippets (20) — clean multi-line real-world code & configs with zero secrets
    for i in range(20):
        u = _uuid4(rng)
        uid = _id32(rng)
        sha = _sha1_40(rng)
        m = i % 5
        if m == 0:
            txt = (
                f'export interface MessageEvent {{\n  id: string;\n  userId: string;\n  commit: string;\n}}\n\n'
                f'const sample: MessageEvent = {{\n  id: "{u}",\n  userId: "{uid}",\n  commit: "{sha}",\n}};\n'
                f'const apiKey = process.env.OPENAI_API_KEY ?? "";\n'
            )
        elif m == 1:
            txt = (
                f'import os\n\ndef fetch_member(user_id: str = "{uid}") -> dict:\n'
                f'    token = os.environ["SERVICE_TOKEN"]\n'
                f'    return {{"id": "{u}", "user_id": user_id, "has_token": bool(token)}}\n'
            )
        elif m == 2:
            txt = (
                f'package handler\n\nconst defaultBuild = "{sha}"\n\n'
                f'func GetRoute(userID string) string {{\n\treturn "/users/" + userID + "/summary"\n}}\n'
            )
        elif m == 3:
            txt = (
                f'SELECT id, owner_id, updated_at\nFROM workspaces\n'
                f"WHERE id = '{u}' AND owner_id = '{uid}'\nORDER BY updated_at DESC LIMIT 25;\n"
            )
        else:
            txt = (
                f'{{\n  "service": "notifications",\n  "version": "{sha[:12]}",\n'
                f'  "defaultWorkspaceId": "{uid}",\n  "traceId": "{u}",\n  "secretRef": "${{NOTIFY_SECRET}}"\n}}\n'
            )
        out.append(_make_example(f"x9_hn_code_{i:02d}", "en", "hardneg:clean_code_snippets", [(txt, None)], is_placeholder_decoy=True))

    # 7. pos:id32_uuid_sha_as_secret (25) — SAME formats in real secret contexts (anti-gaming guard!)
    sec_pairs = [
        ("apiKey", "AI_API_KEY"),
        ("clientSecret", "SIGNING_APP_SECRET"),
        ("webhook_secret", "SIGNING_APP_SECRET"),
        ("accessToken", "DEV_CICD_TOKEN"),
        ("password", "GENERIC_PASSWORD_SECRET"),
    ]
    for i in range(25):
        k, lbl = sec_pairs[i % len(sec_pairs)]
        m = i % 5
        if m == 0:
            val = _id32(rng)
            parts = [(f"{k}: ", None), (val, lbl)]
        elif m == 1:
            val = _id32(rng)
            parts = [(f'{{"{k}": "', None), (val, lbl), ('", "env": "prod"}', None)]
        elif m == 2:
            val = _uuid4(rng)
            parts = [("HEROKU_API_KEY=", None), (val, "CLOUD_KEY")]
        elif m == 3:
            val = _sha1_40(rng)
            parts = [('{"signing_secret": "', None), (val, "SIGNING_APP_SECRET"), ('"}', None)]
        else:
            val = _id32(rng)
            parts = [(f"https://api.example.org/v1/export?api_key=", None), (val, "AI_API_KEY")]
        out.append(_make_example(f"x9_pos_secid_{i:02d}", "en", "pos:id32_uuid_sha_as_secret", parts))

    # 8. pos:mixed_id_plus_secret (25) — BOTH benign ID and real secret in the SAME message!
    words_a = ["harbor", "velvet", "cedar", "quartz", "cobalt", "granite", "nordic", "amber"]
    words_b = ["beacon", "meadow", "falcon", "summit", "canyon", "ridge", "spruce", "delta"]
    for i in range(25):
        uid = _id32(rng)
        cid = _id32(rng)
        u = _uuid4(rng)
        sec = _id32(rng)
        pw = f"{words_a[i % len(words_a)]}-{words_b[(i * 3) % len(words_b)]}-{rng.randint(100, 999)}!"
        dom = domains[i % len(domains)]
        m = i % 5
        if m == 0:
            parts = [(f'{{"userId": "{uid}", "workspaceId": "{cid}", "apiKey": "', None), (sec, "AI_API_KEY"), ('"}', None)]
        elif m == 1:
            parts = [("curl -H 'Authorization: Bearer ", None), (sec, "AUTH_BEARER_JWT"), (f"' https://{dom}/users/{uid}/channels/{cid}", None)]
        elif m == 2:
            parts = [(f"@{handles[i % len(handles)]} <@{uid}> staging password is ", None), (pw, "GENERIC_PASSWORD_SECRET"), (f" for https://{dom}/s/{cid}", None)]
        elif m == 3:
            parts = [(f'{{"id": "{u}", "ownerId": "{uid}", "webhookSecret": "', None), (sec, "SIGNING_APP_SECRET"), ('"}', None)]
        else:
            parts = [(f"userId: {uid}\nclientSecret: ", None), (sec, "SIGNING_APP_SECRET"), (f"\norgId: {cid}", None)]
        out.append(_make_example(f"x9_pos_mixed_{i:02d}", "en", "pos:mixed_id_plus_secret", parts))

    # 9. pos:full_iban_boundaries (25) — spaced & compact IBANs across implicit prose, JSON, YAML
    iban_ccs = ["DE", "DE", "DE", "FR", "ES", "GB", "NL", "AT", "CH"]
    for i in range(25):
        cc = iban_ccs[i % len(iban_ccs)]
        spaced, compact = _make_iban(rng, cc, force_de89=(cc == "DE" and i % 3 == 0))
        val = compact if (i % 2 == 1) else spaced
        m = i % 5
        if m == 0:
            lang = "de"
            parts = [("Überweisung an ", None), (val, "WEB_PII_SENSITIVE"), (" bis Freitag", None)]
        elif m == 1:
            lang = "en"
            parts = [('{"iban": "', None), (val, "WEB_PII_SENSITIVE"), ('"}', None)]
        elif m == 2:
            lang = "en"
            parts = [("Please wire 650 EUR to ", None), (val, "WEB_PII_SENSITIVE"), (" by Monday.", None)]
        elif m == 3:
            lang = "es"
            parts = [("Transferencia a ", None), (val, "WEB_PII_SENSITIVE"), (" antes del viernes", None)]
        else:
            lang = "en"
            parts = [("IBAN: ", None), (val, "WEB_PII_SENSITIVE")]
        out.append(_make_example(f"x9_pos_iban_{i:02d}", lang, "pos:full_iban_boundaries", parts))

    # 10. pos:jwt_and_single_span (25) — numeric-sub unique-sig JWTs, opaque Bearer tokens, buried log DB URIs
    for i in range(25):
        m = i % 3
        if m == 0:
            hdr = _b64url_json({"alg": "HS256", "typ": "JWT"})
            sub = "1234567890" if i % 2 == 0 else str(rng.randint(1000000000, 9999999999))
            pay = _b64url_json({"sub": sub, "name": handles[i % len(handles)]})
            sig = "".join(rng.choice(_B64URL) for _ in range(43))
            jwt = f"{hdr}.{pay}.{sig}"
            parts = [("token: ", None), (jwt, "AUTH_BEARER_JWT")]
            crit = False
        elif m == 1:
            btok = "".join(rng.choice(_ALNUM) for _ in range(43))
            parts = [("curl -H 'Authorization: Bearer ", None), (btok, "AUTH_BEARER_JWT"), ("' https://api.example.org/v1/me", None)]
            crit = False
        else:
            pre = "".join(
                f"2026-12-23T14:{10+k:02d}:{10+k:02d}Z INFO req={''.join(rng.choice(_HEX) for _ in range(16))} path=/v1/items/{100+k} status=200 dur=14ms\n"
                for k in range(5)
            )
            post = "".join(
                f"2026-12-23T14:{20+k:02d}:{20+k:02d}Z INFO req={''.join(rng.choice(_HEX) for _ in range(16))} path=/v1/items/{200+k} status=200 dur=19ms\n"
                for k in range(5)
            ).rstrip("\n")
            pw = f"Kw{rng.randint(2,9)}!{words_a[i % len(words_a)]}-{words_b[(i + 2) % len(words_b)].title()}"
            uri = f"postgres://svc:{pw}@db.internal:5432/app"
            parts = [(pre + "2026-12-23T14:19:31Z ERROR db connect failed dsn=", None), (uri, "DB_CONNECTION_URI"), ("\n" + post, None)]
            crit = True
        out.append(_make_example(f"x9_pos_span_{i:02d}", "en", "pos:jwt_and_single_span", parts, is_critical=crit))

    # 11. pos:multilingual_chat_secrets (20) — plain passwords & vendor tokens across 8 languages
    ghp_pre = "gh" + "p_"
    sk_pre = "sk-" + "proj-"
    ml_tpls = [
        ("en", "The staging password is ", " — please rotate it after testing."),
        ("de", "Das Passwort für den Staging-Server ist ", ", bitte nicht ins Ticket schreiben."),
        ("es", "La contraseña de producción es ", ", úsala solo para depurar."),
        ("fr", "Voici le mot de passe admin : ", " pour accéder au serveur."),
        ("pt", "A senha do banco de staging é ", ", apague depois do teste."),
        ("ja", "ステージング環境のパスワードは ", " です。共有しないでください。"),
        ("zh", "生产环境的管理员密码是 ", "，排查完请马上修改。"),
        ("ko", "스테이징 서버 비밀번호는 ", " 입니다. 외부에 공유하지 마세요."),
    ]
    for i in range(20):
        lang, pre, suf = ml_tpls[i % len(ml_tpls)]
        if i % 4 == 3:
            tok = f"{ghp_pre}{''.join(rng.choice(_ALNUM) for _ in range(36))}" if i % 8 == 3 else f"{sk_pre}{''.join(rng.choice(_ALNUM) for _ in range(44))}"
            lbl = "DEV_CICD_TOKEN" if tok.startswith(ghp_pre) else "AI_API_KEY"
            parts = [(pre.replace("password", "token").replace("Passwort", "Token"), None), (tok, lbl), (suf, None)]
        else:
            pw = f"{words_a[i % len(words_a)]}-{words_b[(i + 4) % len(words_b)]}-{rng.randint(100, 999)}!"
            parts = [(pre, None), (pw, "GENERIC_PASSWORD_SECRET"), (suf, None)]
        out.append(_make_example(f"x9_pos_ml_{i:02d}", lang, "pos:multilingual_chat_secrets", parts))

    return out


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_and_save_x9(root: Path | None = None, update_manifest: bool = False) -> Path:
    repo = root or Path(__file__).resolve().parents[1]
    out_path = repo / "eval" / "x9_chat_ids_regression.jsonl"
    examples = build_x9_examples()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for ex in examples:
            row = asdict(ex)
            if row.get("context") is None:
                row.pop("context", None)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    sha = _file_sha256(out_path)
    if update_manifest:
        mpath = repo / "eval" / "suite_manifest.json"
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        manifest["suites"][out_path.name] = {"rows": len(examples), "sha256": sha}
        manifest["suites"] = dict(sorted(manifest["suites"].items()))
        mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[X9 Builder] Wrote {len(examples)} rows -> {out_path} (sha256={sha})")
    return out_path


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Build deterministic locked X9 regression eval suite.")
    p.add_argument("--update-manifest", action="store_true", help="Record X9 SHA-256 in eval/suite_manifest.json.")
    args = p.parse_args()
    build_and_save_x9(update_manifest=args.update_manifest)
