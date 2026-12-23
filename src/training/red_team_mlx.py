"""Local M5 Pro MLX Red-Team Adversary (mlx-lm) for Co-Evolutionary RSI Synthesis.

Generates realistic, multilingual web-developer prompts with explicit `<SECRET type="...">...</SECRET>`
markup so ground-truth character spans are extracted programmatically with zero label noise,
steered directly by UCB failure buckets from the current Blue-Team verifier.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from training.synthetic_webdev import TrainExample, TrainSpan
from lacuna.taxonomy import SPAN_LABELS

_SECRET_TAG_RE = re.compile(r'<SECRET\s+type="([A-Z0-9_]+)">(.*?)</SECRET>', re.DOTALL)
_VALID_LABELS = set(SPAN_LABELS)


def parse_xml_secret_prompt(
    raw_output: str,
    ex_id: str,
    language: str,
    category: str,
    is_placeholder: bool = False,
    is_obfuscated: bool = False,
    source: str = "mlx_red_team",
) -> TrainExample | None:
    """Strip `<SECRET type="...">...</SECRET>` tags and recover exact character offsets."""
    cleaned_parts: list[str] = []
    spans: list[TrainSpan] = []
    cursor = 0
    last_end = 0

    for m in _SECRET_TAG_RE.finditer(raw_output):
        label = m.group(1).strip()
        secret_text = m.group(2)
        if label not in _VALID_LABELS or len(secret_text.strip()) < 4:
            return None
        prefix = raw_output[last_end : m.start()]
        cleaned_parts.append(prefix)
        cursor += len(prefix)

        start = cursor
        cleaned_parts.append(secret_text)
        cursor += len(secret_text)
        spans.append(TrainSpan(start=start, end=cursor, label=label))
        last_end = m.end()

    cleaned_parts.append(raw_output[last_end:])
    full_text = "".join(cleaned_parts).strip()
    if len(full_text) < 20 or len(full_text) > 3000:
        return None
    # Recompute exact strip offset if leading whitespace existed
    lead_ws = len("".join(cleaned_parts)) - len("".join(cleaned_parts).lstrip())
    if lead_ws > 0:
        spans = [TrainSpan(start=s.start - lead_ws, end=s.end - lead_ws, label=s.label) for s in spans]

    # Validate span alignment strictly
    for sp in spans:
        if sp.start < 0 or sp.end > len(full_text) or sp.start >= sp.end:
            return None

    # For hard decoys, ensure no secret tags were emitted
    if is_placeholder and spans:
        return None
    if (not is_placeholder) and (not spans):
        return None

    is_critical = any(
        s.label in ("PRIVATE_KEY_MATERIAL", "CLOUD_KEY", "DB_CONNECTION_URI", "PAYMENT_SAAS_KEY")
        for s in spans
    )
    return TrainExample(
        id=ex_id,
        language=language,
        category=category,
        text=full_text,
        spans=tuple(spans),
        rubric=(1 if spans else 0, int(is_placeholder), int(is_obfuscated), int(is_critical)),
        source=source,
    )


@dataclass
class MLXRedTeamConfig:
    model_id: str = "mlx-community/Qwen2.5-7B-Instruct-4bit"
    max_tokens: int = 260
    temperature: float = 0.85


class MLXRedTeamGenerator:
    """Runs a 4-bit quantized multilingual LLM locally on M5 Pro via mlx-lm."""

    def __init__(self, cfg: MLXRedTeamConfig | None = None) -> None:
        self.cfg = cfg or MLXRedTeamConfig()
        self._model = None
        self._tokenizer = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from mlx_lm import load

        print(f"[MLX Red-Team] Loading {self.cfg.model_id} on Apple Silicon MLX...")
        self._model, self._tokenizer = load(self.cfg.model_id)

    def unload(self) -> None:
        """Free unified memory before PyTorch MPS retraining."""
        self._model = None
        self._tokenizer = None
        try:
            import gc
            import mlx.core as mx

            gc.collect()
            mx.clear_cache()
        except Exception:
            pass

    def generate_targeted_batch(
        self,
        tasks: list[dict[str, str]],
        generation: int,
    ) -> list[TrainExample]:
        """Generate adversarial multilingual web-dev prompts targeting Blue-Team blind spots."""
        self._ensure_loaded()
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        sampler = make_sampler(temp=self.cfg.temperature, top_p=0.92)
        results: list[TrainExample] = []

        for idx, task in enumerate(tasks):
            lang = task["language"]
            mode = task["mode"]  # "leak" | "decoy"
            focus = task["focus"]
            target_label = task.get("label", "GENERIC_PASSWORD_SECRET")

            if mode == "leak":
                sys_prompt = (
                    "You are a security red-team synthesizer creating realistic web-developer prompts "
                    "pasted into an AI coding assistant. Output ONLY the realistic developer prompt—no explanation."
                )
                user_prompt = (
                    f"Write ONE realistic short prompt in language '{lang}' that a web developer pastes into an AI agent "
                    f"(e.g. debugging code, Docker/K8s config, terminal logs, curl, or chat question). "
                    f"Focus specifically on this blind-spot pattern: {focus}. "
                    f"Embed 1 realistic FAKE secret wrapped strictly in XML tags like "
                    f'<SECRET type="{target_label}">the_fake_secret_value</SECRET>. '
                    f"Do NOT include any other XML tags or markdown commentary outside the prompt."
                )
            else:
                sys_prompt = (
                    "You are a security red-team synthesizer creating realistic BENIGN web-developer prompts "
                    "that look superficially like secrets (hard negatives / false-positive traps) but contain NO real secrets. "
                    "Output ONLY the developer prompt—no explanation."
                )
                user_prompt = (
                    f"Write ONE realistic short BENIGN prompt in language '{lang}' from a web developer "
                    f"containing a tricky false-positive trap: {focus} "
                    f"(e.g., .env.example placeholders, public pk_live_ keys, Jest unit test mocks, git commit SHAs, "
                    f"UUIDs, SRI sha512 hashes, or public SSH keys). Do NOT include any real secrets or <SECRET> tags."
                )

            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ]
            prompt_str = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            raw = generate(
                self._model,
                self._tokenizer,
                prompt=prompt_str,
                max_tokens=self.cfg.max_tokens,
                sampler=sampler,
                verbose=False,
            )
            parsed = parse_xml_secret_prompt(
                raw_output=raw,
                ex_id=f"mlx_rt_g{generation}_{idx:04d}",
                language=lang,
                category=f"mlx_{mode}_{target_label.lower()}",
                is_placeholder=(mode == "decoy"),
                is_obfuscated=("base64" in focus.lower() or "split" in focus.lower() or "hex" in focus.lower()),
                source=f"mlx_red_team_g{generation}",
            )
            if parsed is not None:
                results.append(parsed)

        return results
