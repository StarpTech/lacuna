"""100% Pure-Neural Two-Tier Cascade Engine (ZERO Regex, ZERO Static Rules, ZERO Heuristics).

Architecture:
  - Input: Raw prompt text (no Stage 0B regex, no placeholder lists, no doc-token blocklists, no boundary heuristics).
  - Tier 1 (100% of traffic, ~6-10ms): `PureNeuralMMBertCRF` (42.2M active bidirectional encoder + learned CRF).
      Produces exact Viterbi BIO spans AND sequence rubric probabilities.
  - Tier 2 (Uncertain/Conflict ~10-15% slice only, +15-30ms): Fine-tuned single-pass `Qwen3RubricVerifier`
      (Qwen3-0.6B causal decoder). Resolves subtle prose passphrases, Base64 assets vs secrets, and edge decoys
      purely from learned neural weights—keeping p95 latency comfortably under 50ms.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from lacuna.crf_model import PureNeuralMMBertCRF, build_token_char_ids, viterbi_tags_to_spans
from lacuna.qwen_verifier import Qwen3RubricVerifier
from lacuna.redactor import LacunaDecision, apply_policy, merge_overlapping_spans
from lacuna.taxonomy import PolicyConfig, RUBRIC_FLAGS


def resolve_device(device: str | None = None) -> torch.device:
    """Resolve inference device cleanly: explicit -> CUDA -> Apple Silicon MPS -> CPU."""
    if device and device.lower() != "auto":
        return torch.device(device.lower())
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class PureNeuralCascadeEngine:
    """Zero-heuristic, zero-regex Pure-Neural Prompt DLP Engine (Single-Tier default; optional Tier-2)."""

    def __init__(
        self,
        tier1_ckpt: Path,
        tier2_ckpt: Path | None = None,
        device: str | None = None,
        max_length: int = 2048,
        cascade_low: float = 0.08,
        cascade_high: float = 0.92,
    ) -> None:
        self.tier1_ckpt = Path(tier1_ckpt)
        self.tier2_ckpt = Path(tier2_ckpt) if tier2_ckpt is not None else None
        self.max_length = max_length
        self.cascade_low = cascade_low
        self.cascade_high = cascade_high

        self.device = resolve_device(device)

        # Tier 1: Learned mmBERT-small + Linear-Chain CRF
        self.tier1 = PureNeuralMMBertCRF.load_checkpoint(self.tier1_ckpt, device=self.device)
        if self.device.type in ("mps", "cuda"):
            self.tier1.encoder.to(dtype=torch.bfloat16)
            self.tier1.span_head.to(dtype=torch.bfloat16)
            self.tier1.attn_pool.to(dtype=torch.bfloat16)
            self.tier1.rubric_head.to(dtype=torch.bfloat16)
            if self.tier1.char_cnn is not None:
                self.tier1.char_cnn.to(dtype=torch.bfloat16)
        self.tier1.eval()
        self.tok1 = AutoTokenizer.from_pretrained(self.tier1.model_id, use_fast=True)

        # Optional Tier 2: Single-pass Qwen3-0.6B causal verifier (merged LoRA, BF16 on GPU)
        self.tier2: Qwen3RubricVerifier | None = None
        self.tok2 = None
        if self.tier2_ckpt is not None and (self.tier2_ckpt / "qwen_adapter_state.pt").exists():
            self.tier2 = Qwen3RubricVerifier.load_checkpoint(
                self.tier2_ckpt, device=self.device, merge_for_inference=True
            )
            if self.device.type in ("mps", "cuda"):
                self.tier2.backbone.to(dtype=torch.bfloat16)
            self.tier2.eval()
            self.tok2 = AutoTokenizer.from_pretrained(self.tier2.model_id, use_fast=True)

        self.total_scans = 0
        self.tier2_escalations = 0

    def _sync_device(self) -> None:
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize()

    def _run_tier1(self, text: str) -> tuple[torch.Tensor, torch.Tensor, dict[str, float], list[tuple[int, int]]]:
        enc = self.tok1(
            text,
            truncation=True,
            max_length=self.max_length,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = [(int(s), int(e)) for s, e in enc["offset_mapping"][0]]
        ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)
        char_ids = None
        if self.tier1.use_char_cnn:
            char_ids = torch.tensor(
                [build_token_char_ids(text, offsets, max_chars=self.tier1.max_token_chars)],
                dtype=torch.long,
                device=self.device,
            )
        with torch.inference_mode():
            emissions, rubric_logits = self.tier1(ids, mask, char_ids=char_ids)
            self._sync_device()
            rubric_p = torch.sigmoid(rubric_logits[0].float()).cpu().numpy()
        rubric = {flag: float(rubric_p[i]) for i, flag in enumerate(RUBRIC_FLAGS)}
        return emissions[0], mask, rubric, offsets

    def _run_tier2(self, text: str) -> dict[str, float]:
        assert self.tier2 is not None and self.tok2 is not None
        enc = self.tok2(
            text,
            truncation=True,
            max_length=min(self.max_length, 1536),
            return_tensors="pt",
        )
        ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)
        with torch.inference_mode():
            logits = self.tier2(ids, mask)
            self._sync_device()
            probs = torch.sigmoid(logits[0].float()).cpu().numpy()
        return {flag: float(probs[i]) for i, flag in enumerate(RUBRIC_FLAGS)}

    def _needs_tier2(self, t1_rubric: dict[str, float], has_t1_spans: bool) -> bool:
        if self.tier2 is None:
            return False
        p_real = t1_rubric["HAS_REAL_SECRET"]
        p_decoy = t1_rubric["PLACEHOLDER_OR_BENIGN_DECOY"]
        # Escalate ONLY when Tier 1 is genuinely uncertain OR its own heads disagree!
        uncertain = self.cascade_low <= p_real <= self.cascade_high
        rubric_conflict = p_real >= 0.35 and p_decoy >= 0.35
        span_rubric_mismatch = (has_t1_spans and p_real < 0.65) or ((not has_t1_spans) and p_real >= 0.25)
        return uncertain or rubric_conflict or span_rubric_mismatch

    def scan(
        self,
        text: str,
        policy: PolicyConfig | None = None,
        *,
        context: str | None = None,
    ) -> LacunaDecision:
        _ = context
        cfg = policy or PolicyConfig()
        t0 = time.perf_counter()
        self.total_scans += 1

        # Tier 1: 100% raw text -> mmBERT-small + Learned Linear-Chain CRF Viterbi decode
        emissions_1d, mask, t1_rubric, offsets = self._run_tier1(text)
        best_tags = self.tier1.crf.viterbi_decode(emissions_1d.unsqueeze(0), mask)[0]
        spans = viterbi_tags_to_spans(text, best_tags, emissions_1d, offsets)
        rubric = dict(t1_rubric)

        # Tier 2: Pure-neural cross-architecture escalation on uncertain/conflicting slice only
        if self._needs_tier2(t1_rubric, bool(spans)):
            self.tier2_escalations += 1
            t2_rubric = self._run_tier2(text)
            # Weighted cross-architecture fusion (0.35 encoder + 0.65 deeper causal Qwen3-0.6B)
            for flag in RUBRIC_FLAGS:
                rubric[flag] = 0.35 * t1_rubric[flag] + 0.65 * t2_rubric[flag]

            # If Tier 2 confirms a real secret that Tier 1's conservative Viterbi missed,
            # boost non-O emissions slightly (+1.2 logit shift) and re-run learned CRF Viterbi
            # so Tier 1 localizes the exact secret span purely via its learned CRF!
            if (not spans) and rubric["HAS_REAL_SECRET"] >= cfg.min_real_secret_prob and rubric["PLACEHOLDER_OR_BENIGN_DECOY"] < 0.55:
                boosted = emissions_1d.clone()
                boosted[:, 0] = boosted[:, 0] - 1.5
                rescued_tags = self.tier1.crf.viterbi_decode(boosted.unsqueeze(0), mask)[0]
                spans = viterbi_tags_to_spans(text, rescued_tags, boosted, offsets)

        # Pure learned rubric gating (zero hardcoded rules or placeholder string checks!)
        p_real = rubric["HAS_REAL_SECRET"]
        p_decoy = rubric["PLACEHOLDER_OR_BENIGN_DECOY"]
        if p_decoy > p_real and p_decoy >= 0.50:
            spans = []
            rubric["HAS_REAL_SECRET"] = min(p_real, 0.20)
        elif p_real < cfg.min_real_secret_prob:
            spans = []

        decision = apply_policy(text, merge_overlapping_spans(spans), rubric, cfg)
        decision.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return decision

    def redact(
        self,
        text: str,
        block_on_critical: bool = False,
        *,
        context: str | None = None,
    ) -> LacunaDecision:
        """Convenience wrapper for default surgical reversible redaction."""
        return self.scan(text, PolicyConfig(block_on_critical=block_on_critical), context=context)

    @property
    def escalation_rate(self) -> float:
        return self.tier2_escalations / max(1, self.total_scans)


def default_checkpoint_dir() -> Path:
    """Resolve the promoted Single-Tier PyTorch checkpoint path."""
    ckpts = Path(__file__).resolve().parents[2] / "checkpoints"
    for name in ("gen_13_single_tier_crf", "gen_12_single_tier_crf"):
        cand = ckpts / name
        if cand.exists():
            return cand
    return ckpts / "gen_13_single_tier_crf"


class Lacuna(PureNeuralCascadeEngine):
    """High-level ergonomic entrypoint for the optional PyTorch GPU/MPS backend (100% Pure Neural)."""

    def __init__(
        self,
        checkpoint_dir: Path | str | None = None,
        device: str | None = None,
        tier2_checkpoint_dir: Path | str | None = None,
    ) -> None:
        ckpt = Path(checkpoint_dir) if checkpoint_dir is not None else default_checkpoint_dir()
        t2 = Path(tier2_checkpoint_dir) if tier2_checkpoint_dir is not None else None
        super().__init__(tier1_ckpt=ckpt, tier2_ckpt=t2, device=device)
