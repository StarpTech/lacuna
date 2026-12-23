"""Fast M5 Pro MPS trainer for Dual-Head mmBERT-small / mmBERT-base with Temperature Calibration."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from training.synthetic_webdev import TrainExample
from lacuna.model import DualHeadLacuna
from lacuna.taxonomy import BIO_LABEL2ID


def align_spans_to_bio(
    offsets: list[tuple[int, int]],
    spans: Sequence[tuple[int, int, str]],
) -> list[int]:
    """Map character-level spans to exact token-level BIO tag IDs."""
    tags = [0] * len(offsets)  # 0 == 'O'
    for idx, (ts, te) in enumerate(offsets):
        if te <= ts:
            tags[idx] = -100  # special / padding token
            continue
        for sp_s, sp_e, label in spans:
            if te <= sp_s or ts >= sp_e:
                continue
            # Token overlaps span
            is_begin = (idx == 0) or (tags[idx - 1] not in (BIO_LABEL2ID[f"B-{label}"], BIO_LABEL2ID[f"I-{label}"]))
            tags[idx] = BIO_LABEL2ID[f"B-{label}"] if is_begin else BIO_LABEL2ID[f"I-{label}"]
            break
    return tags


class SecretDataset(Dataset):
    def __init__(
        self,
        examples: Sequence[TrainExample],
        tokenizer: AutoTokenizer,
        max_length: int = 768,
    ) -> None:
        self.items: list[dict[str, object]] = []
        for ex in examples:
            enc = tokenizer(
                ex.text,
                truncation=True,
                max_length=max_length,
                return_offsets_mapping=True,
            )
            offsets = [(int(s), int(e)) for s, e in enc["offset_mapping"]]
            spans = [(sp.start, sp.end, sp.label) for sp in ex.spans]
            bio = align_spans_to_bio(offsets, spans)
            self.items.append(
                {
                    "input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                    "bio_targets": bio,
                    "rubric_targets": list(ex.rubric),
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, object]:
        return self.items[idx]


def make_collate_fn(pad_token_id: int):
    """Dynamic per-batch unpadded collation: pad only to longest example in each batch."""

    def collate(batch: list[dict[str, object]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids = []
        attention_mask = []
        bio_targets = []
        rubric_targets = []
        for x in batch:
            n = len(x["input_ids"])
            pad = max_len - n
            input_ids.append(x["input_ids"] + [pad_token_id] * pad)
            attention_mask.append(x["attention_mask"] + [0] * pad)
            bio_targets.append(x["bio_targets"] + [-100] * pad)
            rubric_targets.append(x["rubric_targets"])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "bio_targets": torch.tensor(bio_targets, dtype=torch.long),
            "rubric_targets": torch.tensor(rubric_targets, dtype=torch.float32),
        }

    return collate


@dataclass
class TrainConfig:
    model_id: str = "jhu-clsp/mmBERT-small"
    epochs: int = 3
    batch_size: int = 16
    grad_accum: int = 2
    encoder_lr: float = 7e-5
    head_lr: float = 3e-4
    weight_decay: float = 0.01
    max_length: int = 640
    seed: int = 42


def calibrate_rubric_temperature(
    model: DualHeadLacuna,
    val_loader: DataLoader,
    device: torch.device,
) -> float:
    """Grid-search optimal temperature T on validation rubric logits to minimize NLL (ECE calibration)."""
    model.eval()
    all_logits = []
    all_targets = []
    with torch.inference_mode():
        for batch in val_loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            _, r_logits = model(ids, mask)
            # Undo existing temperature before searching
            all_logits.append((r_logits * model.rubric_temperature).float().cpu())
            all_targets.append(batch["rubric_targets"].float().cpu())
    logits = torch.cat(all_logits, dim=0)
    targets = torch.cat(all_targets, dim=0)

    best_t = 1.0
    best_nll = float("inf")
    for t_step in range(5, 31):
        t_val = t_step / 10.0
        nll = torch.nn.functional.binary_cross_entropy_with_logits(logits / t_val, targets).item()
        if nll < best_nll:
            best_nll = nll
            best_t = t_val
    model.rubric_temperature.fill_(best_t)
    return best_t


def train_dual_head(
    examples: Sequence[TrainExample],
    out_dir: Path,
    cfg: TrainConfig | None = None,
    generation: int = 0,
) -> dict[str, float]:
    cfg = cfg or TrainConfig()
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)

    data = list(examples)
    rng.shuffle(data)
    val_size = max(120, int(0.10 * len(data)))
    val_data = data[:val_size]
    train_data = data[val_size:]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, use_fast=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    t_tok = time.perf_counter()
    train_ds = SecretDataset(train_data, tokenizer, max_length=cfg.max_length)
    val_ds = SecretDataset(val_data, tokenizer, max_length=cfg.max_length)
    collate_fn = make_collate_fn(pad_id)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_fn)

    model = DualHeadLacuna(model_id=cfg.model_id).to(device)

    # Differential LR: conservative on pretrained multilingual encoder, faster on fresh dual heads
    encoder_params = [p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": cfg.encoder_lr, "weight_decay": cfg.weight_decay},
            {"params": head_params, "lr": cfg.head_lr, "weight_decay": cfg.weight_decay},
        ]
    )

    total_steps = math.ceil(len(train_loader) / cfg.grad_accum) * cfg.epochs
    warmup_steps = max(10, int(0.10 * total_steps))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    print(
        f"[Train Gen {generation}] model={cfg.model_id} device={device} "
        f"train={len(train_data)} val={len(val_data)} epochs={cfg.epochs} "
        f"(tokenized in {time.perf_counter() - t_tok:.1f}s)"
    )

    t_start = time.perf_counter()
    use_bf16 = device.type == "mps"
    best_val_loss = float("inf")
    last_train_loss = 0.0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        steps_in_epoch = 0

        for step, batch in enumerate(train_loader, start=1):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            bio_y = batch["bio_targets"].to(device)
            rub_y = batch["rubric_targets"].to(device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                span_logits, rubric_logits = model(ids, mask)
                loss, _, _ = model.compute_loss(span_logits, rubric_logits, bio_y, rub_y)
                scaled_loss = loss / cfg.grad_accum

            scaled_loss.backward()
            running_loss += float(loss.item())
            steps_in_epoch += 1

            if step % cfg.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        # Validation pass
        model.eval()
        val_loss = 0.0
        val_steps = 0
        with torch.inference_mode():
            for batch in val_loader:
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                bio_y = batch["bio_targets"].to(device)
                rub_y = batch["rubric_targets"].to(device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    s_l, r_l = model(ids, mask)
                    v_loss, _, _ = model.compute_loss(s_l, r_l, bio_y, rub_y)
                val_loss += float(v_loss.item())
                val_steps += 1

        last_train_loss = running_loss / max(1, steps_in_epoch)
        avg_val = val_loss / max(1, val_steps)
        elapsed = time.perf_counter() - t_start
        print(
            f"  Epoch {epoch}/{cfg.epochs} | train_loss={last_train_loss:.4f} | val_loss={avg_val:.4f} | elapsed={elapsed:.1f}s"
        )
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            model.save_checkpoint(out_dir, extra_meta={"generation": generation, "best_val_loss": round(best_val_loss, 4)})

    # Reload best weights, calibrate temperature on val split, and re-save
    best_model = DualHeadLacuna.load_checkpoint(out_dir, device=device)
    temp = calibrate_rubric_temperature(best_model, val_loader, device)
    best_model.save_checkpoint(
        out_dir,
        extra_meta={
            "generation": generation,
            "best_val_loss": round(best_val_loss, 4),
            "calibrated_rubric_temperature": temp,
            "train_seconds": round(time.perf_counter() - t_start, 1),
        },
    )
    print(f"  [Calibrated] rubric_temperature={temp:.2f} | saved -> {out_dir}")
    return {
        "train_loss": round(last_train_loss, 4),
        "val_loss": round(best_val_loss, 4),
        "rubric_temperature": temp,
        "train_seconds": round(time.perf_counter() - t_start, 1),
    }
