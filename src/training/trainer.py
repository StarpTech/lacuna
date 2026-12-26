"""Reusable 4-Way LwF-QAT + Decoupled L2-SP Trainer and Same-Basin Souping Engine for Lacuna.

Consolidates the PyTorch training, async frozen-ONNX teacher distillation, validation-NLL
temperature calibration, and same-basin model souping logic shared across generation scripts
so new rounds only need to define their dataset recipe.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from lacuna.crf_model import (
    PureNeuralMMBertCRF,
    disable_qat_fake_int8,
    enable_qat_fake_int8,
)
from lacuna.export_crf_onnx import export_gen9_onnx_bundle
from training.augmentations import OnlineInvarianceAugmentor
from training.common import (
    CharBoundaryDataset,
    LengthGroupedBatchSampler,
    audit_corpus_stats,
    calibrate_temperature,
    compute_char_boundary_loss,
    evaluate_char_boundary_model,
    make_char_boundary_collate,
    split_microbatches,
)
from training.synthetic_webdev import TrainExample, load_train_dataset


@dataclass(frozen=True)
class LwFQatConfig:
    """Hyperparameters for 7-bit reduce_range LwF-QAT + decoupled L2-SP training."""

    generation: int
    model_version: str
    epochs: int = 2
    batch_size: int = 16
    grad_accum: int = 2
    wd_sp: float = 1.5
    lr_encoder: float = 8.0e-6
    lr_head: float = 4.0e-5
    lr_crf: float = 4.0e-4
    kd_temp: float = 2.0
    replay_gt_weight: float = 0.12
    tok_kd_weight: float = 2.00
    rub_kd_weight: float = 3.00
    char_kd_weight: float = 1.00
    crf_anchor_weight: float = 0.30
    max_length: int = 640
    max_tok_budget: int = 4096
    temp_min: float = 1.05
    temp_max: float = 1.80
    p_newline: float = 0.22
    p_symbol_pw: float = 0.06
    p_punct: float = 0.04
    val_seed: int = 2026122699
    epoch_seed_base: int = 2010


def interpolate_state_dicts(
    cand_state: dict[str, Any],
    anchor_state: dict[str, Any],
    alpha: float,
) -> dict[str, Any]:
    """Compute same-basin linear weight soup `alpha * cand + (1 - alpha) * anchor`."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    out: dict[str, Any] = {}
    for k, v in cand_state.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point() and k in anchor_state:
            out[k] = (alpha * v.float() + (1.0 - alpha) * anchor_state[k].float()).to(v.dtype)
        else:
            out[k] = v
    return out


def train_lwf_qat_generation(
    *,
    anchor_ckpt_dir: Path,
    teacher_onnx_dir: Path,
    train_file: Path,
    out_ckpt_dir: Path,
    out_onnx_dir: Path,
    cfg: LwFQatConfig,
    row_kind_fn: Callable[[TrainExample], int],
    keep_raw_fn: Callable[[TrainExample], bool] | None = None,
) -> Path:
    """Run 7-bit reduce_range 4-way LwF-QAT + decoupled L2-SP polish and export ONNX bundle."""
    t0 = time.perf_counter()
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    stats = audit_corpus_stats(train_file)
    print(
        f"[Gen {cfg.generation} Corpus Audit] n={stats['total']} "
        f"pos={stats['pos_count']} ({stats['pos_ratio']*100:.1f}%) "
        f"non_en={stats['non_en_count']} ({stats['non_en_ratio']*100:.1f}%) "
        f"multi_kb={stats['length_chars']['multi_window_count']} "
        f"(p50={stats['length_chars']['p50']}ch, p90={stats['length_chars']['p90']}ch)",
        flush=True,
    )
    if stats["below_recommended_floor"]:
        print(
            f"[Gen {cfg.generation} Corpus Audit] WARNING: non-English share "
            f"({stats['non_en_ratio']*100:.1f}%) < {stats['min_non_en_ratio']*100:.0f}% floor.",
            flush=True,
        )

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    teacher_sess = ort.InferenceSession(
        str(teacher_onnx_dir / "model_int8.onnx"),
        sess_options=so,
        providers=["CPUExecutionProvider"],
    )

    model = PureNeuralMMBertCRF.load_checkpoint(anchor_ckpt_dir, device=device)
    anchor_temp = float(model.rubric_temperature.item())
    tokenizer = AutoTokenizer.from_pretrained(model.model_id, use_fast=True)

    anchor_trans = model.crf.transitions.detach().clone().float().to(device)
    anchor_start = model.crf.start_transitions.detach().clone().float().to(device)
    anchor_end = model.crf.end_transitions.detach().clone().float().to(device)
    l2sp_map: dict[int, torch.Tensor] = {
        id(p): p.detach().clone() for p in model.parameters() if p.requires_grad
    }
    n_wrapped = enable_qat_fake_int8(model, quantize_activations=True, reduce_range=True)

    all_rows = load_train_dataset(train_file)
    val_rng = random.Random(cfg.val_seed)
    idx_perm = list(range(len(all_rows)))
    val_rng.shuffle(idx_perm)
    n_val = min(900, max(450, len(all_rows) // 25))
    val_set = set(idx_perm[:n_val])
    tr_raw = [ex for idx, ex in enumerate(all_rows) if idx not in val_set]
    va_raw = [ex for idx, ex in enumerate(all_rows) if idx in val_set]

    def _build_ds(rows: list[TrainExample], aug: OnlineInvarianceAugmentor | None, seed: int) -> CharBoundaryDataset:
        if aug is not None:
            if keep_raw_fn is not None:
                keep_raw = [ex for ex in rows if keep_raw_fn(ex)]
                to_aug = [ex for ex in rows if not keep_raw_fn(ex)]
                aug_rows = keep_raw + aug.augment_corpus(to_aug, seed=seed)
            else:
                aug_rows = aug.augment_corpus(rows, seed=seed)
        else:
            aug_rows = rows
        ds = CharBoundaryDataset(aug_rows, tokenizer, max_length=cfg.max_length)
        for item, ex in zip(ds.items, aug_rows):
            item["row_kind"] = row_kind_fn(ex)
        return ds

    base_collate = make_char_boundary_collate(tokenizer.pad_token_id)

    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        out = base_collate(batch)
        out["row_kind"] = torch.tensor([int(x.get("row_kind", 0)) for x in batch], dtype=torch.long)
        return out

    va_ds = _build_ds(va_raw, None, seed=2000)
    va_sampler = LengthGroupedBatchSampler([len(x["input_ids"]) for x in va_ds.items], batch_size=32, seed=2000)
    va_loader = DataLoader(va_ds, batch_sampler=va_sampler, collate_fn=collate)

    enc_params, head_params, crf_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("crf."):
            crf_params.append(p)
        elif name.startswith("encoder."):
            enc_params.append(p)
        else:
            head_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": cfg.lr_encoder, "weight_decay": 0.0},
            {"params": head_params, "lr": cfg.lr_head, "weight_decay": 0.0},
            {"params": crf_params, "lr": cfg.lr_crf, "weight_decay": 0.0},
        ]
    )

    augmentor = OnlineInvarianceAugmentor(
        p_newline=cfg.p_newline,
        p_symbol_pw=cfg.p_symbol_pw,
        p_punct=cfg.p_punct,
    )
    ep1_ds = _build_ds(tr_raw, augmentor, seed=cfg.epoch_seed_base + 1)
    n_batches_ep = len(
        LengthGroupedBatchSampler([len(x["input_ids"]) for x in ep1_ds.items], batch_size=cfg.batch_size, seed=cfg.epoch_seed_base + 1)
    )
    total_steps = math.ceil(n_batches_ep / cfg.grad_accum) * cfg.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(30, int(0.08 * total_steps)), total_steps)

    kind_counts = Counter(row_kind_fn(ex) for ex in tr_raw)
    print(
        f"[Gen {cfg.generation} LwF-QAT] Prep {time.perf_counter()-t0:.1f}s | wrapped={n_wrapped} (7-bit reduce_range) | "
        f"train={len(tr_raw)} (replay={kind_counts[0]}, new={kind_counts[1]}) "
        f"val={len(va_raw)} epochs={cfg.epochs} wd_sp={cfg.wd_sp} T_init={anchor_temp:.3f}",
        flush=True,
    )

    def _run_teacher_on_replay(batch: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        rep_np = (batch["row_kind"] == 0).numpy()
        if not rep_np.any():
            return None
        ids_np = batch["input_ids"].numpy()[rep_np].astype(np.int64)
        mask_np = batch["attention_mask"].numpy()[rep_np].astype(np.int64)
        cids_np = batch["char_ids"].numpy()[rep_np].astype(np.int64)
        outs = teacher_sess.run(None, {"input_ids": ids_np, "attention_mask": mask_np, "char_ids": cids_np})
        return outs[0].astype(np.float32), outs[1].astype(np.float32), outs[2].astype(np.float32)

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        for ep in range(1, cfg.epochs + 1):
            tr_ds = ep1_ds if ep == 1 else _build_ds(tr_raw, augmentor, seed=cfg.epoch_seed_base + ep)
            tr_sampler = LengthGroupedBatchSampler(
                [len(x["input_ids"]) for x in tr_ds.items],
                batch_size=cfg.batch_size,
                seed=cfg.epoch_seed_base + ep,
            )
            tr_loader = DataLoader(tr_ds, batch_sampler=tr_sampler, collate_fn=collate)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            run_base = run_char = run_kl = 0.0

            batch_iter = iter(tr_loader)
            try:
                curr_batch = next(batch_iter)
                curr_fut = pool.submit(_run_teacher_on_replay, curr_batch)
            except StopIteration:
                curr_batch = None
                curr_fut = None

            step = 0
            while curr_batch is not None:
                step += 1
                try:
                    next_batch = next(batch_iter)
                    next_fut = pool.submit(_run_teacher_on_replay, next_batch)
                except StopIteration:
                    next_batch = None
                    next_fut = None

                teacher_out = curr_fut.result() if curr_fut is not None else None
                micros = split_microbatches(curr_batch, max_tok_budget=cfg.max_tok_budget)
                b_tot = curr_batch["input_ids"].shape[0]
                rep_offset = 0
                step_base = step_char = step_kl = 0.0

                for mb in micros:
                    w = mb["input_ids"].shape[0] / b_tot
                    ids = mb["input_ids"].to(device)
                    mask = mb["attention_mask"].to(device)
                    bio_y = mb["bio_targets"].to(device)
                    rub_y = mb["rubric_targets"].to(device)
                    c_ids = mb["char_ids"].to(device)
                    c_tgt = mb["char_targets"].to(device)
                    c_msk = mb["char_masks"].to(device)
                    rk = mb["row_kind"].to(device)

                    rep_m = rk == 0
                    new_m = rk == 1
                    n_rep_mb = int(rep_m.sum().item())

                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                        em, r_l, c_logits = model.forward_with_char_boundaries(ids, mask, char_ids=c_ids)
                    assert c_logits is not None

                    base_loss = em.sum() * 0.0
                    char_loss = em.sum() * 0.0

                    if new_m.any():
                        nb, _, _ = model.compute_loss(em[new_m], r_l[new_m], bio_y[new_m], rub_y[new_m], mask[new_m])
                        nc = compute_char_boundary_loss(c_logits[new_m], c_tgt[new_m], c_msk[new_m], bio_y[new_m])
                        base_loss = base_loss + 1.0 * nb
                        char_loss = char_loss + 1.0 * nc

                    if rep_m.any():
                        rb, _, _ = model.compute_loss(em[rep_m], r_l[rep_m], bio_y[rep_m], rub_y[rep_m], mask[rep_m])
                        rc = compute_char_boundary_loss(c_logits[rep_m], c_tgt[rep_m], c_msk[rep_m], bio_y[rep_m])
                        base_loss = base_loss + cfg.replay_gt_weight * rb
                        char_loss = char_loss + cfg.replay_gt_weight * rc

                    kl_total = em.sum() * 0.0
                    if teacher_out is not None and n_rep_mb > 0:
                        t_em_np, t_rl_np, t_ch_np = teacher_out
                        t_em = torch.from_numpy(t_em_np[rep_offset : rep_offset + n_rep_mb]).to(device)
                        t_rl = torch.from_numpy(t_rl_np[rep_offset : rep_offset + n_rep_mb]).to(device)
                        t_ch = torch.from_numpy(t_ch_np[rep_offset : rep_offset + n_rep_mb]).to(device)
                        rep_offset += n_rep_mb

                        r_valid = bio_y[rep_m] != -100
                        if r_valid.any():
                            tok_kd = F.kl_div(
                                F.log_softmax(em[rep_m].float()[r_valid] / cfg.kd_temp, dim=-1),
                                F.softmax(t_em[r_valid] / cfg.kd_temp, dim=-1),
                                reduction="batchmean",
                            ) * (cfg.kd_temp ** 2)
                        else:
                            tok_kd = em.sum() * 0.0

                        s_rub = r_l[rep_m].float()
                        tp = torch.sigmoid(t_rl / cfg.kd_temp)
                        rub_kd = -(
                            tp * F.logsigmoid(s_rub / cfg.kd_temp)
                            + (1.0 - tp) * F.logsigmoid(-s_rub / cfg.kd_temp)
                        ).mean() * (cfg.kd_temp ** 2)

                        r_cmsk = c_msk[rep_m]
                        s_ch = c_logits[rep_m].float()
                        t_ch_p = torch.sigmoid(t_ch / cfg.kd_temp)
                        ch_bce = -(
                            t_ch_p * F.logsigmoid(s_ch / cfg.kd_temp)
                            + (1.0 - t_ch_p) * F.logsigmoid(-s_ch / cfg.kd_temp)
                        ) * (cfg.kd_temp ** 2)
                        char_kd = (ch_bce * r_cmsk).sum() / r_cmsk.sum().clamp(min=1.0)

                        crf_anchor = (
                            F.mse_loss(model.crf.transitions.float(), anchor_trans)
                            + F.mse_loss(model.crf.start_transitions.float(), anchor_start)
                            + F.mse_loss(model.crf.end_transitions.float(), anchor_end)
                        )
                        kl_total = (
                            cfg.tok_kd_weight * tok_kd
                            + cfg.rub_kd_weight * rub_kd
                            + cfg.char_kd_weight * char_kd
                            + cfg.crf_anchor_weight * crf_anchor
                        )

                    loss = (base_loss + 1.0 * char_loss + kl_total) * w
                    (loss / cfg.grad_accum).backward()
                    step_base += float(base_loss.item()) * w
                    step_char += float(char_loss.item()) * w
                    step_kl += float(kl_total.item()) * w

                run_base += step_base
                run_char += step_char
                run_kl += step_kl

                if step % cfg.grad_accum == 0 or next_batch is None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    with torch.no_grad():
                        for pg in optimizer.param_groups:
                            alpha_sp = pg["lr"] * cfg.wd_sp
                            for p in pg["params"]:
                                p0 = l2sp_map.get(id(p))
                                if p0 is not None:
                                    p.add_(p0 - p, alpha=alpha_sp)
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                if step % 300 == 0 or next_batch is None:
                    print(
                        f"  [Gen {cfg.generation}] ep={ep}/{cfg.epochs} step={step}/{len(tr_loader)} "
                        f"base={run_base/step:.4f} char={run_char/step:.4f} kl={run_kl/step:.4f} "
                        f"lr={scheduler.get_last_lr()[0]:.2e} elapsed={time.perf_counter()-t_start:.1f}s",
                        flush=True,
                    )

                curr_batch, curr_fut = next_batch, next_fut

            vl, vc, mix_acc, mix_ok, mix_tot = evaluate_char_boundary_model(model, va_loader, device)
            print(
                f"==> [Gen {cfg.generation}] EP {ep} VAL | val_loss={vl:.4f} | val_char={vc:.4f} | "
                f"fused_byte_acc={mix_acc:.2f}% ({mix_ok}/{mix_tot}) | elapsed={time.perf_counter()-t_start:.1f}s",
                flush=True,
            )

    disable_qat_fake_int8(model)
    model.eval()
    all_l: list[torch.Tensor] = []
    all_y: list[torch.Tensor] = []
    with torch.inference_mode():
        for batch in va_loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            c_ids = batch["char_ids"].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                _, rl, _ = model.forward_with_char_boundaries(ids, mask, char_ids=c_ids)
            all_l.append((rl * model.rubric_temperature).float().cpu())
            all_y.append(batch["rubric_targets"].float().cpu())
    best_t = calibrate_temperature(torch.cat(all_l), torch.cat(all_y))
    final_t = max(cfg.temp_min, min(cfg.temp_max, float(best_t)))
    model.rubric_temperature.fill_(final_t)

    model.save_checkpoint(
        out_ckpt_dir,
        extra_meta={
            "generation": cfg.generation,
            "model_version": cfg.model_version,
            "backbone": model.model_id,
            "train_corpus": train_file.name,
            "qat_reduce_range": True,
            "calibrated_temperature": round(final_t, 4),
            "raw_best_temperature": round(float(best_t), 4),
            "train_seconds": round(time.perf_counter() - t_start, 1),
            "corpus_non_en_ratio": round(float(stats["non_en_ratio"]), 4),
        },
    )
    print(f"[Gen {cfg.generation}] Calibrated T={final_t:.3f} (raw={best_t:.3f}) -> exporting {out_onnx_dir}...", flush=True)
    meta = export_gen9_onnx_bundle(ckpt_dir=out_ckpt_dir, out_dir=out_onnx_dir, save_bf16_safetensors=True, generation=cfg.generation)
    print(
        f"[DONE] Exported Gen {cfg.generation} ONNX bundle -> {out_onnx_dir} "
        f"({meta['files']['model_int8.onnx']['size_mb']} MB)",
        flush=True,
    )
    return out_ckpt_dir


def build_same_basin_soups(
    *,
    root: Path,
    anchor_ckpt_dir: Path,
    cand_ckpt_dir: Path,
    alphas: list[float],
    generation: int,
    prefix: str,
    anchor_label: str = "anchor",
    cand_label: str = "cand",
    temp_min: float = 1.05,
    temp_max: float = 1.80,
) -> list[Path]:
    """Build same-basin soups `alpha * cand + (1 - alpha) * anchor` and export outlier-safe INT8 ONNX."""
    s_anchor = torch.load(anchor_ckpt_dir / "model_state.pt", map_location="cpu", weights_only=True)
    s_cand = torch.load(cand_ckpt_dir / "model_state.pt", map_location="cpu", weights_only=True)
    cfg_cand = json.loads((cand_ckpt_dir / "lacuna_config.json").read_text(encoding="utf-8"))
    cfg_anchor = json.loads((anchor_ckpt_dir / "lacuna_config.json").read_text(encoding="utf-8"))

    t_anchor = max(temp_min, min(temp_max, float(cfg_anchor.get("raw_best_temperature", cfg_anchor.get("rubric_temperature", 1.25)))))
    t_cand = max(temp_min, min(temp_max, float(cfg_cand.get("raw_best_temperature", cfg_cand.get("rubric_temperature", t_anchor)))))

    exported: list[Path] = []
    for alpha in alphas:
        tag = f"{int(round(alpha * 100))}_{int(round((1.0 - alpha) * 100))}"
        ckpt_dir = root / "checkpoints" / f"{prefix}_{tag}_single_tier_crf"
        onnx_dir = root / "checkpoints" / f"{prefix}_{tag}_onnx"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        sd = interpolate_state_dicts(s_cand, s_anchor, alpha)
        soup_t = alpha * t_cand + (1.0 - alpha) * t_anchor
        if "rubric_temperature" in sd:
            sd["rubric_temperature"] = torch.tensor(soup_t, dtype=sd["rubric_temperature"].dtype)
        cfg = dict(cfg_cand)
        cfg["variant"] = f"{prefix}_{tag}"
        cfg["soup_weights"] = {cand_label: alpha, anchor_label: round(1.0 - alpha, 4)}
        cfg["rubric_temperature"] = round(soup_t, 4)
        torch.save(sd, ckpt_dir / "model_state.pt")
        (ckpt_dir / "lacuna_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        meta = export_gen9_onnx_bundle(ckpt_dir=ckpt_dir, out_dir=onnx_dir, save_bf16_safetensors=True, generation=generation)
        print(
            f"[Soup {prefix}_{tag}] T={soup_t:.3f} -> {onnx_dir} "
            f"({meta['files']['model_int8.onnx']['size_mb']} MB)",
            flush=True,
        )
        exported.append(onnx_dir)
    return exported
