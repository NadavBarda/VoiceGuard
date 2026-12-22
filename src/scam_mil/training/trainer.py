"""RTX 3070 optimized bf16 MIL trainer, full 3-tier evaluator, and sweep utilities."""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from rich.console import Console
from rich.table import Table
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from scam_mil.config import AppConfig, load_config, save_config
from scam_mil.data.dataset import (
    DialogueRecord,
    MILBagCollator,
    MILBagDataset,
    load_scam_dialogue_splits,
)
from scam_mil.data.preprocessing import format_dialogue, format_turns
from scam_mil.data.stitching import StitchedSample, build_needle_benchmark
from scam_mil.data.windowing import slice_windows
from scam_mil.evaluation.heatmap import generate_html_report
from scam_mil.evaluation.metrics import (
    DialoguePrediction,
    calibrate_threshold,
    compute_tier1_bag_metrics,
    compute_tier2_deletion_faithfulness,
    compute_tier2_needle_metrics,
)
from scam_mil.inference.predictor import WindowPredictor, load_predictor
from scam_mil.model.losses import MILCompositeLoss
from scam_mil.model.mil_model import MILScamDetector


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device_and_amp(
    precision: Literal["bf16", "fp16", "fp32"],
) -> tuple[torch.device, torch.dtype | None, bool]:
    if not torch.cuda.is_available():
        return torch.device("cpu"), None, False
    device = torch.device("cuda")
    if precision == "bf16" and torch.cuda.is_bf16_supported():
        return device, torch.bfloat16, False
    if precision == "fp16":
        return device, torch.float16, True
    return device, None, False


def _build_optimizer(model: MILScamDetector, cfg: AppConfig) -> torch.optim.AdamW:
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm.weight", "layer_norm.bias")
    encoder_decay, encoder_no_decay = [], []
    head_decay, head_no_decay = [], []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = any(nd in name for nd in no_decay)
        is_encoder = name.startswith("window_classifier.encoder")
        if is_encoder:
            (encoder_no_decay if is_no_decay else encoder_decay).append(param)
        else:
            (head_no_decay if is_no_decay else head_decay).append(param)

    param_groups = [
        {"params": encoder_decay, "lr": cfg.training.encoder_lr, "weight_decay": cfg.training.weight_decay},
        {"params": encoder_no_decay, "lr": cfg.training.encoder_lr, "weight_decay": 0.0},
        {"params": head_decay, "lr": cfg.training.head_lr, "weight_decay": cfg.training.weight_decay},
        {"params": head_no_decay, "lr": cfg.training.head_lr, "weight_decay": 0.0},
    ]
    param_groups = [g for g in param_groups if g["params"]]
    return torch.optim.AdamW(param_groups)


@torch.no_grad()
def _predict_records_mil(
    model: MILScamDetector,
    tokenizer: Any,
    records: Sequence[DialogueRecord],
    cfg: AppConfig,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    force_drop_tags: bool = False,
) -> list[DialoguePrediction]:
    model.eval()
    ds = MILBagDataset(records, cfg=cfg, is_train=False, force_drop_tags=force_drop_tags)
    collator = MILBagCollator(tokenizer=tokenizer, max_token_length=cfg.windowing.max_token_length)
    loader = DataLoader(
        ds,
        batch_size=max(1, cfg.training.batch_size_bags),
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
    )

    preds: list[DialoguePrediction] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        bag_lengths = batch["bag_lengths"]
        if amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model(input_ids=input_ids, attention_mask=attention_mask, bag_lengths=bag_lengths)
        else:
            out = model(input_ids=input_ids, attention_mask=attention_mask, bag_lengths=bag_lengths)

        bag_probs = torch.sigmoid(out.bag_logits.float()).cpu().tolist()
        for i, per_bag_z in enumerate(out.per_bag_logits):
            w_probs = torch.sigmoid(per_bag_z.float()).cpu().tolist()
            preds.append(
                DialoguePrediction(
                    idx=int(batch["indices"][i]),
                    label=int(batch["labels"][i].item()),
                    type=str(batch["types"][i]),
                    formatted=batch["formatted"][i],
                    windows=batch["windows"][i],
                    window_probs=w_probs,
                    max_prob=max(w_probs) if w_probs else 0.0,
                    pooled_prob=float(bag_probs[i]),
                    is_stitched=False,
                )
            )
    return preds


@torch.no_grad()
def _predict_stitched_mil(
    model: MILScamDetector,
    tokenizer: Any,
    samples: Sequence[StitchedSample],
    cfg: AppConfig,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    force_drop_tags: bool = False,
) -> list[DialoguePrediction]:
    model.eval()
    preds: list[DialoguePrediction] = []
    chunk_size = max(1, cfg.model.max_windows_per_chunk)

    for idx, sample in enumerate(samples):
        formatted = format_turns(
            list(sample.turns),
            speaker_mode=cfg.data.speaker_mode,
            drop_tags=force_drop_tags,
        )
        windows = slice_windows(
            formatted,
            window_size=cfg.windowing.window_size,
            stride=cfg.windowing.effective_stride,
            right_align_tail=cfg.windowing.right_align_tail,
            min_window_words=cfg.windowing.min_window_words,
        )
        if not windows:
            continue
        texts = [w.text for w in windows]
        logits_parts: list[torch.Tensor] = []
        for start in range(0, len(texts), chunk_size):
            enc = tokenizer(
                texts[start : start + chunk_size],
                padding=True,
                truncation=True,
                max_length=cfg.windowing.max_token_length,
                return_tensors="pt",
            )
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    z = model.window_classifier(ids, mask)
            else:
                z = model.window_classifier(ids, mask)
            logits_parts.append(z.float().cpu())

        flat_z = torch.cat(logits_parts, dim=0)
        w_probs = torch.sigmoid(flat_z).tolist()
        preds.append(
            DialoguePrediction(
                idx=idx,
                label=sample.label,
                type=sample.source_type,
                formatted=formatted,
                windows=windows,
                window_probs=w_probs,
                max_prob=max(w_probs) if w_probs else 0.0,
                pooled_prob=None,
                needle_word_span=sample.needle_word_span,
                splice_word_span=sample.splice_word_span,
                is_stitched=True,
            )
        )
    return preds


def train_mil_model(cfg: AppConfig, console: Console | None = None) -> dict[str, Any]:
    """Train MILScamDetector end-to-end and export standalone WindowScamClassifier."""
    out_console = console or Console()
    set_seed(cfg.seed)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, output_dir / "config.yaml")

    device, amp_dtype, use_grad_scaler = _resolve_device_and_amp(cfg.training.precision)
    out_console.print(
        f"[bold cyan]Starting MIL training[/bold cyan] | device={device} | "
        f"precision={amp_dtype or 'fp32'} | backbone={cfg.model.backbone} | "
        f"X={cfg.windowing.window_size}, stride={cfg.windowing.effective_stride} | "
        f"pooling={cfg.model.pooling}"
    )

    splits = load_scam_dialogue_splits(cfg)
    val_needle_samples = build_needle_benchmark(
        splits.val,
        num_pos=cfg.data.val_needle_pos,
        num_neg=cfg.data.val_needle_neg,
        seed=cfg.seed + 101,
        speaker_mode=cfg.data.speaker_mode,
        needle_min_words=cfg.data.needle_min_words,
        needle_max_words=cfg.data.needle_max_words,
    )
    out_console.print(
        f"Dataset splits: train={len(splits.train)}, val={len(splits.val)}, "
        f"test={len(splits.test)} (held out), val_needle_benchmark={len(val_needle_samples)}"
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.backbone)
    model = MILScamDetector.from_config(cfg.model).to(device)
    criterion = MILCompositeLoss(
        neg_instance_weight=cfg.loss.neg_instance_weight,
        pos_sparsity_weight=cfg.loss.pos_sparsity_weight,
    )

    train_ds = MILBagDataset(splits.train, cfg=cfg, is_train=True, seed=cfg.seed)
    collator = MILBagCollator(tokenizer=tokenizer, max_token_length=cfg.windowing.max_token_length)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size_bags,
        shuffle=True,
        num_workers=cfg.training.num_workers,
        collate_fn=collator,
    )

    optimizer = _build_optimizer(model, cfg)
    steps_per_epoch = math.ceil(len(train_loader) / cfg.training.grad_accum_steps)
    total_steps = max(1, steps_per_epoch * cfg.training.epochs)
    warmup_steps = int(total_steps * cfg.training.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    writer = SummaryWriter(log_dir=str(output_dir / "tb"))
    metrics_jsonl = output_dir / "metrics.jsonl"
    best_model_dir = output_dir / "best_window_model"

    best_score = -1.0
    best_epoch = 0
    best_summary: dict[str, Any] = {}
    patience_counter = 0
    history: list[dict[str, Any]] = []
    global_step = 0

    for epoch in range(1, cfg.training.epochs + 1):
        t0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_total = 0.0
        running_bag = 0.0
        running_neg = 0.0
        running_sparse = 0.0
        num_batches = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            bag_lengths = batch["bag_lengths"]
            labels = batch["labels"].to(device)

            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        bag_lengths=bag_lengths,
                    )
                    loss_out = criterion(out.bag_logits, out.per_bag_logits, labels)
            else:
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    bag_lengths=bag_lengths,
                )
                loss_out = criterion(out.bag_logits, out.per_bag_logits, labels)

            if not torch.isfinite(loss_out.total):
                raise RuntimeError(
                    f"Non-finite loss detected at epoch {epoch}, batch {step_idx}: {loss_out}"
                )

            scaled_loss = loss_out.total / cfg.training.grad_accum_steps
            if use_grad_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            running_total += float(loss_out.total.item())
            running_bag += float(loss_out.bag_bce.item())
            running_neg += float(loss_out.neg_instance_bce.item())
            running_sparse += float(loss_out.pos_sparsity.item())
            num_batches += 1

            is_update_step = (step_idx % cfg.training.grad_accum_steps == 0) or (
                step_idx == len(train_loader)
            )
            if is_update_step:
                if use_grad_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.max_grad_norm)
                if use_grad_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                writer.add_scalar("train/step_loss", float(loss_out.total.item()), global_step)
                writer.add_scalar("train/lr_encoder", optimizer.param_groups[0]["lr"], global_step)

        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
            if device.type == "cuda"
            else 0.0
        )

        # Validation: Tier 1 (with tags + raw ASR without tags) & Tier 2a (stitched needle)
        val_preds = _predict_records_mil(
            model, tokenizer, splits.val, cfg, device, amp_dtype, force_drop_tags=False
        )
        val_preds_raw = _predict_records_mil(
            model, tokenizer, splits.val, cfg, device, amp_dtype, force_drop_tags=True
        )
        cal = calibrate_threshold(
            [p.label for p in val_preds],
            [p.max_prob for p in val_preds],
        )
        val_t1 = compute_tier1_bag_metrics(val_preds, threshold=cal["best_f1_threshold"])
        val_t1_raw = compute_tier1_bag_metrics(val_preds_raw, threshold=cal["best_f1_threshold"])

        val_needle_preds = _predict_stitched_mil(
            model, tokenizer, val_needle_samples, cfg, device, amp_dtype, force_drop_tags=False
        )
        val_t2 = compute_tier2_needle_metrics(
            val_needle_preds, threshold=cal["best_f1_threshold"]
        )

        val_pr_auc = val_t1["pr_auc"]
        val_win_auc = val_t2["window_roc_auc"]
        if math.isnan(val_win_auc):
            composite = val_pr_auc
        else:
            composite = 0.5 * val_pr_auc + 0.5 * val_win_auc

        epoch_sec = round(time.perf_counter() - t0, 2)
        epoch_record = {
            "epoch": epoch,
            "epoch_sec": epoch_sec,
            "peak_vram_mb": peak_vram_mb,
            "train_loss": round(running_total / max(1, num_batches), 5),
            "train_bag_bce": round(running_bag / max(1, num_batches), 5),
            "train_neg_inst_bce": round(running_neg / max(1, num_batches), 5),
            "train_pos_sparsity": round(running_sparse / max(1, num_batches), 5),
            "val_bag_roc_auc": round(val_t1["roc_auc"], 5),
            "val_bag_pr_auc": round(val_pr_auc, 5),
            "val_bag_f1": round(val_t1["f1"], 5),
            "val_raw_asr_pr_auc": round(val_t1_raw["pr_auc"], 5),
            "val_needle_window_roc_auc": round(val_win_auc, 5),
            "val_needle_top1_hit": round(val_t2["top1_hit_rate"], 5),
            "val_benign_control_fpr": round(val_t2["benign_control_fpr"], 5),
            "composite_score": round(composite, 5),
            "calibrated_thresholds": cal,
        }
        history.append(epoch_record)

        with metrics_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(epoch_record) + "\n")

        for k in (
            "train_loss",
            "train_bag_bce",
            "train_neg_inst_bce",
            "train_pos_sparsity",
            "val_bag_roc_auc",
            "val_bag_pr_auc",
            "val_raw_asr_pr_auc",
            "val_needle_window_roc_auc",
            "val_needle_top1_hit",
            "val_benign_control_fpr",
            "composite_score",
        ):
            writer.add_scalar(f"epoch/{k}", epoch_record[k], epoch)

        improved = composite > best_score + 1e-5
        if improved:
            best_score = composite
            best_epoch = epoch
            best_summary = epoch_record
            patience_counter = 0

            metadata = {
                "backbone": cfg.model.backbone,
                "pooling": cfg.model.pooling,
                "window_size": cfg.windowing.window_size,
                "stride": cfg.windowing.effective_stride,
                "min_window_words": cfg.windowing.min_window_words,
                "max_token_length": cfg.windowing.max_token_length,
                "speaker_mode": cfg.data.speaker_mode,
                "holdout_scam_type": cfg.data.holdout_scam_type,
                "best_epoch": best_epoch,
                "best_composite_score": round(best_score, 5),
                "best_f1_threshold": cal["best_f1_threshold"],
                "youden_threshold": cal["youden_threshold"],
                "high_threshold": cal["high_threshold"],
                "low_threshold": cal["low_threshold"],
                "consecutive_windows": cfg.inference.consecutive_windows,
                "cooldown_windows": cfg.inference.cooldown_windows,
            }
            model.window_classifier.save_pretrained(
                best_model_dir,
                tokenizer=tokenizer,
                metadata=metadata,
                save_dtype=amp_dtype,
            )
            save_config(cfg, best_model_dir / "train_config.yaml")
        else:
            patience_counter += 1

        marker = " [bold green]*BEST*[/bold green]" if improved else ""
        out_console.print(
            f"Epoch {epoch}/{cfg.training.epochs} ({epoch_sec:.1f}s, {peak_vram_mb:.0f} MB VRAM) | "
            f"loss={epoch_record['train_loss']:.4f} (bag={epoch_record['train_bag_bce']:.4f}, "
            f"neg={epoch_record['train_neg_inst_bce']:.4f}, sp={epoch_record['train_pos_sparsity']:.3f}) | "
            f"val_PR={val_pr_auc:.4f} | raw_PR={val_t1_raw['pr_auc']:.4f} | "
            f"needle_winAUC={val_win_auc:.4f} | top1={val_t2['top1_hit_rate']:.3f} | "
            f"ctrl_FPR={val_t2['benign_control_fpr']:.3f}{marker}"
        )

        if patience_counter >= cfg.training.early_stopping_patience:
            out_console.print(
                f"[yellow]Early stopping triggered after epoch {epoch} "
                f"(best epoch={best_epoch}, score={best_score:.5f}).[/yellow]"
            )
            break

    writer.close()
    result = {
        "output_dir": str(output_dir),
        "best_checkpoint": str(best_model_dir),
        "best_epoch": best_epoch,
        "best_metrics": best_summary,
        "history": history,
    }
    (output_dir / "train_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _score_dialogues_with_predictor(
    predictor: WindowPredictor,
    records: Sequence[DialogueRecord],
    window_size: int,
    stride: int,
    min_window_words: int,
    speaker_mode: Literal["keep", "strip", "caller_only"],
    drop_tags: bool = False,
) -> list[DialoguePrediction]:
    all_windows: list[list[Any]] = []
    all_formatted: list[Any] = []
    flat_texts: list[str] = []
    lengths: list[int] = []

    for rec in records:
        formatted = format_dialogue(rec.dialogue, speaker_mode=speaker_mode, drop_tags=drop_tags)
        windows = slice_windows(
            formatted,
            window_size=window_size,
            stride=stride,
            right_align_tail=True,
            min_window_words=min_window_words,
        )
        all_formatted.append(formatted)
        all_windows.append(windows)
        flat_texts.extend([w.text for w in windows])
        lengths.append(len(windows))

    flat_probs = predictor.predict_proba(flat_texts, batch_size=32).tolist()
    preds: list[DialoguePrediction] = []
    cursor = 0
    for rec, formatted, windows, n_win in zip(records, all_formatted, all_windows, lengths):
        w_probs = flat_probs[cursor : cursor + n_win]
        cursor += n_win
        preds.append(
            DialoguePrediction(
                idx=rec.idx,
                label=rec.label,
                type=rec.type,
                formatted=formatted,
                windows=windows,
                window_probs=w_probs,
                max_prob=max(w_probs) if w_probs else 0.0,
                pooled_prob=None,
                is_stitched=False,
            )
        )
    return preds


def _score_stitched_with_predictor(
    predictor: WindowPredictor,
    samples: Sequence[StitchedSample],
    window_size: int,
    stride: int,
    min_window_words: int,
    speaker_mode: Literal["keep", "strip", "caller_only"],
    drop_tags: bool = False,
) -> list[DialoguePrediction]:
    all_windows: list[list[Any]] = []
    all_formatted: list[Any] = []
    flat_texts: list[str] = []
    lengths: list[int] = []

    for sample in samples:
        formatted = format_turns(
            list(sample.turns), speaker_mode=speaker_mode, drop_tags=drop_tags
        )
        windows = slice_windows(
            formatted,
            window_size=window_size,
            stride=stride,
            right_align_tail=True,
            min_window_words=min_window_words,
        )
        all_formatted.append(formatted)
        all_windows.append(windows)
        flat_texts.extend([w.text for w in windows])
        lengths.append(len(windows))

    flat_probs = predictor.predict_proba(flat_texts, batch_size=32).tolist()
    preds: list[DialoguePrediction] = []
    cursor = 0
    for idx, (sample, formatted, windows, n_win) in enumerate(
        zip(samples, all_formatted, all_windows, lengths)
    ):
        w_probs = flat_probs[cursor : cursor + n_win]
        cursor += n_win
        preds.append(
            DialoguePrediction(
                idx=idx,
                label=sample.label,
                type=sample.source_type,
                formatted=formatted,
                windows=windows,
                window_probs=w_probs,
                max_prob=max(w_probs) if w_probs else 0.0,
                pooled_prob=None,
                needle_word_span=sample.needle_word_span,
                splice_word_span=sample.splice_word_span,
                is_stitched=True,
            )
        )
    return preds


def evaluate_checkpoint_full(
    checkpoint_dir: str | Path,
    output_dir: str | Path,
    backend: Literal["pytorch", "onnx", "onnx-int8"] = "pytorch",
    device: str = "auto",
    window_size_override: int | None = None,
    stride_override: int | None = None,
    threshold_override: float | None = None,
    console: Console | None = None,
) -> dict[str, Any]:
    """Run the full 3-tier evaluation suite on held-out `test` using standalone window inference."""
    out_console = console or Console()
    ckpt = Path(checkpoint_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_cfg_path = ckpt / "train_config.yaml"
    cfg = load_config(train_cfg_path) if train_cfg_path.exists() else AppConfig()

    predictor = load_predictor(ckpt, backend=backend, device=device)
    meta = predictor.metadata
    win_size = int(window_size_override or meta.get("window_size", cfg.windowing.window_size))
    recommended_max_tokens = min(512, int(win_size * 2.2) + 24)
    if predictor.max_token_length < recommended_max_tokens:
        predictor.max_token_length = recommended_max_tokens
    stride = int(
        stride_override
        if stride_override is not None
        else (
            max(1, int(round(win_size * cfg.windowing.stride_ratio)))
            if window_size_override is not None
            else meta.get("stride", cfg.windowing.effective_stride)
        )
    )
    min_words = int(meta.get("min_window_words", cfg.windowing.min_window_words))
    speaker_mode: Literal["keep", "strip", "caller_only"] = meta.get(
        "speaker_mode", cfg.data.speaker_mode
    )
    threshold = float(
        threshold_override
        if threshold_override is not None
        else meta.get("best_f1_threshold", 0.50)
    )

    splits = load_scam_dialogue_splits(cfg)
    test_records = splits.test
    stitched_test = build_needle_benchmark(
        test_records,
        num_pos=cfg.data.test_needle_pos,
        num_neg=cfg.data.test_needle_neg,
        seed=cfg.seed + 202,
        speaker_mode=speaker_mode,
        needle_min_words=cfg.data.needle_min_words,
        needle_max_words=cfg.data.needle_max_words,
    )

    real_preds = _score_dialogues_with_predictor(
        predictor, test_records, win_size, stride, min_words, speaker_mode, drop_tags=False
    )
    real_preds_raw = _score_dialogues_with_predictor(
        predictor, test_records, win_size, stride, min_words, speaker_mode, drop_tags=True
    )
    stitched_preds = _score_stitched_with_predictor(
        predictor, stitched_test, win_size, stride, min_words, speaker_mode, drop_tags=False
    )

    t1 = compute_tier1_bag_metrics(real_preds, threshold=threshold)
    t1_raw = compute_tier1_bag_metrics(real_preds_raw, threshold=threshold)
    t2_needle = compute_tier2_needle_metrics(stitched_preds, threshold=threshold)
    t2_faith_real = compute_tier2_deletion_faithfulness(real_preds, max_k=5, seed=cfg.seed)
    t2_faith_stitched = compute_tier2_deletion_faithfulness(stitched_preds, max_k=5, seed=cfg.seed)

    summary: dict[str, Any] = {
        "checkpoint": str(ckpt),
        "backend": backend,
        "window_size": win_size,
        "stride": stride,
        "speaker_mode": speaker_mode,
        "threshold": threshold,
        "holdout_scam_type": cfg.data.holdout_scam_type,
        "tier1_bag": t1,
        "tier1_bag_raw_asr_no_tags": {
            "roc_auc": t1_raw["roc_auc"],
            "pr_auc": t1_raw["pr_auc"],
            "f1": t1_raw["f1"],
            "precision": t1_raw["precision"],
            "recall": t1_raw["recall"],
            "fpr": t1_raw["fpr"],
        },
        "tier2_needle": t2_needle,
        "tier2_faithfulness_real": t2_faith_real,
        "tier2_faithfulness_stitched": t2_faith_stitched,
    }

    # If Leave-One-Scam-Type-Out was used, highlight held-out unseen scam type explicitly.
    if cfg.data.holdout_scam_type:
        unseen_subset = [
            p for p in real_preds if p.label == 0 or p.type == cfg.data.holdout_scam_type
        ]
        summary["loto_unseen_scam_type"] = compute_tier1_bag_metrics(
            unseen_subset, threshold=threshold
        )

    report_html = generate_html_report(
        summary=summary,
        real_predictions=real_preds,
        stitched_predictions=stitched_preds,
        output_path=out / "report.html",
        threshold=threshold,
    )
    summary["report_html"] = str(report_html)

    table = Table(title=f"3-Tier Evaluation Summary (X={win_size}, stride={stride}, backend={backend})")
    table.add_column("Tier / Metric")
    table.add_column("Value", justify="right")
    table.add_row("Tier 1 — Test Bag ROC-AUC", f"{t1['roc_auc']:.4f}")
    table.add_row("Tier 1 — Test Bag PR-AUC", f"{t1['pr_auc']:.4f}")
    table.add_row("Tier 1 — Test Bag F1 (P / R)", f"{t1['f1']:.4f} ({t1['precision']:.3f} / {t1['recall']:.3f})")
    table.add_row("Tier 1 — Test Bag FPR", f"{t1['fpr']:.4f}")
    table.add_row("Tier 1b — Raw ASR (No Tags) PR-AUC / F1", f"{t1_raw['pr_auc']:.4f} / {t1_raw['f1']:.4f}")
    table.add_row("Tier 2a — Needle Window ROC-AUC / PR-AUC", f"{t2_needle['window_roc_auc']:.4f} / {t2_needle['window_pr_auc']:.4f}")
    table.add_row("Tier 2a — Needle Top-1 Hit Rate (Strong)", f"{t2_needle['top1_hit_rate']:.4f} ({t2_needle['top1_strong_hit_rate']:.4f})")
    table.add_row("Tier 2a — Mean Top-1 Overlap / IoU", f"{t2_needle['mean_top1_overlap']:.4f} / {t2_needle['mean_top1_iou']:.4f}")
    table.add_row("Tier 2a — Benign Context / Control FPR", f"{t2_needle['benign_context_fpr']:.4f} / {t2_needle['benign_control_fpr']:.4f}")
    table.add_row("Tier 2b — Deletion Gap (Stitched / Real)", f"{t2_faith_stitched['deletion_auc_gap']:.4f} / {t2_faith_real['deletion_auc_gap']:.4f}")
    table.add_row("Tier 3 — HTML Report", str(report_html))
    out_console.print(table)
    return summary


def run_sweep(
    base_cfg: AppConfig,
    mode: Literal["pooling", "loto"] = "pooling",
    console: Console | None = None,
) -> list[dict[str, Any]]:
    """Optional automated comparison sweep across pooling strategies or LOTO scam types."""
    out_console = console or Console()
    sweep_root = Path(base_cfg.output_dir) / f"sweep_{mode}"
    sweep_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    if mode == "pooling":
        variants: list[tuple[str, dict[str, Any]]] = [
            ("lse", {"model.pooling": "lse"}),
            ("topk", {"model.pooling": "topk"}),
            ("max", {"model.pooling": "max"}),
        ]
    elif mode == "loto":
        variants = [
            (f"holdout_{scam_type}", {"data.holdout_scam_type": scam_type})
            for scam_type in ("ssn", "refund", "support", "reward")
        ]
    else:
        raise ValueError(f"Unsupported sweep mode: {mode}")

    for name, patch in variants:
        raw = base_cfg.model_dump(mode="python")
        raw["output_dir"] = str(sweep_root / name)
        for dotted, val in patch.items():
            sec, key = dotted.split(".")
            raw[sec][key] = val
        run_cfg = AppConfig.model_validate(raw)
        out_console.print(f"\n[bold magenta]=== Sweep Variant: {name} ===[/bold magenta]")
        train_res = train_mil_model(run_cfg, console=out_console)
        eval_res = evaluate_checkpoint_full(
            checkpoint_dir=train_res["best_checkpoint"],
            output_dir=Path(run_cfg.output_dir) / "eval",
            console=out_console,
        )
        rows.append(
            {
                "variant": name,
                "best_epoch": train_res["best_epoch"],
                "test_bag_roc_auc": eval_res["tier1_bag"]["roc_auc"],
                "test_bag_pr_auc": eval_res["tier1_bag"]["pr_auc"],
                "test_bag_f1": eval_res["tier1_bag"]["f1"],
                "needle_window_roc_auc": eval_res["tier2_needle"]["window_roc_auc"],
                "needle_top1_hit": eval_res["tier2_needle"]["top1_hit_rate"],
                "benign_control_fpr": eval_res["tier2_needle"]["benign_control_fpr"],
                "loto_unseen": eval_res.get("loto_unseen_scam_type"),
            }
        )

    (sweep_root / "sweep_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows
