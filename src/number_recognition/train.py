from __future__ import annotations

import math
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm.auto import tqdm

from .augment import SpecAugment
from .config import Config
from .losses import MultiTaskLoss, cer, greedy_decode, summarize_domain_cer
from .numbers import parse_number_words_ru
from .tokenizer import WordTokenizer


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(
    model: nn.Module,
    cfg: Config,
    num_train_batches: int,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    total_steps = cfg.epochs * num_train_batches
    warmup = max(100, int(0.08 * total_steps))

    def schedule(step: int) -> float:
        if step < warmup:
            return step / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    return optimizer, scheduler


def _autocast(cfg: Config, device: torch.device):
    if device.type == "cuda":
        return torch.cuda.amp.autocast(enabled=cfg.amp)
    return nullcontext()


@torch.inference_mode()
def evaluate_greedy(
    model: nn.Module,
    loader,
    criterion: MultiTaskLoss,
    tokenizer: WordTokenizer,
    cfg: Config,
    device: torch.device,
) -> tuple[dict[str, float], pd.DataFrame]:
    model.eval()
    rows: list[dict[str, object]] = []
    losses: list[float] = []

    if device.type == "cuda":
        torch.cuda.empty_cache()

    for batch in tqdm(loader, desc="eval greedy", leave=False):
        x = batch["x"].to(device, non_blocking=True)
        x_len = batch["x_len"].to(device, non_blocking=True)

        with _autocast(cfg, device):
            out = model(x, x_len)
            loss_dict = criterion(out, batch)

        losses.append(float(loss_dict["loss"].detach().cpu()))
        texts = greedy_decode(out, tokenizer)

        high_pred = out["high_logits"].argmax(-1).detach().cpu().numpy() + 1
        low_pred = out["low_logits"].argmax(-1).detach().cpu().numpy()
        digit_pred = out["digit_logits"].argmax(-1).detach().cpu().numpy()

        for idx, text in enumerate(texts):
            parsed = parse_number_words_ru(text)
            pred = "" if parsed is None else str(parsed)
            true = str(batch["number"][idx])

            rows.append(
                {
                    "filename": batch["filename"][idx],
                    "spk_id": batch["spk_id"][idx],
                    "domain": batch["domain"][idx],
                    "true": true,
                    "greedy_text": text,
                    "greedy_pred": pred,
                    "cer": cer(pred, true),
                    "high_pred": int(high_pred[idx]),
                    "low_pred": int(low_pred[idx]),
                    "digits_pred": "".join(map(str, digit_pred[idx].tolist())),
                }
            )

        del x, x_len, out, loss_dict

    if device.type == "cuda":
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    metrics = {
        "loss": float(np.mean(losses)),
        **summarize_domain_cer(df),
        "invalid_rate": float((df["greedy_pred"] == "").mean()),
    }
    return metrics, df


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: MultiTaskLoss,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    specaug: SpecAugment,
    cfg: Config,
    device: torch.device,
    epoch: int,
) -> dict[str, float]:
    model.train()
    specaug.train()

    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp and device.type == "cuda")
    meters: dict[str, list[float]] = {"loss": [], "ctc": [], "high": [], "low": [], "digits": []}
    pbar = tqdm(loader, desc=f"train {epoch}", leave=False)

    for batch in pbar:
        x = batch["x"].to(device)
        x_len = batch["x_len"].to(device)

        if cfg.use_specaug:
            x = specaug(x, x_len)

        optimizer.zero_grad(set_to_none=True)

        with _autocast(cfg, device):
            out = model(x, x_len)
            loss_dict = criterion(out, batch)
            loss = loss_dict["loss"]

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        for key in meters:
            meters[key].append(float(loss_dict[key].detach().cpu()))

        pbar.set_postfix({key: np.mean(values[-50:]) for key, values in meters.items()})

    return {key: float(np.mean(values)) for key, values in meters.items()}


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    cfg: Config,
    tokenizer: WordTokenizer,
    epoch: int,
    metrics: dict[str, float],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "cfg": cfg.to_dict(),
            "epoch": epoch,
            "metrics": metrics,
            "tokenizer": tokenizer.id2tok,
        },
        path,
    )


def fit(
    model: nn.Module,
    train_loader,
    dev_loader,
    cfg: Config,
    tokenizer: WordTokenizer,
    device: torch.device,
) -> pd.DataFrame:
    cfg.ensure_output_dir()
    criterion = MultiTaskLoss(cfg, tokenizer.blank_id)
    specaug = SpecAugment(cfg).to(device)
    optimizer, scheduler = build_optimizer(model, cfg, len(train_loader))

    best = float("inf")
    history: list[dict[str, float]] = []

    for epoch in range(1, cfg.epochs + 1):
        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scheduler,
            specaug,
            cfg,
            device,
            epoch,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

        dev_metrics, dev_df = evaluate_greedy(
            model,
            dev_loader,
            criterion,
            tokenizer,
            cfg,
            device,
        )

        record = {
            "epoch": epoch,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"dev_{key}": value for key, value in dev_metrics.items()},
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(record)

        print(
            f"epoch={epoch:03d} "
            f"loss={dev_metrics['loss']:.4f} "
            f"cer={dev_metrics['cer']:.5f} "
            f"inD={dev_metrics['cer_inD']:.5f} "
            f"ooD={dev_metrics['cer_ooD']:.5f} "
            f"invalid={dev_metrics['invalid_rate']:.4f}"
        )

        history_df = pd.DataFrame(history)
        history_df.to_csv(Path(cfg.out_dir) / "history.csv", index=False)

        domain_scores = [
            value
            for value in (dev_metrics["cer_inD"], dev_metrics["cer_ooD"])
            if not np.isnan(value)
        ]
        select_score = max(domain_scores) if domain_scores else dev_metrics["cer"]

        if select_score < best:
            best = select_score
            save_checkpoint(Path(cfg.out_dir) / "best.pt", model, cfg, tokenizer, epoch, dev_metrics)
            dev_df.to_csv(Path(cfg.out_dir) / "best_greedy_dev.csv", index=False)
            print("saved best:", best)

    return pd.DataFrame(history)
