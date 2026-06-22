from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .config import Config
from .tokenizer import WordTokenizer


class MultiTaskLoss(nn.Module):
    def __init__(self, cfg: Config, blank_id: int):
        super().__init__()
        self.cfg = cfg
        self.ctc = nn.CTCLoss(blank=blank_id, zero_infinity=True)

    def forward(
        self,
        out: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        device = out["ctc_logits"].device
        log_probs = F.log_softmax(out["ctc_logits"], dim=-1).transpose(0, 1)

        ctc_loss = self.ctc(
            log_probs,
            batch["y"].to(device),
            out["ctc_lengths"].detach().cpu(),
            batch["y_len"].detach().cpu(),
        )

        high_loss = F.cross_entropy(out["high_logits"], batch["high"].to(device))
        low_loss = F.cross_entropy(out["low_logits"], batch["low"].to(device))

        digits = batch["digits"].to(device)
        digit_logits = out["digit_logits"]
        digit_loss = torch.stack(
            [
                F.cross_entropy(digit_logits[:, idx, :], digits[:, idx])
                for idx in range(6)
            ]
        ).mean()

        loss = (
            ctc_loss
            + self.cfg.lambda_high * high_loss
            + self.cfg.lambda_low * low_loss
            + self.cfg.lambda_digits * digit_loss
        )

        return {
            "loss": loss,
            "ctc": ctc_loss.detach(),
            "high": high_loss.detach(),
            "low": low_loss.detach(),
            "digits": digit_loss.detach(),
        }


def edit_distance(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        previous = dp[0]
        dp[0] = i
        for j, char_b in enumerate(b, 1):
            current = dp[j]
            dp[j] = min(
                dp[j] + 1,
                dp[j - 1] + 1,
                previous + (char_a != char_b),
            )
            previous = current
    return dp[-1]


def cer(pred: str | int, true: str | int) -> float:
    pred = str(pred)
    true = str(true)
    if len(true) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    return edit_distance(pred, true) / len(true)


def hmean(a: float, b: float, eps: float = 1e-12) -> float:
    return 2 * a * b / (a + b + eps)


def greedy_decode(
    out: dict[str, torch.Tensor],
    tokenizer: WordTokenizer,
) -> list[str]:
    ids = out["ctc_logits"].argmax(dim=-1).detach().cpu().tolist()
    lengths = out["ctc_lengths"].detach().cpu().tolist()
    return [
        tokenizer.decode_ctc_ids(sequence[: int(length)])
        for sequence, length in zip(ids, lengths)
    ]


def summarize_domain_cer(df) -> dict[str, float]:
    by_domain = df.groupby("domain")["cer"].mean().to_dict()
    cer_ind = float(by_domain.get("inD", np.nan))
    cer_ood = float(by_domain.get("ooD", np.nan))

    if not np.isnan(cer_ind) and not np.isnan(cer_ood):
        proxy = hmean(cer_ind, cer_ood)
        max_domain_cer = max(cer_ind, cer_ood)
    else:
        proxy = float(df["cer"].mean())
        max_domain_cer = float(df["cer"].mean())

    return {
        "cer": float(df["cer"].mean()),
        "cer_inD": cer_ind,
        "cer_ooD": cer_ood,
        "hmean": float(proxy),
        "max_domain_cer": float(max_domain_cer),
    }
