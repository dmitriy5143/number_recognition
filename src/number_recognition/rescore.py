from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .losses import cer, hmean
from .tokenizer import WordTokenizer

DEFAULT_RESCORER_PARAMS: dict[str, float | int] = {
    "top_high": 40,
    "top_low": 40,
    "digit_pos_topk": 4,
    "digit_beam_size": 1000,
    "ctc_weight": 1.0,
    "ctc_len_power": 0.5,
    "w_hl": 0.5,
    "w_digit": 0.1,
}


def topk_numpy(arr: np.ndarray, k: int) -> np.ndarray:
    k = min(k, len(arr))
    idx = np.argpartition(-arr, k - 1)[:k]
    return idx[np.argsort(-arr[idx])]


def digit_beam_candidates(
    digit_lp: np.ndarray,
    per_pos_topk: int = 4,
    beam_size: int = 1000,
) -> set[int]:
    beams: list[tuple[str, float]] = [("", 0.0)]

    for pos in range(6):
        idx = topk_numpy(digit_lp[pos], per_pos_topk)
        new_beams: list[tuple[str, float]] = []

        for prefix, score in beams:
            for digit in idx:
                new_beams.append(
                    (prefix + str(int(digit)), score + float(digit_lp[pos, digit]))
                )

        new_beams.sort(key=lambda item: item[1], reverse=True)
        beams = new_beams[:beam_size]

    out: set[int] = set()
    for digits, _ in beams:
        number = int(digits)
        if 1000 <= number <= 999_999:
            out.add(number)
    return out


def make_candidates(
    item: dict[str, Any],
    top_high: int = 40,
    top_low: int = 40,
    digit_pos_topk: int = 4,
    digit_beam_size: int = 1000,
) -> list[int]:
    candidates: set[int] = set()

    high_idx = topk_numpy(item["high_lp"], top_high) + 1
    low_idx = topk_numpy(item["low_lp"], top_low)

    for high in high_idx:
        for low in low_idx:
            number = int(high) * 1000 + int(low)
            if 1000 <= number <= 999_999:
                candidates.add(number)

    candidates.update(
        digit_beam_candidates(
            item["digit_lp"],
            per_pos_topk=digit_pos_topk,
            beam_size=digit_beam_size,
        )
    )

    if item.get("greedy_number") is not None:
        candidates.add(int(item["greedy_number"]))

    return sorted(candidates)


def batch_ctc_score_one_sample(
    logp_np: np.ndarray,
    target_ids_list: list[tuple[int, ...]],
    blank_id: int = 0,
    device: str | torch.device = "cpu",
    chunk_size: int = 2048,
) -> np.ndarray:
    logp = torch.tensor(logp_np, dtype=torch.float32, device=device)
    time, _ = logp.shape
    all_scores = []
    neg = -1e9

    for start in range(0, len(target_ids_list), chunk_size):
        chunk = target_ids_list[start : start + chunk_size]
        n_items = len(chunk)

        lengths = torch.tensor([len(target) for target in chunk], dtype=torch.long, device=device)
        max_len = int(lengths.max().item())
        max_states = 2 * max_len + 1

        ext = torch.full((n_items, max_states), blank_id, dtype=torch.long, device=device)
        valid = torch.zeros((n_items, max_states), dtype=torch.bool, device=device)

        for idx, target in enumerate(chunk):
            state_len = 2 * len(target) + 1
            valid[idx, :state_len] = True
            if len(target) > 0:
                ext[idx, 1:state_len:2] = torch.tensor(target, dtype=torch.long, device=device)

        alpha = torch.full((n_items, max_states), neg, dtype=torch.float32, device=device)
        emit0 = logp[0][ext]
        alpha[:, 0] = emit0[:, 0]
        if max_states > 1:
            alpha[:, 1] = emit0[:, 1]
        alpha = alpha.masked_fill(~valid, neg)

        skip_allowed = torch.zeros((n_items, max_states), dtype=torch.bool, device=device)
        if max_states > 2:
            skip_allowed[:, 2:] = (
                valid[:, 2:]
                & (ext[:, 2:] != blank_id)
                & (ext[:, 2:] != ext[:, :-2])
            )

        for t in range(1, time):
            stay = alpha

            prev1 = torch.full_like(alpha, neg)
            prev1[:, 1:] = alpha[:, :-1]

            prev2 = torch.full_like(alpha, neg)
            if max_states > 2:
                prev2[:, 2:] = alpha[:, :-2]
                prev2 = prev2.masked_fill(~skip_allowed, neg)

            alpha_new = torch.logsumexp(torch.stack([stay, prev1, prev2], dim=0), dim=0)
            emit = logp[t][ext]
            alpha = alpha_new + emit
            alpha = alpha.masked_fill(~valid, neg)

        last = 2 * lengths
        last_minus = last - 1
        rows = torch.arange(n_items, device=device)
        score = torch.logsumexp(
            torch.stack([alpha[rows, last], alpha[rows, last_minus]], dim=0),
            dim=0,
        )
        all_scores.append(score.detach().cpu())

    return torch.cat(all_scores).numpy()


def aux_score_numbers(
    numbers: list[int],
    item: dict[str, Any],
    w_hl: float = 0.5,
    w_digit: float = 0.1,
) -> np.ndarray:
    high_lp = item["high_lp"]
    low_lp = item["low_lp"]
    digit_lp = item["digit_lp"]
    scores = []

    for number in numbers:
        high = number // 1000
        low = number % 1000
        digits = [int(char) for char in f"{number:06d}"]

        score_high_low = 0.5 * (float(high_lp[high - 1]) + float(low_lp[low]))
        score_digits = np.mean(
            [float(digit_lp[idx, digit]) for idx, digit in enumerate(digits)]
        )
        scores.append(w_hl * score_high_low + w_digit * score_digits)

    return np.array(scores, dtype=np.float32)


def rescore_item(
    item: dict[str, Any],
    tokenizer: WordTokenizer,
    device: str | torch.device,
    top_high: int = 40,
    top_low: int = 40,
    digit_pos_topk: int = 4,
    digit_beam_size: int = 1000,
    ctc_weight: float = 1.0,
    ctc_len_power: float = 0.5,
    w_hl: float = 0.5,
    w_digit: float = 0.1,
) -> dict[str, float | int]:
    numbers = make_candidates(
        item,
        top_high=top_high,
        top_low=top_low,
        digit_pos_topk=digit_pos_topk,
        digit_beam_size=digit_beam_size,
    )

    target_ids = [tokenizer.encode_number(number) for number in numbers]
    ctc_scores = batch_ctc_score_one_sample(
        item["logp"],
        target_ids,
        blank_id=tokenizer.blank_id,
        device=device,
    )

    lengths = np.array([len(target) for target in target_ids], dtype=np.float32)
    ctc_norm = ctc_scores / np.power(lengths, ctc_len_power)
    aux = aux_score_numbers(numbers, item, w_hl=w_hl, w_digit=w_digit)
    final = ctc_weight * ctc_norm + aux

    best_idx = int(np.argmax(final))
    return {
        "pred": int(numbers[best_idx]),
        "n_candidates": len(numbers),
        "score": float(final[best_idx]),
        "ctc_score": float(ctc_scores[best_idx]),
        "aux_score": float(aux[best_idx]),
    }


def evaluate_rescore_cache(
    cache: list[dict[str, Any]],
    tokenizer: WordTokenizer,
    params: dict[str, Any],
    device: str | torch.device,
) -> tuple[dict[str, float], pd.DataFrame]:
    rows = []

    for item in tqdm(cache, desc="candidate rescore", leave=False):
        result = rescore_item(item, tokenizer=tokenizer, device=device, **params)
        rows.append(
            {
                "filename": item["filename"],
                "spk_id": item["spk_id"],
                "domain": item["domain"],
                "true": int(item["true"]),
                "pred": int(result["pred"]),
                "cer": cer(str(result["pred"]), str(item["true"])),
                "n_candidates": result["n_candidates"],
                "greedy_text": item["greedy_text"],
                "greedy_number": item["greedy_number"],
            }
        )

    df = pd.DataFrame(rows)
    by_domain = df.groupby("domain")["cer"].mean().to_dict()
    ind = by_domain.get("inD", np.nan)
    ood = by_domain.get("ooD", np.nan)
    metrics = {
        "cer": float(df["cer"].mean()),
        "cer_inD": float(ind),
        "cer_ooD": float(ood),
        "hmean_cer": float(hmean(ind, ood)),
        "max_domain_cer": float(max(ind, ood)),
        "avg_candidates": float(df["n_candidates"].mean()),
    }
    return metrics, df
