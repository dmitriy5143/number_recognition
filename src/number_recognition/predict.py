from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from .audio import LogMelExtractor, load_audio
from .config import Config
from .losses import greedy_decode
from .model import TinyConformerStructuredCTC
from .numbers import parse_number_words_ru
from .rescore import DEFAULT_RESCORER_PARAMS, rescore_item
from .tokenizer import WordTokenizer


class TestDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cfg: Config):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.extractor = LogMelExtractor(cfg)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        wav = load_audio(row["filepath"], self.cfg.target_sr)
        feat = self.extractor(wav)
        return {
            "x": feat,
            "x_len": feat.shape[0],
            "filename": row["filename"],
        }


def collate_test(batch: list[dict[str, Any]]) -> dict[str, Any]:
    x = pad_sequence([item["x"] for item in batch], batch_first=True, padding_value=0.0)
    x_len = torch.tensor([item["x_len"] for item in batch], dtype=torch.long)
    return {
        "x": x,
        "x_len": x_len,
        "filename": [item["filename"] for item in batch],
    }


def build_test_loader(df: pd.DataFrame, cfg: Config) -> DataLoader:
    return DataLoader(
        TestDataset(df, cfg),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate_test,
        pin_memory=True,
    )


def load_model(
    checkpoint_path: str | Path,
    cfg: Config,
    tokenizer: WordTokenizer,
    device: torch.device,
) -> tuple[TinyConformerStructuredCTC, Config, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_cfg = cfg

    if "cfg" in checkpoint:
        model_cfg = Config.from_dict(checkpoint["cfg"])
        model_cfg = replace(
            model_cfg,
            data_dir=cfg.data_dir,
            train_csv=cfg.train_csv,
            dev_csv=cfg.dev_csv,
            test_csv=cfg.test_csv,
            sample_submission=cfg.sample_submission,
            out_dir=cfg.out_dir,
        )

    model = TinyConformerStructuredCTC(model_cfg, tokenizer.vocab_size).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, model_cfg, checkpoint


@torch.no_grad()
def collect_test_cache(
    model: torch.nn.Module,
    loader: DataLoader,
    tokenizer: WordTokenizer,
    device: torch.device,
) -> list[dict[str, Any]]:
    model.eval()
    items = []

    for batch in tqdm(loader, desc="collect test cache", leave=False):
        x = batch["x"].to(device)
        x_len = batch["x_len"].to(device)
        out = model(x, x_len)

        logp = F.log_softmax(out["ctc_logits"], dim=-1).float().cpu()
        lengths = out["ctc_lengths"].cpu()
        high_lp = F.log_softmax(out["high_logits"], dim=-1).float().cpu()
        low_lp = F.log_softmax(out["low_logits"], dim=-1).float().cpu()
        digit_lp = F.log_softmax(out["digit_logits"], dim=-1).float().cpu()
        texts = greedy_decode(out, tokenizer)

        for idx in range(len(batch["filename"])):
            valid_len = int(lengths[idx])
            parsed = parse_number_words_ru(texts[idx])

            items.append(
                {
                    "filename": batch["filename"][idx],
                    "greedy_text": texts[idx],
                    "greedy_number": parsed,
                    "logp": logp[idx, :valid_len].numpy(),
                    "high_lp": high_lp[idx].numpy(),
                    "low_lp": low_lp[idx].numpy(),
                    "digit_lp": digit_lp[idx].numpy(),
                    "spk_id": "",
                    "domain": "",
                    "true": 1000,
                }
            )

    return items


def predict_cache(
    cache: list[dict[str, Any]],
    tokenizer: WordTokenizer,
    params: dict[str, Any] | None,
    device: torch.device,
) -> pd.DataFrame:
    params = {**DEFAULT_RESCORER_PARAMS, **(params or {})}
    rows = []

    for item in tqdm(cache, desc="predict", leave=False):
        result = rescore_item(item, tokenizer=tokenizer, device=device, **params)
        rows.append(
            {
                "filename": item["filename"],
                "transcription": str(int(result["pred"])),
            }
        )

    return pd.DataFrame(rows)
