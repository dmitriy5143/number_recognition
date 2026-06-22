from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .audio import (
    LogMelExtractor,
    add_white_noise,
    load_audio,
    random_gain,
    random_packet_loss,
    speed_perturb,
)
from .config import Config
from .numbers import number_to_words_ru
from .tokenizer import WordTokenizer

MIN_TARGET = 1000
MAX_TARGET = 999_999


def read_manifest(
    path: str,
    data_dir: str,
    has_target: bool = True,
    split_name: str = "",
    out_dir: str | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(path).copy()
    df["filepath"] = df["filename"].apply(lambda filename: str(Path(data_dir) / filename))

    if not has_target:
        return df

    df["transcription"] = df["transcription"].astype(int)
    bad = df[
        (df["transcription"] < MIN_TARGET)
        | (df["transcription"] > MAX_TARGET)
    ].copy()

    if split_name == "train" and len(bad) > 0:
        if out_dir is not None:
            quarantine_path = Path(out_dir) / "train_out_of_range_quarantine.csv"
            quarantine_path.parent.mkdir(parents=True, exist_ok=True)
            bad.to_csv(quarantine_path, index=False)

        df = df[
            (df["transcription"] >= MIN_TARGET)
            & (df["transcription"] <= MAX_TARGET)
        ].reset_index(drop=True)

    if split_name == "dev" and len(bad) > 0:
        raise ValueError("dev contains out-of-range targets")

    df["spoken"] = df["transcription"].apply(number_to_words_ru)
    df["high"] = df["transcription"] // 1000
    df["low"] = df["transcription"] % 1000
    df["digits6"] = df["transcription"].apply(lambda number: f"{int(number):06d}")

    for idx in range(6):
        df[f"d{idx}"] = df["digits6"].str[idx].astype(int)

    return df


def prepare_dataframes(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = read_manifest(
        cfg.train_csv,
        cfg.data_dir,
        has_target=True,
        split_name="train",
        out_dir=cfg.out_dir,
    )
    dev_df = read_manifest(
        cfg.dev_csv,
        cfg.data_dir,
        has_target=True,
        split_name="dev",
        out_dir=cfg.out_dir,
    )
    test_df = read_manifest(
        cfg.test_csv,
        cfg.data_dir,
        has_target=False,
        split_name="test",
        out_dir=cfg.out_dir,
    )

    if "spk_id" in train_df.columns and "spk_id" in dev_df.columns:
        train_speakers = set(train_df["spk_id"].unique())
        dev_df["domain"] = dev_df["spk_id"].apply(
            lambda speaker: "inD" if speaker in train_speakers else "ooD"
        )
    else:
        dev_df["domain"] = "dev"

    return train_df, dev_df, test_df


class NumbersDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        cfg: Config,
        tokenizer: WordTokenizer,
        train: bool,
    ):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.train = train
        self.extractor = LogMelExtractor(cfg)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        wav = load_audio(row["filepath"], self.cfg.target_sr)

        if self.train:
            if self.cfg.use_speed:
                wav = speed_perturb(
                    wav,
                    self.cfg.target_sr,
                    random.choice(self.cfg.speed_values),
                )

            if self.cfg.use_wave_aug:
                wav = random_gain(wav, self.cfg.gain_db)

                if random.random() < self.cfg.noise_prob:
                    wav = add_white_noise(wav, snr_db=random.uniform(5, 25))

                if random.random() < self.cfg.packet_loss_prob:
                    wav = random_packet_loss(wav, self.cfg.target_sr)

            wav = wav.clamp(-1.0, 1.0)

        feat = self.extractor(wav)
        target = torch.tensor(self.tokenizer.encode(row["spoken"]), dtype=torch.long)

        return {
            "x": feat,
            "x_len": feat.shape[0],
            "y": target,
            "y_len": len(target),
            "number": int(row["transcription"]),
            "high": int(row["high"]) - 1,
            "low": int(row["low"]),
            "digits": torch.tensor(
                [int(row[f"d{idx}"]) for idx in range(6)],
                dtype=torch.long,
            ),
            "filename": row["filename"],
            "spk_id": row.get("spk_id", ""),
            "domain": row.get("domain", "train"),
        }


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    x = pad_sequence([item["x"] for item in batch], batch_first=True, padding_value=0.0)
    x_len = torch.tensor([item["x_len"] for item in batch], dtype=torch.long)

    y = torch.cat([item["y"] for item in batch])
    y_len = torch.tensor([item["y_len"] for item in batch], dtype=torch.long)

    high = torch.tensor([item["high"] for item in batch], dtype=torch.long)
    low = torch.tensor([item["low"] for item in batch], dtype=torch.long)
    digits = torch.stack([item["digits"] for item in batch])

    return {
        "x": x,
        "x_len": x_len,
        "y": y,
        "y_len": y_len,
        "high": high,
        "low": low,
        "digits": digits,
        "number": [item["number"] for item in batch],
        "filename": [item["filename"] for item in batch],
        "spk_id": [item["spk_id"] for item in batch],
        "domain": [item["domain"] for item in batch],
    }


def build_train_loaders(
    cfg: Config,
    tokenizer: WordTokenizer,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, DataLoader, DataLoader]:
    train_df, dev_df, test_df = prepare_dataframes(cfg)
    train_ds = NumbersDataset(train_df, cfg, tokenizer, train=True)
    dev_ds = NumbersDataset(dev_df, cfg, tokenizer, train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    return train_df, dev_df, test_df, train_loader, dev_loader
