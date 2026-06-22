from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class Config:
    seed: int = 42
    data_dir: str = "data/asr_numbers"
    train_csv: str = "data/asr_numbers/train.csv"
    dev_csv: str = "data/asr_numbers/dev.csv"
    test_csv: str = "data/asr_numbers/test.csv"
    sample_submission: str = "data/asr_numbers/sample_submission.csv"
    target_sr: int = 16000

    n_mels: int = 80
    win_ms: float = 25.0
    hop_ms: float = 10.0
    f_min: float = 20.0
    f_max: float = 7600.0

    batch_size: int = 48
    num_workers: int = 0
    epochs: int = 45
    eval_batch_size: int = 12

    lr: float = 2.0e-3
    weight_decay: float = 1.0e-4
    grad_clip: float = 5.0
    amp: bool = True

    d_model: int = 176
    n_layers: int = 6
    n_heads: int = 4
    ff_mult: int = 3
    conv_kernel: int = 31
    dropout: float = 0.12
    lambda_high: float = 0.15
    lambda_low: float = 0.15
    lambda_digits: float = 0.10

    use_speed: bool = True
    speed_values: tuple[float, ...] = (0.9, 1.0, 1.1)
    use_wave_aug: bool = True
    gain_db: float = 6.0
    noise_prob: float = 0.35
    packet_loss_prob: float = 0.25

    use_specaug: bool = True
    freq_masks: int = 2
    time_masks: int = 2
    freq_mask_max: int = 10
    time_mask_max: int = 35

    out_dir: str = "runs/tiny_conformer_candidate_rescore"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "Config":
        valid = cls.__dataclass_fields__
        filtered = {key: value for key, value in values.items() if key in valid}
        if "speed_values" in filtered:
            filtered["speed_values"] = tuple(filtered["speed_values"])
        return cls(**filtered)

    @classmethod
    def for_data_dir(cls, data_dir: str, **overrides: Any) -> "Config":
        data_path = Path(data_dir)
        values: dict[str, Any] = {
            "data_dir": str(data_path),
            "train_csv": str(data_path / "train.csv"),
            "dev_csv": str(data_path / "dev.csv"),
            "test_csv": str(data_path / "test.csv"),
            "sample_submission": str(data_path / "sample_submission.csv"),
        }
        values.update(overrides)
        return cls(**values)

    def ensure_output_dir(self) -> Path:
        path = Path(self.out_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path
