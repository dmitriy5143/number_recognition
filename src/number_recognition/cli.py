from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import Config
from .tokenizer import WordTokenizer


def build_config(args: argparse.Namespace) -> Config:
    overrides = {
        "out_dir": args.out_dir,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "num_workers": args.num_workers,
        "amp": not args.no_amp,
    }
    return Config.for_data_dir(args.data_dir, **overrides)


def pick_device(requested: str | None):
    import torch

    if requested:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cmd_train(args: argparse.Namespace) -> int:
    import torch

    from .data import build_train_loaders
    from .model import TinyConformerStructuredCTC, count_params
    from .train import fit, seed_everything

    cfg = build_config(args)
    cfg.ensure_output_dir()
    seed_everything(cfg.seed)

    device = pick_device(args.device)
    tokenizer = WordTokenizer()
    train_df, dev_df, test_df, train_loader, dev_loader = build_train_loaders(cfg, tokenizer)

    print(f"device: {device}")
    print(f"vocab_size: {tokenizer.vocab_size}")
    print(f"train/dev/test: {len(train_df)}/{len(dev_df)}/{len(test_df)}")

    model = TinyConformerStructuredCTC(cfg, tokenizer.vocab_size).to(device)
    n_params = count_params(model)
    print(f"params: {n_params} ({n_params / 1e6:.3f}M)")

    if n_params > args.max_params:
        raise ValueError(f"model has {n_params} trainable params; limit is {args.max_params}")

    history = fit(model, train_loader, dev_loader, cfg, tokenizer, device)
    history.to_csv(Path(cfg.out_dir) / "history.csv", index=False)
    torch.cuda.empty_cache()
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    from .data import read_manifest
    from .predict import build_test_loader, collect_test_cache, load_model, predict_cache

    cfg = build_config(args)
    device = pick_device(args.device)
    tokenizer = WordTokenizer()

    model, model_cfg, checkpoint = load_model(args.checkpoint, cfg, tokenizer, device)
    print(f"loaded checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"checkpoint metrics: {checkpoint.get('metrics', {})}")

    test_df = read_manifest(model_cfg.test_csv, model_cfg.data_dir, has_target=False, split_name="test")
    loader = build_test_loader(test_df, model_cfg)

    params = None
    if args.params_json:
        params = json.loads(Path(args.params_json).read_text())

    cache = collect_test_cache(model, loader, tokenizer, device)
    submission = predict_cache(cache, tokenizer, params=params, device=device)
    submission = submission[["filename", "transcription"]]
    submission.to_csv(args.output, index=False)

    print(f"saved: {args.output}")
    print(f"rows: {len(submission)}")
    return 0


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="number-recognition",
        description="Train and run a compact ASR model for Russian spoken numbers.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("--data-dir", default="data/asr_numbers")
        subparser.add_argument("--out-dir", default="runs/tiny_conformer_candidate_rescore")
        subparser.add_argument("--epochs", type=int, default=45)
        subparser.add_argument("--batch-size", type=int, default=48)
        subparser.add_argument("--eval-batch-size", type=int, default=12)
        subparser.add_argument("--num-workers", type=int, default=0)
        subparser.add_argument("--device", default=None)
        subparser.add_argument("--no-amp", action="store_true")

    train_parser = subparsers.add_parser("train", help="train the model")
    add_common(train_parser)
    train_parser.add_argument("--max-params", type=int, default=5_000_000)
    train_parser.set_defaults(func=cmd_train)

    predict_parser = subparsers.add_parser("predict", help="write a Kaggle submission")
    add_common(predict_parser)
    predict_parser.add_argument("--checkpoint", required=True)
    predict_parser.add_argument("--output", default="submission.csv")
    predict_parser.add_argument("--params-json", default=None)
    predict_parser.set_defaults(func=cmd_predict)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
