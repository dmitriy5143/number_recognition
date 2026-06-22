# Number Recognition

Compact ASR pipeline for the Kaggle competition **ASR 2026 Spoken Numbers Recognition Challenge**. The project recognizes spoken Russian numbers from `1 000` to `999 999` and submits them as numeric strings.

The original Colab research notebook has been refactored into a small Python package with reusable modules, CLI commands, tests, and a cleaned notebook copy in [`notebooks/ASR_comp_1.ipynb`](notebooks/ASR_comp_1.ipynb).

## What Is Inside

- Russian number grammar: converts numbers to words and parses CTC text predictions back to integers.
- Audio preprocessing: waveform loading, resampling, log-mel extraction, waveform augmentation, SpecAugment.
- Model: small Conformer-style encoder with CTC output and auxiliary heads for thousands, remainder, and six digits.
- Candidate rescoring: combines CTC sequence scores with high/low/digit auxiliary probabilities.
- CLI: train a model and generate a Kaggle-ready `submission.csv`.
- Tests: fast unit tests for the Russian number grammar and tokenizer.

```mermaid
flowchart LR
    A["WAV audio"] --> B["Log-mel features"]
    B --> C["Conv2d subsampling"]
    C --> D["Conformer blocks"]
    D --> E["CTC word head"]
    D --> F["Attentive stats pool"]
    F --> G["High / low / digit heads"]
    E --> H["CTC candidates"]
    G --> I["Structured candidates"]
    H --> J["Candidate rescoring"]
    I --> J
    J --> K["Numeric transcription"]
```

## Repository Layout

```text
.
├── src/number_recognition/   # reusable package code
├── scripts/                  # dataset helper scripts
├── tests/                    # fast tests that do not require torch
├── notebooks/                # cleaned research notebook
├── pyproject.toml            # package metadata and optional deps
└── requirements.txt          # training/runtime dependencies
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[train,dev]"
```

For Kaggle downloads, configure credentials first:

```bash
mkdir -p ~/.kaggle
# place kaggle.json there, then:
chmod 600 ~/.kaggle/kaggle.json
```

Download and unpack the competition data:

```bash
python scripts/download_kaggle.py --output data/asr_numbers
```

Expected files:

```text
data/asr_numbers/
├── train.csv
├── dev.csv
├── test.csv
├── sample_submission.csv
├── train/*.wav
├── dev/*.wav
└── test/*.wav
```

## Training

```bash
number-recognition train \
  --data-dir data/asr_numbers \
  --out-dir runs/tiny_conformer_candidate_rescore \
  --epochs 45
```

The default configuration mirrors the notebook:

- sample rate: `16 kHz`
- log-mel bins: `80`
- model size: about `4.36M` trainable parameters
- optimizer: `AdamW`
- objective: CTC loss plus auxiliary high/low/digit losses
- checkpoint: `runs/tiny_conformer_candidate_rescore/best.pt`

The notebook run filtered 12 out-of-range train rows and used approximately `12 541` train, `2 265` dev, and `2 582` test examples. The recorded research log reached dev CER near `0.0205` by epoch 31 before the candidate-rescoring experiments.

## Prediction

```bash
number-recognition predict \
  --data-dir data/asr_numbers \
  --checkpoint runs/tiny_conformer_candidate_rescore/best.pt \
  --output submission.csv
```

The output follows Kaggle's expected format:

```csv
filename,transcription
test/000000.wav,123456
```

## Development

Run the lightweight checks:

```bash
pytest -q
python -m compileall src scripts
```

Heavy training dependencies are kept in the `train` extra so the grammar tests can run quickly in CI without downloading PyTorch wheels.

## Notes

- Large local artifacts such as data, checkpoints, model weights, and submissions are ignored by Git.
- The project currently has no explicit open-source license. Add a `LICENSE` file before encouraging reuse outside this repository.
