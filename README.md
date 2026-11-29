# PulScaGNet

PulScaGNet classifies four partial-discharge categories from paired pulse waveforms and continuous wavelet transform scalograms. It combines a temporal branch, waveform-guided spatial pooling, and a calibrated logistic fusion gate.

This repository packages the Fixed SS9 backbone study. **TCN + ResNet18** is the reference pair, and the six alternatives use the same locked training recipe.

## Installation

Use Python 3.11 or later and a CUDA-enabled PyTorch and torchvision pair compatible with your GPU. Install the remaining dependencies in a fresh environment.

```bash
python -m pip install -r requirements.txt
python scripts/check_config.py
```

See [reproducibility](docs/reproducibility.md) for the historical runtime, manifest checks, and release provenance.

## CPU smoke test

From the repository root, run a synthetic forward pass through both experts,
temperature scaling, G27 feature construction, and probability fusion.

```bash
python pulscagnet/smoke_test.py SS9
```

This test needs CPU PyTorch and torchvision plus the listed dependencies. It uses
synthetic inputs and parameters and does not report classification performance.

## Data

The lab dataset and cached views are access-restricted. The repository contains
the code and synthetic smoke test. Reproducing the paper runs requires authorized
access to the original paired dataset and caches. See [data layout](datasets/README.md).

## Fixed SS9 configurations

| ID | Waveform branch | Scalogram branch | Output directory |
|---|---|---|---|
| `LOCK_CNN_MOBILE` | CNN1D | MobileNetV3 Large | `01_CNN1D_MobileNetV3_Large` |
| `SS9` | TCN | ResNet18 | `02_TCN_ResNet18` |
| `LOCK_INC_MOBILE` | InceptionTime (single encoder) | MobileNetV3 Large | `03_InceptionTime_MobileNetV3_Large` |
| `LOCK_INC_RESNET18` | InceptionTime (single encoder) | ResNet18 | `04_InceptionTime_ResNet18` |
| `EXT_TCN_MOBILE` | TCN | MobileNetV3 Large | `05_TCN_MobileNetV3_Large` |
| `EXT_TCN_RESNET50` | TCN | ResNet50 | `06_TCN_ResNet50` |
| `EXT_CNN_RESNET18` | CNN1D | ResNet18 | `07_CNN1D_ResNet18` |

The [locked configuration](configs/training_config.toml) records the optimizer and training settings. The Python runner implements these values and the configuration check detects drift. Each seed fits its own temperatures, scaler and G27 coefficients on grouped Train OOF predictions.

## Train and validate

Set the four paths according to your environment. Use the output directory shown in the table for the selected model.

```bash
PROJECT_ROOT=/path/to/outputs
MAT_ROOT=/path/to/pulses
PNG_ROOT=/path/to/scalograms
VAL_CACHE=/path/to/validation-cache

for seed in 1001 1002 1003; do
  python pulscagnet/train.py \
    --model SS9 --seed "$seed" \
    --mat-root "$MAT_ROOT" --png-root "$PNG_ROOT" \
    --noisy-root "$VAL_CACHE" \
    --model-folder "$PROJECT_ROOT/02_TCN_ResNet18" --precision FP32 || exit 1
done
```

## Evaluate the frozen Test split

```bash
python pulscagnet/test.py preflight \
  --model SS9 --project-root "$PROJECT_ROOT"

python pulscagnet/test.py test \
  --model SS9 --project-root "$PROJECT_ROOT" \
  --shared-test-dir /path/to/frozen-test-cache
```

Preflight freezes the three completed seeds. The training entry point rejects further training in that output directory once it is frozen. The Test runner rechecks preflight, validates cache hashes, and writes metrics and the completion receipt under the model directory. Validation and Test report Macro-F1 over 30 noisy conditions as well as Clean.

## Repository layout

- [`pulscagnet/`](pulscagnet/) — Train/Validation, frozen Test, and model and evaluation modules
- [`configs/`](configs/) — reference experiment settings
- [`datasets/`](datasets/) — dataset and cache layout
- [`docs/architecture.md`](docs/architecture.md) — branch architecture and fusion
- [`docs/reproducibility.md`](docs/reproducibility.md) — artifact checks and release scope

## Supplementary results

[Three-seed Frozen Test exports](results/frozen_test/README.md) cover
InceptionTime–EfficientNet-B0 and DilatedTCN–ShuffleNetV2 ×1.0. The training
commands above cover the seven Fixed SS9 configurations in the registry.
