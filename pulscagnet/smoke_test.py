"""Exercise the two expert heads and G27 application with synthetic CPU inputs."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parent / "core" / "paired_backbones"))
import training_core as core
from backbones import CHOICES, install
from calibration import apply_serialized_gate
from fusion_features import cwt5_from_rgb, g27_matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["DilatedTCN-ResNet18", *CHOICES])
    args = parser.parse_args()

    torch.manual_seed(1001)
    torch.set_num_threads(2)
    if args.model != "DilatedTCN-ResNet18":
        install(core, args.model)
    config = core.CFG(device="cpu")
    rgb = torch.randint(0, 256, (2, 224, 224, 3), dtype=torch.uint8)
    batch = {
        "x1d": torch.randn(2, 1, 1280),
        "features": torch.randn(2, 6),
        "x2d": rgb.permute(0, 3, 1, 2).float() / 255,
    }

    probabilities = []
    for branch, temperature in (("1d", 1.1), ("2d-guided", 1.2)):
        expert = core.build_model(branch, args.model, config).eval()
        with torch.inference_mode():
            out = expert(batch)
        logits = out["logits"]
        assert logits.shape == (2, 4) and torch.isfinite(logits).all()
        if branch == "2d-guided":
            assert out["attention"].shape == (2, 7, 7)
            assert torch.isfinite(out["attention"]).all()
        probabilities.append(softmax(logits.numpy().astype(np.float64) / temperature, axis=1))
        print(f"{args.model}: {branch} forward pass OK")

    p1, p2 = probabilities
    cwt5 = cwt5_from_rgb(rgb.numpy())
    features = g27_matrix(p1, p2, batch["features"].numpy(), cwt5)
    assert features.shape == (2, 27) and np.isfinite(features).all()
    gate = {
        "kind": "LOGISTIC_INFORMED",
        "scaler_mean": np.zeros(27),
        "scaler_scale": np.ones(27),
        "weights": np.full((1, 27), 0.05),
        "intercept": [0.3],
    }
    fused, alpha = apply_serialized_gate(gate, features, p1, p2)
    assert alpha.shape == (2,) and ((0 < alpha) & (alpha < 1)).all()
    assert fused.shape == (2, 4) and np.allclose(fused.sum(axis=1), 1)
    np.testing.assert_allclose(fused, (1 - alpha[:, None]) * p1 + alpha[:, None] * p2)
    print(f"{args.model}: G27 and probability fusion OK")


if __name__ == "__main__":
    main()
