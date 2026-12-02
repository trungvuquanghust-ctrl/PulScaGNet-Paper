# Reproducibility

Use the original split assignments, matched MAT/PNG inputs, and approved caches. The training runner verifies source pins and records the renderer, GPU, package versions, and checkpoint identity in the run manifest. Resume with the environment recorded by your run. Use one process per model and seed.

The reference archive records Python 3.13.16, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, and Tesla T4. Package names in requirements.txt are bootstrap dependencies. Exact runtime and renderer identity comes from the experiment manifests.

Train/Validation uses the original grouped OOF pipeline. Temperature and G27 fitting use Train OOF. Test preflight verifies each seed's completed run manifest, FULL checkpoints, and G27 state before reading the frozen Test cache. The evaluation grid is Clean plus two noise families at five SNRs and three repetitions. The empirical Test family uses same-partition Not-PD donors with self-group exclusion.

## Release scope

The six alternate-backbone source snapshots come from the DilatedTCN-ResNet18 Colab package. The release runner also exposes the native DilatedTCN-ResNet18 builder through the same entry point. A lab Drive URL in a cache error message was replaced with path-based guidance and its source pin was updated. The model equations, training settings and renderer are carried over from the experiment snapshot. Use a fresh output directory with the named model registry. Module names and import paths were updated, and source pins now point to the renamed modules.

Run this source snapshot into a fresh output root. Existing research archives require their original experiment runners because source and runner hashes are part of the frozen artifact checks. Frozen Test preflight writes the freeze receipt before the evaluation cache is accessed. Training in that output directory is blocked after this receipt is written. The packaging checks cover CLI entry points, configuration, and source hashes. The CPU smoke test covers waveform and guided-image forward passes and G27 fusion with synthetic parameters. CUDA reproduction with the approved datasets and caches remains to be validated.
