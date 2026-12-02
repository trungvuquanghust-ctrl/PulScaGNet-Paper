# Supplementary Frozen Test results

The exports record per-seed CLEAN and Mean30 metrics and the three-seed summary.
Each model was evaluated using the same 248 Test samples, with CLEAN and two
noise families at five SNRs (0, 5, 10, 15 and 20 dB) and three realizations per
family and SNR. Empirical Test noise uses Not-PD donors from the Test partition
with self-group exclusion. Mean30 excludes CLEAN and gives each noisy condition
equal weight. The standard deviation is computed across the three seed means.

| Model | 1D | 2D Guided | Uniform | G27 |
| --- | ---: | ---: | ---: | ---: |
| [InceptionTime-EfficientNet-B0](InceptionTime-EfficientNet-B0) · InceptionTime–EfficientNet-B0 | 93.51 ± 1.85 | 89.13 ± 1.79 | 94.21 ± 1.54 | 95.25 ± 0.85 |
| [DilatedTCN-ShuffleNetV2-x1.0](DilatedTCN-ShuffleNetV2-x1.0) · DilatedTCN–ShuffleNetV2 ×1.0 | 90.62 ± 5.08 | 90.18 ± 2.44 | 91.18 ± 3.04 | 93.23 ± 0.92 |

Values are Frozen Test Mean30 Macro-F1 in percent. `FUSION` denotes G27 in the
CSV exports. `2D_GUIDED` uses waveform-derived guidance. These supplementary
exports are from separate Config B runs. Their backbone registrations and
historical runner bundles are outside this DilatedTCN-ResNet18 code snapshot.
