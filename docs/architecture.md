# Architecture

The DilatedTCN-ResNet18 reference configuration uses a TCN for the 1D waveform branch and a ResNet18 for the 2D scalogram branch. The 2D branch uses waveform-guided pooling over the spatial feature map. Each branch returns four logits for the PD label set.

The fusion stage applies per-branch temperature scaling and combines the two probability vectors using a sample-dependent weight learned by the G27 logistic gate. Temperature, feature scaling, and gate coefficients are fitted per seed from grouped Train out-of-fold predictions. The gate regularization setting is fixed across the study.

The source snapshot is the reference for model dimensions, feature definitions, and tensor interfaces.
