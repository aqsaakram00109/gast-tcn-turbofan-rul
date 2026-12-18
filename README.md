# gast-tcn-turbofan-rul
# GAST-TCN: Leakage-Safe Remaining Useful Life Prediction for Turbofan Engines
An end-to-end predictive maintenance study that estimates the Remaining Useful Life (RUL) of turbofan engines from multivariate sensor data. The project compares classical and deep learning models with a custom Gated Attentive Sensor Temporal Convolutional Network (GAST-TCN) under a strict engine-level evaluation protocol.

Contents
Highlights
Problem Statement
Dataset
Pipeline
Models
Evaluation Protocol
Results
Getting Started
Outputs
Limitations and Future Work

Highlights
Leakage control: engine-level splits, training-only preprocessing and automated audit checks.
Custom architecture: sensor gating, dilated causal convolutions and temporal attention.
Systematic tuning: Optuna search with grouped cross-validation.
Statistical analysis: paired bootstrap comparison, multi-seed runs and ablation study.
Uncertainty estimation: split-conformal prediction intervals.
Interpretability: permutation-based sensor importance and attention profiles.
Problem Statement

Given the last L = 30 cycles of sensor readings from an engine, predict the number of cycles remaining before failure. The target is capped at 125 cycles:

$$y_{i,t} = \min(T_i - t,\ 125)$$

where $T_i$ is the failure cycle of engine $i$ and $t$ is the current cycle.

Dataset

NASA C-MAPSS turbofan degradation simulation, subset FD001, obtained from a public GitHub mirror.

File	Description
train_FD001.txt	100 run-to-failure trajectories
test_FD001.txt	100 truncated trajectories
RUL_FD001.txt	Ground-truth RUL for the test engines

The notebook downloads these files into data/ if they are not already present.

Pipeline
Raw sensor data
Engine-level split
Training-only preprocessing
Causal windowing
Grouped CV tuning
Final training
Test evaluation
Statistics and interpretability
Models
Category	Models	Input
Baseline	Mean predictor	None
Classical	Ridge, Random Forest, HistGradientBoosting, XGBoost	Window statistics
Deep learning	LSTM, 1D-CNN	Raw sensor windows
Proposed	GAST-TCN	Raw sensor windows
GAST-TCN Architecture
Sensor gate: reweights sensor channels for each window.
Projection layer: maps sensors to a hidden representation.
Dilated causal residual blocks: capture degradation patterns at several time scales.
Temporal attention: weights the most informative cycles.
Regression head: combines the attention context with the latest state.
Evaluation Protocol
Partition	Share of training engines	Purpose
Development	70%	Feature selection, tuning and model fitting
Early stopping	15%	Epoch selection, ablation and sensor importance
Calibration	15%	Conformal intervals

The official test set is reserved for final evaluation.

Metrics: RMSE, MAE, R² and the asymmetric NASA score, which penalises late predictions more heavily than early ones.

Default configuration

Setting	Value
Cross-validation folds	3
Tuning trials per model	25
Maximum final epochs	100
Early-stopping patience	12
Random seeds (deep models)	5
Prediction interval level	90%
Results

Test performance on FD001 (lower RMSE, MAE and NASA score are better).

Model	RMSE	MAE	R²	NASA
HistGB	13.07	9.68	0.894	281
XGBoost	13.31	9.96	0.890	296
GAST-TCN (ours)	13.72	9.99	0.883	341
Random Forest	13.80	10.27	0.881	337
CNN-1D	14.17	10.30	0.875	326
LSTM	14.83	10.77	0.863	502
Ridge	15.80	13.05	0.845	419
Mean baseline	41.91	34.83	-0.094	33055

HistGradientBoosting achieved the lowest RMSE and GAST-TCN ranked third. The 95% paired bootstrap found no conclusive difference between GAST-TCN and any other trained model.

Getting Started
Google Colab or Kaggle
Upload RUL_Turbofan_GAST_TCN.ipynb.
Enable a GPU runtime (and internet access on Kaggle).
Run all cells.
Local Installation
bash
pip install numpy pandas matplotlib seaborn scikit-learn torch optuna xgboost jupyter
jupyter notebook RUL_Turbofan_GAST_TCN.ipynb

Setting the environment variable FAST_MODE=1 runs a shortened smoke test. Its results are not suitable for reporting.


Limitations

The data is simulated and may not reflect real fleet behaviour.
Only single operating condition subsets (FD001 and FD003) are supported.
The small test set (100 engines) limits the ability to separate closely performing models.
Deep models are seed-ensembled, while classical models are not.

Future work

Operating-regime normalisation for FD002 and FD004.
Cross-subset transfer learning.
Adaptive conformal prediction.
