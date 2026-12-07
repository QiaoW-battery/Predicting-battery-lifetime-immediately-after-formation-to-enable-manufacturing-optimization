# Predicting-battery-lifetime-immediately-after-formation-to-enable-manufacturing-optimization
The custom code enables prediction of battery capacity and ageing modes immediately after battery formation, with identification of key features to provide feedback for formation process optimization, based on GPR and SHAP interpretable analysis.
<img width="945" height="889" alt="image" src="https://github.com/user-attachments/assets/acbbbb96-47b5-4573-85d9-20e3a43b7e53" />

## Environment
The codebase has been tested with the following setup:
- MATLAB: R2021b or newer
- Toolbox: Statistics and Machine Learning Toolbox

## Quick start
```matlab
% 1. Add path for function files
addpath('./func')

% 2. Load dataset
% X: m × n double matrix, m = number of batteries, n = number of features
% y: m × 1 double vector, prediction target
load('batch/feature_and_target.mat')

% 3. Run the main script
Main

## File description

- Main.m: Main workflow
- GPR.m: Gaussian process regression model, supports parameter tuning and Monte-Carlo training set selection
- kennardstone.m: Kennard–Stone sampling using key features (KSSK)
- doptimal_subset.m: D-optimal subset sampling using key features (DOSSK)
- kmeans_stratified_sampling.m: Stratified K-means Clustering Sampling to Key Features (SKCSK)

## Data

The dataset is available at Zenodo:
[https://doi.org/10.5281/zenodo.24916200](https://doi.org/10.5281/zenodo.24916200)

## Citation

If you use this code, please cite our corresponding article upon publication.
