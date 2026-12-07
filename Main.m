% This script compares multiple sampling strategies combined with SHAP-identified key features
%
% (Monte Carlo random sampling using all features)           MCRSA
% (Monte Carlo random sampling using key features)           MCRSK
% (Kennard–Stone sampling using key features)                KSSK
% (stratified K-means clustering sampling using key features)SKCSK
% (D-optimal subset sampling using key features)             DOSSK

%% Function
clc; clear; close all;
addpath('./func');

%% Load feature and prediction target from batch
feature = XXX;
y = XXX ; % y: prediction target
% Both feature and y are stored in the batch.
% feature: n-by-m matrix; n = number of battery cells, m = number of features
% Each prediction target: n-by-1 vector, n = number of battery cells

%% Shared hyperparameters (reused across all test cases)
params_common.number_cells       = XXX;
params_common.w_mape             = XXX; % test mean error;   
params_common.w_maxmape          = XXX; % maximum test error;
params_common.w_mape_train       = XXX; % train mean error
% These three coefficients are not globally optimal and are manually tuned to balance train mean error, test mean error and maximum test error until a satisfactory performance is achieved. 
% Adaptive optimization is feasible but computationally expensive.
params_common.range_train_number = XXX; 
params_common.max_train_combinations = 1000;% 1000 is not a hard limit. The total combinations are enormous; full evaluation is computationally infeasible, so a random subset is selected to reduce computation.
params_common.model_feature_cols = XXX;
params_common.Key_feature_cols   = XXX; % Indices of SHAP-identified key features
params_common.kernel = {
    'Exponential','ARDExponential',...
    'SquaredExponential','ARDSquaredExponential',...
    'Matern32','ARDMatern32',...
    'Matern52','ARDMatern52',...
    'RationalQuadratic','ARDRationalQuadratic'
};

%% Prediction
cfg = params_common;
cfg.sampling_method = 'random_mc';% 'ks' % 'doptimal' % 'kmeans_stratified'
cfg.result_name     = 'XXX';
struct_GPR = GPR(feature, y, cfg.number_cells, cfg.range_train_number, cfg.kernel, ...
    cfg.KS_feature_cols, cfg.model_feature_cols, cfg.result_name, cfg.w_mape, cfg.w_maxmape, cfg.w_mape_train, ...
    cfg.sampling_method, cfg.max_train_combinations);
save([cfg.result_name,'.mat'],'struct_GPR');


%% SHAP
clc; clear; close all;
load('struct_GPR');   % prediction result
name_feature = XXX;   % in the batch
result_name = 'XXX';    

model_idx = 1;  % Select the target model index for SHAP analysis
x_train_norm = struct_GPR(model_idx).x_train_norm;
mdl = struct_GPR(model_idx).mdl;

% Construct Kernel SHAP explainer
explainer = shapley(mdl, x_train_norm);
shap_values = fit(explainer, x_train_norm);

% Store SHAP results
struct_shap.shap_values = shap_values.Shapley;
struct_shap.shap_mean_abs = shap_values.MeanAbsoluteShapley;

% Rank features by mean absolute SHAP (descending)
shap_mean_abs_vec = struct_shap.shap_mean_abs{:,2};
[score_sorted, rank_idx] = sort(shap_mean_abs_vec, 'descend');
name_ranked = name_feature(rank_idx)';
rank_table = [name_ranked, num2cell(rank_idx), num2cell(score_sorted)];
struct_shap.rank_table = rank_table;

%% ========================================================================
% Given the large number of input features, the standard SHAP interaction calculation
% incurs excessive computational cost. Therefore, an alternative pairwise interaction
% metric is adopted for synergistic effect analysis.
% This metric keeps all features except the investigated pair fixed at their original sample values,
% and only replaces the two target features with their training-set mean as the baseline.

[num_sample, num_feature] = size(x_train_norm);
X_base = mean(x_train_norm, 1);
sample_interaction = zeros(num_sample, num_feature, num_feature);
interaction_matrix = zeros(num_feature, num_feature);

for f1 = 1:num_feature-1
    for f2 = f1+1:num_feature
        X11 = x_train_norm;
        X10 = x_train_norm;
        X10(:,f2) = X_base(f2);
        X01 = x_train_norm;
        X01(:,f1) = X_base(f1);
        X00 = x_train_norm;
        X00(:,f1) = X_base(f1);
        X00(:,f2) = X_base(f2);
        
        y11 = predict(mdl, X11);
        y10 = predict(mdl, X10);
        y01 = predict(mdl, X01);
        y00 = predict(mdl, X00);
        
        single_sample_inter = y11 - y10 - y01 + y00;
        sample_interaction(:,f1,f2) = single_sample_inter;
        sample_interaction(:,f2,f1) = single_sample_inter;
        
        interaction_matrix(f1,f2) = mean(single_sample_inter);
        interaction_matrix(f2,f1) = mean(single_sample_inter);
    end
end

struct_shap.sample_interaction = sample_interaction;
struct_shap.interaction_matrix = interaction_matrix;

% Rank features by total absolute interaction strength
interaction_score = sum(abs(interaction_matrix), 2);
[interaction_score_sorted, interaction_rank_idx] = sort(interaction_score, 'descend');
interaction_name_ranked = name_feature(interaction_rank_idx)';
interaction_rank_table = [interaction_name_ranked, num2cell(interaction_rank_idx), num2cell(interaction_score_sorted)];
struct_shap.interaction_rank_table = interaction_rank_table;

save([result_name,'_shap.mat'],'struct_shap');




