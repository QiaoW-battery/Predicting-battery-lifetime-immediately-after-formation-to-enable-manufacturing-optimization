function struct_GPR = GPR(feature, y, number_cells, range_train_number, kernel, KS_feature_cols, model_feature_cols, result_name, w_mape, w_maxmape, w_mape_train, sampling_method, max_train_combinations)
%GPR_liu
% This function trains Gaussian Process Regression (GPR) models with different sampling strategies for battery aging prediction
% INPUTS:
%   feature             - Feature matrix
%   y                   - Target label vector
%   number_cells        - Total number of battery cells
%   range_train_number  - Array containing the number of training cells for each case
%   kernel              - Cell array of kernel function names for GPR
%   KS_feature_cols     - Column indices of features used for sample selection (KS / D-optimal / stratified K-means)
%   model_feature_cols  - Column indices of features used for GPR modeling
%   result_name         - Identifier of this experiment
%   w_mape              - Weight coefficient for test MAPE
%   w_maxmape           - Weight coefficient for maximum test MAPE
%   w_mape_train        - Weight coefficient for training MAPE
%   sampling_method     - Sampling strategy: 'random_mc' / 'ks' / 'kmeans_stratified' / 'doptimal'
%   max_train_combinations - Maximum number of random train-test splits (only valid for 'random_mc')
% OUTPUT:
%   struct_GPR          - Structure array storing prediction results for each training size
rng(123);

% Initialize result structure array
struct_GPR = struct(...
    'ntrain'            , [], ...
    'kernel'            , '', ...
    'mape_train'        , [], ...
    'mape_test'         , [], ...
    'max_test_mape'     , [], ...
    'id_train'          , [], ...
    'x_train'           , [], ...
    'x_test'            , [], ...
    'x_train_norm'      , [], ...
    'y_train_true_norm' , [], ...
    'y_train_true'      , [], ...
    'y_train_pre'       , [], ...
    'y_test_true'       , [], ...
    'y_test_pre'        , [], ...
    'y_test_pre_var'    , [], ...
    'mdl'               , [], ...
    'exp_name'          , '', ...
    'w_mape'            , [], ...
    'w_maxmape'         , [], ...
    'w_mape_train'      , []);
struct_GPR = repmat(struct_GPR, length(range_train_number), 1);

% Iterate over different training set sizes
for j = 1:length(range_train_number)
    ntrain                  = range_train_number(j);
    fprintf('\n%d cells training, sampling method: %s\n', ntrain, sampling_method);
    X_ks_raw                = feature(:, KS_feature_cols);
    X_ks                    = zscore(X_ks_raw);

    if strcmp(sampling_method, 'random_mc')
        % Monte Carlo random sampling branch with parallel computing (24 workers)
        parallel_workers = 24;
        poolobj = gcp('nocreate');
        if isempty(poolobj)
            parpool('Processes', parallel_workers);
            fprintf('Parallel pool not found. Create new pool with %d workers.\n', parallel_workers);
        else
            fprintf('Reuse existing parallel pool with %d workers.\n', poolobj.NumWorkers);
        end

        combinations = nchoosek(number_cells, ntrain);
        combinations_actual = min(max_train_combinations, combinations);
        which_cells = zeros(combinations_actual, ntrain);
        for c = 1:combinations_actual
            which_cells(c,:) = randperm(number_cells, ntrain);
        end
        como_results = cell(combinations_actual, 1);

        % Parallel evaluation for all candidate splits
        parfor k = 1:combinations_actual
            idx_train = which_cells(k,:);
            idx_test  = setdiff(1:number_cells, idx_train);

            y_train_true = y(idx_train,:);
            y_test_true  = y(idx_test,:);
            x_train_true = feature(idx_train, model_feature_cols);
            x_test_true  = feature(idx_test, model_feature_cols);

            [x_train_norm, mu_x_train, sigma_x_train] = zscore(x_train_true);
            x_test_norm = (x_test_true - mu_x_train) ./ sigma_x_train;

            [y_train_true_norm, mu_y_train, sigma_y_train] = zscore(y_train_true);
            y_test_true_norm = (y_test_true - mu_y_train) ./ sigma_y_train;

            como_best_metric = inf;
            como_best = [];
            for l = 1:length(kernel)
                mdl = fitrgp(x_train_norm, y_train_true_norm, "KernelFunction", kernel{l});
                y_train_pre_norm = predict(mdl, x_train_norm);
                [y_test_pre_norm, y_test_pre_norm_var] = predict(mdl, x_test_norm);

                y_train_pre = y_train_pre_norm * sigma_y_train + mu_y_train;
                y_test_pre  = y_test_pre_norm  * sigma_y_train + mu_y_train;
                y_test_pre_var = y_test_pre_norm_var .* sigma_y_train.^2;

                mape_train = mean(abs((y_train_pre - y_train_true) ./ y_train_true)) * 100;
                mape_test  = mean(abs((y_test_pre  - y_test_true ) ./ y_test_true )) * 100;
                max_test_mape = max(abs((y_test_pre  - y_test_true ) ./ y_test_true )) * 100;

                current_metric_test = w_mape * mape_test + w_maxmape * max_test_mape + w_mape_train * mape_train;
                if current_metric_test < como_best_metric
                    como_best_metric = current_metric_test;
                    como_best = struct(...
                        'ntrain', ntrain, 'kernel', kernel{l}, ...
                        'mape_train', mape_train, 'mape_test', mape_test, ...
                        'max_test_mape', max_test_mape, ...
                        'id_train', idx_train, 'x_train', x_train_true, 'x_test', x_test_true, ...
                        'x_train_norm', x_train_norm, 'y_train_true_norm', y_train_true_norm, ...
                        'y_train_true', y_train_true, 'y_train_pre', y_train_pre, ...
                        'y_test_true', y_test_true, 'y_test_pre', y_test_pre, ...
                        'y_test_pre_var', y_test_pre_var, ...
                        'mdl', mdl, ...
                        'exp_name', result_name, 'w_mape', w_mape, 'w_maxmape', w_maxmape, 'w_mape_train', w_mape_train);
                end
            end
            como_results{k} = como_best;
        end
        % Select the optimal split from all Monte Carlo candidates
        all_metric = cellfun(@(x)x.mape_test, como_results);
        [~, best_idx] = min(all_metric);
        struct_GPR(j) = como_results{best_idx};
    else
        % Single deterministic sampling branch: KS / stratified K-means / D-optimal (serial)
        switch sampling_method
            case 'ks'
                selectedIdx = kennardstone(X_ks, ntrain);
            case 'kmeans_stratified'
                selectedIdx = kmeans_stratified_sampling(X_ks, ntrain);
            case 'doptimal'
                selectedIdx = doptimal_subset(X_ks, ntrain);
        end

        idx_train = selectedIdx;
        idx_test  = setdiff(1:number_cells, idx_train);

        y_train_true            = y(idx_train,:);
        y_test_true             = y(idx_test,:);
        x_train_true            = feature(idx_train, model_feature_cols);
        x_test_true             = feature(idx_test, model_feature_cols);

        [x_train_norm, mu_x_train, sigma_x_train] = zscore(x_train_true);
        x_test_norm             = (x_test_true - mu_x_train) ./ sigma_x_train;

        [y_train_true_norm, mu_y_train, sigma_y_train] = zscore(y_train_true);
        y_test_true_norm        = (y_test_true - mu_y_train) ./ sigma_y_train;

        como_best_metric        = inf;
        como_best               = [];
        for l = 1:length(kernel)
            mdl                         = fitrgp(x_train_norm, y_train_true_norm, "KernelFunction", kernel{l});
            y_train_pre_norm            = predict(mdl, x_train_norm);
            [y_test_pre_norm, y_test_pre_norm_var] = predict(mdl, x_test_norm);

            y_train_pre                 = y_train_pre_norm * sigma_y_train + mu_y_train;
            y_test_pre                  = y_test_pre_norm  * sigma_y_train + mu_y_train;
            y_test_pre_var              = y_test_pre_norm_var .* sigma_y_train.^2;

            mape_train                  = mean(abs((y_train_pre - y_train_true) ./ y_train_true)) * 100;
            mape_test                   = mean(abs((y_test_pre  - y_test_true ) ./ y_test_true )) * 100;
            max_test_mape               = max(abs((y_test_pre  - y_test_true ) ./ y_test_true )) * 100;

            current_metric_test         = w_mape * mape_test + w_maxmape * max_test_mape + w_mape_train * mape_train;
            if current_metric_test < como_best_metric
                como_best_metric        = current_metric_test;
                como_best = struct(...
                    'ntrain', ntrain, 'kernel', kernel{l}, ...
                    'mape_train', mape_train, 'mape_test', mape_test, ...
                    'max_test_mape', max_test_mape, ...
                    'id_train', idx_train, 'x_train', x_train_true, 'x_test', x_test_true, ...
                    'x_train_norm', x_train_norm, 'y_train_true_norm', y_train_true_norm, ...
                    'y_train_true', y_train_true, 'y_train_pre', y_train_pre, ...
                    'y_test_true', y_test_true, 'y_test_pre', y_test_pre, ...
                    'y_test_pre_var', y_test_pre_var, ...
                    'mdl', mdl, ...
                    'exp_name', result_name, 'w_mape', w_mape, 'w_maxmape', w_maxmape, 'w_mape_train', w_mape_train);
            end
        end
        struct_GPR(j) = como_best;
    end
end
fprintf('\nPrediction task completed.\n');
end
