function idx_sel = doptimal_subset(X, nsel)
%DOPTIMAL_SUBSET D-optimal subset selection using Fedorov exchange algorithm (deterministic)
%   INPUT
%       X      : N×d feature matrix, standardized in advance is recommended
%       nsel   : number of samples to select
%   OUTPUT
%       idx_sel: row indices of selected samples, sorted in ascending order
%   PRINCIPLE: maximize det(X_sel'*X_sel), minimize the volume of parameter estimation covariance ellipsoid
[N, dim] = size(X);
if nsel >= N
    idx_sel = 1:N;
    return;
end
if nsel <= dim
    warning('D-optimal: nsel is not recommended to be smaller than feature dimension dim');
end
% ---------- Initialization: farthest-point greedy sampling to fill nsel samples ----------
D = pdist2(X,X);
[~,idx_max] = max(D(:));
[row1,row2] = ind2sub([N,N],idx_max);
selected = false(N,1);
selected(row1) = true;
selected(row2) = true;
while sum(selected) < nsel
    unSel = ~selected;
    Dsub = D(unSel, selected);
    minDistVec = min(Dsub,[],2);
    [~,loc] = max(minDistVec);
    availIdx = find(unSel);
    newSel = availIdx(loc);
    selected(newSel)=true;
end
idx_sel = find(selected);
idx_rem = setdiff(1:N, idx_sel);
maxIter = 200;
tol = 1e-8;
for iter = 1 : maxIter
    Xs = X(idx_sel, :);
    M = Xs' * Xs;
    M_inv = pinv(M);
    % D-gain for candidate samples to be included
    gain = zeros(length(idx_rem),1);
    for ii = 1:length(idx_rem)
        xi = X(idx_rem(ii), :)';
        gain(ii) = xi' * M_inv * xi;
    end
    [bestGain, inLoc] = max(gain);
    % Loss for selected samples to be removed
    loss = zeros(length(idx_sel),1);
    for ii = 1:length(idx_sel)
        xi = X(idx_sel(ii), :)';
        loss(ii) = xi' * M_inv * xi;
    end
    [worstLoss, outLoc] = min(loss);
    % Fedorov exchange rule: perform exchange if gain > loss
    if bestGain - worstLoss > tol
        idx_sel(outLoc) = idx_rem(inLoc);
        idx_rem = setdiff(1:N, idx_sel);
    else
        break; % Converged, terminate iteration
    end
end
idx_sel = sort(idx_sel);
end