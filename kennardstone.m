%% ########### Subfunction: Standard Kennard‑Stone Algorithm ###########
function selectedIdx = kennardstone(X, nSelect)
% Kennard‑Stone representative sample selection
% INPUT: X(Nsamples,Ndim): pre-standardized feature matrix; nSelect: number of samples to select
[N,~]=size(X);
D = pdist2(X,X);
% Step1: select the two farthest samples as initial set
[~,idx_max]=max(D(:));
[row1,row2]=ind2sub([N,N],idx_max);
selected = false(N,1);
selected(row1)=true;
selected(row2)=true;
while sum(selected) < nSelect
    unSel = ~selected;
    Dsub = D(unSel, selected);
    minDistVec = min(Dsub,[],2);
    [~,loc] = max(minDistVec);
    availIdx = find(unSel);
    newSel = availIdx(loc);
    selected(newSel)=true;
end
selectedIdx = find(selected);
end