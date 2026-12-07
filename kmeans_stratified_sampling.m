function idx_sel = kmeans_stratified_sampling(X, nsel)
% K-means stratified sampling: pick one sample from each cluster
[N,~] = size(X);
n_cluster = nsel;
rng(123);
cluster_id = kmeans(X, n_cluster,'Replicates',5);
idx_sel = [];
for c = 1:n_cluster
    members = find(cluster_id == c);
    pick = randsample(members,1);
    idx_sel = [idx_sel; pick];
end
idx_sel = sort(idx_sel);
end