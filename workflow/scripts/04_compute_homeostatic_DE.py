import scanpy as sc
import pandas as pd
import rapids_singlecell as rsc
import cupy as cp

cluster_no='4'

# 1. Load Data
print("Loading processed AnnData...")
adata = sc.read_h5ad('data/SEA-AD_Processed.h5ad')
adata.raw = adata # Ensure raw counts are available for DE

#run Differential Expression vs homeostatic Cluster (cluster_no)
print(f"Transferring to GPU and calculating DE against Cluster {cluster_no}...")
adata.obs['leiden'] = adata.obs['leiden'].astype('category')
rsc.get.anndata_to_GPU(adata)

rsc.tl.rank_genes_groups(adata, groupby='leiden', method='wilcoxon', reference=cluster_no, use_raw=True)

# extract and Format Results
rsc.get.anndata_to_CPU(adata)
all_cluster_data = []
clusters = [c for c in adata.obs['leiden'].unique() if c != cluster_no]

for cluster in clusters:
    result = sc.get.rank_genes_groups_df(adata, group=str(cluster))
    sig_result = result[result['pvals_adj'] < 0.05].copy()
    sig_result['Cluster'] = cluster
    all_cluster_data.append(sig_result)

cluster_markers_vs_homeo_df = pd.concat(all_cluster_data, ignore_index=True)

# --save--
save_path = "data/cluster_markers_vs_homeo.csv"
cluster_markers_vs_homeo_df.to_csv(save_path, index=False)
print(f"Homeostatic DE results saved to: {save_path}")