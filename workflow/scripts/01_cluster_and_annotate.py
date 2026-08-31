import scanpy as sc
import pandas as pd
import numpy as np
import rapids_singlecell as rsc
import cupy as cp
import matplotlib.pyplot as plt
import random
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
cp.random.seed(SEED) 

#load data
print("Loading...")
adata = sc.read_h5ad('data/external/SEA-AD_Microglia-and-Immune_multi-regional_final-nuclei_AAIC-pre-release.2025-07-24.h5ad')
print(f"Success. Number of cells to be processed: {adata.n_obs}")
print("Transferring AnnData to GPU...")
rsc.get.anndata_to_GPU(adata)

#preprocessing
print("Data already log-normalised. Normalisation and scaling not performed")
neighbours=11
rsc.pp.neighbors(adata, use_rep="X_scVI", n_neighbors=neighbours, random_state=SEED)
rsc.tl.umap(adata, random_state=SEED)
print(f"Neighbours(k={neighbours}) calculated, UMAP performed.")
adata.raw=adata
rsc.tl.leiden(adata, resolution=0.45,key_added='leiden', random_state=SEED)
print("Leiden clustering performed")
rsc.tl.rank_genes_groups(adata, groupby='leiden',method='wilcoxon')
print("rankgenesgroups performed")
rsc.get.anndata_to_CPU(adata)
print("Transferring AnnData back to CPU for plotting...")

#calculate dendrogram
sc.tl.dendrogram(adata, groupby='leiden', use_rep='X_scVI')

sc.pl.rank_genes_groups_matrixplot(adata, n_genes=10, groupby='leiden', dendrogram=False, use_raw=True, cmap='viridis', show=False)
directory = 'figures/leiden_marker_genes_matrixplot.png'
plt.savefig(directory, bbox_inches='tight', dpi=300)
plt.close()

if 'rank_genes_groups'in adata.uns:
  del adata.uns['rank_genes_groups']
  print(f"Plot saved to {directory}. deleted rank_genes_groups from adata.uns")
  
#naming lymphocyte and macrophage clusters for exclusion from the microglia analysis
adata.obs['subtype'] = "subtype " + adata.obs['leiden'].astype(str)
sc.pl.umap(adata, color='leiden',size=5,alpha=0.5, title='Clusters (Leiden)', show=False)
plt.savefig('figures/umap_leiden_test.png', bbox_inches='tight')
sc.pl.umap(adata, color='Supertype',size=5,alpha=0.5, palette='tab20',title='SEA-AD Annotations', show=False)
plt.savefig('figures/umap_supertype_test.png', bbox_inches='tight')
print("Check figures folder for annotation transfer.")
plt.close()

options=['HOM1','HOM2','HOM3','DYS1','DYS2','LDAM','DAM','PROL','lymphocyte','macrophage']
print('Choose subtype names from the above:')
for option in options:
  print(options)

for subtype in adata.obs['subtype'].unique():
  mapping = input(f"Name this subtype generally using the options above: {subtype}: ")
  adata.obs['subtype'] = adata.obs['subtype'].replace({subtype:mapping})
adata.obs['subtype'] = adata.obs['subtype'].astype('category')
print("Subtypes annotated:")


sc.tl.dendrogram(adata, groupby='subtype', use_rep='X_scVI') #reprocess dendrogram on subtype for future steps 

#Save Processed Data
rsc.get.anndata_to_GPU(adata)
rsc.tl.rank_genes_groups(adata,'subtype',method='wilcoxon')
rsc.get.anndata_to_CPU(adata)
print("Differential expression computed.")

print(adata.obs['subtype'].unique())
#Save Processed Data
adata.write_h5ad('data/SEA-AD_Processed.h5ad')
print("Clustered and annotated data saved.")

