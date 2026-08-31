import os
import sys
import scanpy as sc
import pandas as pd
import numpy as np
import rapids_singlecell as rsc
import cupy as cp
from src.data_utils import assign_ad_groups

# Define paths
DATA_PATH = 'data/SEA-AD_Processed.h5ad'
OUTPUT_E33 = 'data/de_e33_ad_vs_ctl.csv'
OUTPUT_E44 = 'data/de_e44_ad_vs_ctl.csv'

# Load Data
print("Loading data...")
adata = sc.read_h5ad(DATA_PATH)
adata.raw = adata

adata=assign_ad_groups(adata)

# Differential expression
print("Transferring to GPU...")
rsc.get.anndata_to_GPU(adata)

print("Running DE for E33 AD vs Ctl...")
rsc.tl.rank_genes_groups(adata, groupby='Venn_Group', groups=['E33_AD'], 
                          reference='E33_Ctl', method='wilcoxon', key_added='de_e33')

print("Running DE for E44 AD vs Ctl...")
rsc.tl.rank_genes_groups(adata, groupby='Venn_Group', groups=['E44_AD'], 
                          reference='E33_Ctl', method='wilcoxon', key_added='de_e44')

# Extract and Save
print("Transferring to CPU...")

df_e33 = sc.get.rank_genes_groups_df(adata, group=None, key='de_e33')
df_e44 = sc.get.rank_genes_groups_df(adata, group=None, key='de_e44')

df_e33.to_csv(OUTPUT_E33, index=False)
df_e44.to_csv(OUTPUT_E44, index=False)

print(f"\nDE results saved to {OUTPUT_E33} and {OUTPUT_E44}")