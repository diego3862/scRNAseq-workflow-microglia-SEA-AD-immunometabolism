import os
import sys
import scanpy as sc
import pandas as pd

from src.data_utils import get_signed_enrichment_long

#Define paths
DATA_PATH = 'data/SEA-AD_Processed.h5ad'
OUTPUT_KEGG = 'data/subtype_markers_kegg.csv'
OUTPUT_TRRUST = 'data/subtype_markers_trrust.csv'

#load data
print("Loading processed AnnData...")
adata = sc.read_h5ad(DATA_PATH) 

if 'rank_genes_groups' not in adata.uns:
    raise KeyError("rank_genes_groups not found in adata.uns. Ensure it was computed during preprocessing.")

print("Extracting rank_genes_groups for all subtypes...")
marker_df = sc.get.rank_genes_groups_df(adata, group=None) #group=None extracts all

adata.file.close() #ram efficient
del adata

#clean and format data
marker_df = marker_df.rename(columns={'group': 'Cluster_State'})
pattern = r'^(LINC|AC[0-9]+|AL[0-9]+|AF[0-9]+|AP[0-9]+|MT-)'# Filter out gene prefixes to get cleaner alignment
marker_df = marker_df[~marker_df['names'].str.contains(pattern, regex=True, na=False)].copy()


# Dictionary prep logic 
p_cutoff = 0.05
lfc_thresh = 0.25

gene_dict = {}
for subtype in marker_df['Cluster_State'].unique():
    gene_dict[(subtype, 'Up')] = marker_df[(marker_df['Cluster_State'] == subtype) & (marker_df['pvals_adj'] < p_cutoff) & (marker_df['logfoldchanges'] > lfc_thresh)]['names'].tolist()
    gene_dict[(subtype, 'Down')] = marker_df[(marker_df['Cluster_State'] == subtype) & (marker_df['pvals_adj'] < p_cutoff) & (marker_df['logfoldchanges'] < lfc_thresh)]['names'].tolist()


#run enrichment and save
print("\nRunning GSEA for KEGG Pathways...")
kegg_df = get_signed_enrichment_long(gene_dict, ['KEGG_2021_Human'])

if kegg_df is not None:
    kegg_df.to_csv(OUTPUT_KEGG, index=False)
    print(f"Saved KEGG enrichment to {OUTPUT_KEGG}")
else:
    print("No significant KEGG terms found.")