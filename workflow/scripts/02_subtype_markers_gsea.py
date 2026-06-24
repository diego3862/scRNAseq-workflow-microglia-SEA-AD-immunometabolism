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

#run enrichment and save
print("\nRunning GSEA for KEGG Pathways...")
kegg_df = get_signed_enrichment_long(marker_df, ['KEGG_2021_Human'], p_cutoff=0.05, top_n=5)

if kegg_df is not None:
    kegg_df.to_csv(OUTPUT_KEGG, index=False)
    print(f"Saved KEGG enrichment to {OUTPUT_KEGG}")
else:
    print("No significant KEGG terms found.")

print("\nRunning GSEA for TRRUST Transcription Factors...")
trrust_df = get_signed_enrichment_long(marker_df, ['TRRUST_Transcription_Factors_2019'], p_cutoff=0.05, top_n=5)

if trrust_df is not None:
    trrust_df.to_csv(OUTPUT_TRRUST, index=False)
    print(f"Saved TRRUST enrichment to {OUTPUT_TRRUST}")
else:
    print("No significant TRRUST terms found.")