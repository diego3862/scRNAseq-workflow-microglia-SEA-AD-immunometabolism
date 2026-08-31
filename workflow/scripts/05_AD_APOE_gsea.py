import os
import sys
import pandas as pd
from src.data_utils import get_signed_enrichment_long

INPUT_E33 = 'data/de_e33_ad_vs_ctl.csv'
INPUT_E44 = 'data/de_e44_ad_vs_ctl.csv'
OUTPUT_KEGG = 'data/APOE_gsea_kegg.csv'
OUTPUT_TRRUST = 'data/APOE_gsea_trrust.csv'

print("Loading E33 and E44 DE results...")
df_e33 = pd.read_csv(INPUT_E33)
df_e44 = pd.read_csv(INPUT_E44)

# Clean artifacts
pattern = r'^(LINC|AC[0-9]+|AL[0-9]+|AF[0-9]+|AP[0-9]+|MT-)'
df_e33 = df_e33[~df_e33['names'].str.contains(pattern, regex=True, na=False)]
df_e44 = df_e44[~df_e44['names'].str.contains(pattern, regex=True, na=False)]

# dictionary prep
p_cutoff = 0.05
lfc_thresh = 0.25

e33_up = set(df_e33[(df_e33['pvals_adj'] < p_cutoff) & (df_e33['logfoldchanges'] > lfc_thresh)]['names'])
e33_dn = set(df_e33[(df_e33['pvals_adj'] < p_cutoff) & (df_e33['logfoldchanges'] < -lfc_thresh)]['names'])

e44_up = set(df_e44[(df_e44['pvals_adj'] < p_cutoff) & (df_e44['logfoldchanges'] > lfc_thresh)]['names'])
e44_dn = set(df_e44[(df_e44['pvals_adj'] < p_cutoff) & (df_e44['logfoldchanges'] < -lfc_thresh)]['names'])

gene_dict = {
    ('Shared', 'Up'): list(e33_up & e44_up),
    ('Shared', 'Down'): list(e33_dn & e44_dn),
    ('E3/3 Only', 'Up'): list(e33_up - e44_up),
    ('E3/3 Only', 'Down'): list(e33_dn - e44_dn),
    ('E4/4 Only', 'Up'): list(e44_up - e33_up),
    ('E4/4 Only', 'Down'): list(e44_dn - e33_dn)
}

# RUN GSEA
print("\nRunning GSEA for KEGG Pathways...")
kegg_df = get_signed_enrichment_long(gene_dict, ['KEGG_2021_Human'])
if kegg_df is not None:
    kegg_df.to_csv(OUTPUT_KEGG, index=False)
    print("Saved KEGG Venn GSEA.")

print("\nRunning GSEA for TRRUST Regulons...")
trrust_df = get_signed_enrichment_long(gene_dict, ['TRRUST_Transcription_Factors_2019'])
if trrust_df is not None:
    trrust_df.to_csv(OUTPUT_TRRUST, index=False)
    print("Saved TRRUST Venn GSEA.")