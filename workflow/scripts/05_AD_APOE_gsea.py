import os
import sys
import pandas as pd
import gseapy as gp
import numpy as np

INPUT_E33 = 'data/de_e33_ad_vs_ctl.csv'
INPUT_E44 = 'data/de_e44_ad_vs_ctl.csv'
OUTPUT_KEGG = 'data/venn_gsea_kegg.csv'
OUTPUT_TRRUST = 'data/venn_gsea_trrust.csv'

def get_sig_genes(df, lfc_thresh=0.25, p_thresh=0.05):
    up = set(df[(df['logfoldchanges'] > lfc_thresh) & (df['pvals_adj'] < p_thresh)]['names'])
    dn = set(df[(df['logfoldchanges'] < -lfc_thresh) & (df['pvals_adj'] < p_thresh)]['names'])
    return up, dn

def run_grouped_venn_enrichment(venn_dict, libraries, top_n=15):
    results = []
    captured_terms = set()
    
    for group_name, directions in venn_dict.items():
        for direction, genes in directions.items():
            if len(genes) < 5: continue
            
            try:
                enr = gp.enrichr(gene_list=genes, gene_sets=libraries, organism='homo sapiens').results
                enr = enr[enr['Adjusted P-value'] < 0.05].copy()
                if enr.empty: continue

                # Map the Venn category to the 'Subtype' column to trick the plotter
                enr['Subtype'] = group_name 
                
                # Sign: positive for 'Up', negative for 'Down' (red/blue mapping)
                sign = 1 if direction == 'Up' else -1
                enr['Signed_P'] = -np.log10(enr['Adjusted P-value'].replace(0, 1e-300)) * sign
                
                # Calculate Gene Ratio
                enr['Gene_Ratio'] = enr['Overlap'].apply(lambda x: float(x.split('/')[0])/float(x.split('/')[1]))

                # Capture top terms
                top_terms = enr.nsmallest(top_n, 'Adjusted P-value')['Term'].tolist()
                captured_terms.update(top_terms)
                results.append(enr)
            except Exception as e:
                print(f"Skipping {group_name} {direction} due to API error: {e}")
                continue

    if not results: return None
    full_df = pd.concat(results)
    
    # Filter to only keep top terms, resolve duplicates
    full_df = full_df[full_df['Term'].isin(captured_terms)].copy()
    full_df['abs_P'] = full_df['Signed_P'].abs()
    full_df = (full_df.sort_values('abs_P', ascending=False)
               .drop_duplicates(subset=['Term', 'Subtype'])
               .drop(columns=['abs_P']))
    
    return full_df[['Term', 'Subtype', 'Signed_P', 'Gene_Ratio']]


print("Loading E33 and E44 DE results...")
df_e33 = pd.read_csv(INPUT_E33)
df_e44 = pd.read_csv(INPUT_E44)

# Clean artifacts
pattern = r'^(LINC|AC[0-9]+|AL[0-9]+|AF[0-9]+|AP[0-9]+|MT-)'
df_e33 = df_e33[~df_e33['names'].str.contains(pattern, regex=True, na=False)]
df_e44 = df_e44[~df_e44['names'].str.contains(pattern, regex=True, na=False)]

#Get sets
e33_up, e33_dn = get_sig_genes(df_e33)
e44_up, e44_dn = get_sig_genes(df_e44)

#Create the 3 Grouped Sets
venn_sets = {
    'Shared': {
        'Up': list(e33_up & e44_up),
        'Down': list(e33_dn & e44_dn)
    },
    'E3/3 Only': {
        'Up': list(e33_up - e44_up),
        'Down': list(e33_dn - e44_dn)
    },
    'E4/4 Only': {
        'Up': list(e44_up - e33_up),
        'Down': list(e44_dn - e33_dn)
    }
}

#Run GSEA
print("\nRunning GSEA for KEGG Pathways...")
kegg_df = run_grouped_venn_enrichment(venn_sets, ['KEGG_2021_Human'])
if kegg_df is not None:
    kegg_df.to_csv(OUTPUT_KEGG, index=False)
    print("Saved KEGG Venn GSEA.")

print("\nRunning GSEA for TRRUST Regulons...")
trrust_df = run_grouped_venn_enrichment(venn_sets, ['TRRUST_Transcription_Factors_2019'])
if trrust_df is not None:
    trrust_df.to_csv(OUTPUT_TRRUST, index=False)
    print("Saved TRRUST Venn GSEA.")
