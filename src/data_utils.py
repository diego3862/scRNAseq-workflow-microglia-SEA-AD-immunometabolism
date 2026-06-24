import numpy as np
import pandas as pd
import gseapy as gp
import rapids_singlecell as rsc
import io
import requests
import scanpy as sc
import scFates as fps
import networkx as nx
import scipy.sparse as sp

#--------------------------------------------- used in workflow .py files ---------------------------------------------
def balance_AD_adata(adata):
  # Define AD Groups
  print("Defining AD Status groups...")
  ad_map = {'Not AD': 'No AD', 'Low': 'AD', 'Intermediate': 'AD', 'High': 'AD'}
  adata.obs['AD_Status'] = adata.obs['Overall AD neuropathological Change'].map(ad_map)

  def group_logic(obs):
      genotype = str(obs['APOE Genotype'])
      ad = str(obs['AD_Status'])
      if '3/3' in genotype and ad == 'No AD': return 'E33_Ctl'
      if '3/3' in genotype and ad == 'AD': return 'E33_AD'
      if '4/4' in genotype and ad == 'AD': return 'E44_AD'
      return 'Ignore'

  adata.obs['Venn_Group'] = adata.obs.apply(group_logic, axis=1)

  #stratification
  print("\nBalancing Sex and Brain Region proportions across groups using dynamic fractional multipliers...")

  target_groups = ['E33_Ctl', 'E33_AD', 'E44_AD']
  obs_df = adata.obs[adata.obs['Venn_Group'].isin(target_groups)].copy()

  #Combined covariate identifier
  obs_df['Covariate_Combo'] = obs_df['Sex'].astype(str) + "_" + obs_df['Brain Region'].astype(str)

  #Count cells
  counts = obs_df.groupby(['Venn_Group', 'Covariate_Combo'], observed=True).size().unstack(fill_value=0)
  counts = counts.loc[target_groups]

  #Identify the baseline (the group with the smallest total cell count)
  group_totals = counts.sum(axis=1)
  smallest_group = group_totals.idxmin()
  print(f"Smallest group identified as baseline: {smallest_group} ({group_totals[smallest_group]} total cells)")

  #Define the base profile and filter to combos that exist in all groups
  base_profile = counts.loc[smallest_group]
  valid_combos = [c for c in counts.columns if (counts[c] > 0).all()]
  base_profile = base_profile[valid_combos]

  print(f"\nBase profile proportions defined by {smallest_group}:")
  for c in valid_combos:
      print(f"  - {c}: {base_profile[c]} cells")

  balanced_indices = []
  np.random.seed(42)

  print("\n--- Applying Downsampling ---")
  #Calculate the fractional multiplier for each group and sample
  for grp in target_groups:
      #Find how many times the base profile fits into this group
      ratios = [counts.loc[grp, c] / base_profile[c] for c in valid_combos]
      
      #The bottleneck ratio is the maximum fractional multiplier we can use
      M = min(ratios)
      
      print(f"\nGroup {grp}: Max fractional multiplier = {M:.3f}x")
      
      for c in valid_combos:
          available_n = counts.loc[grp, c]
          
          # Calculate target number (truncate to integer)
          target_n = int(np.floor(base_profile[c] * M))
          
          print(f"  - {c}: {available_n} available -> sampling {target_n}")
          
          idx = obs_df[(obs_df['Venn_Group'] == grp) & (obs_df['Covariate_Combo'] == c)].index
          sampled = np.random.choice(idx, size=target_n, replace=False)
          balanced_indices.extend(sampled)

  #Subset the AnnData object to only  balanced cells
  adata = adata[balanced_indices].copy()
  adata.obs['Venn_Group'] = adata.obs['Venn_Group'].astype('category')
  print(f"Balancing complete. Proceeding with {adata.n_obs} perfectly matched cells.\n")
  return adata

#--------------------------------------------- used in Figure_1.ipynb ---------------------------------------------
def map_clusters_to_prater(cluster_markers_df, prater_excel_path):
  ref_df = pd.read_excel(prater_excel_path)

  paper_identity_map = {
      1:  "Homeostatic",
      2:  "Intermediate",
      3:  "Phagocytic (ELN)",
      4:  "Dystrophic",
      5:  "Stress-Autophagy",
      6:  "Inflammatory (AD-Enriched)",
      7:  "Motile",
      8:  "Canonical Inflammatory",
      9:  "Senescent-Like",
      10: "Proliferating"
  }

  ref_df['Cluster_Name'] = ref_df['Cluster'].map(
      lambda x: f"{x}: {paper_identity_map.get(x, 'Unknown')}"
  )

  paper_signatures = {}
  for cluster_label in ref_df['Cluster_Name'].unique():
      sig = ref_df[
          (ref_df['Cluster_Name'] == cluster_label) &
          (ref_df['p_val_adj'] < 0.05) &
          (ref_df['avg_logFC'] > 0)
      ].sort_values('avg_logFC', ascending=False).head(100)['Gene'].tolist()

      paper_signatures[cluster_label] = set(sig)


  your_clusters = cluster_markers_df['Cluster'].unique()
  mapping_data = []

  for your_cl in your_clusters:
      your_genes = set(cluster_markers_df[
          (cluster_markers_df['Cluster'] == your_cl) &
          (cluster_markers_df['logfoldchanges'] > 0)
      ].head(100)['names'])

      for cluster_label, paper_genes in paper_signatures.items():
          overlap = your_genes.intersection(paper_genes)
          mapping_data.append({
              'Your_Cluster': str(your_cl),
              'Paper_Reference': cluster_label,
              'Overlap_Count': len(overlap),
              'Top_Matching_Genes': ", ".join(list(overlap)[:10]) # Show first 10 matches
          })

  mapping_results_df = pd.DataFrame(mapping_data)
  pivot_df = mapping_results_df.pivot(index='Paper_Reference', columns='Your_Cluster', values='Overlap_Count')
  return pivot_df

#--------------------------------------------- Used in Figure_2.ipynb ---------------------------------------------
def get_percent_df(df, group_col, subtype_order):
    counts = pd.crosstab(df[group_col], df['subtype'])
    props = counts.div(counts.sum(axis=1), axis=0) * 100
    return props.reindex(columns=subtype_order).fillna(0)

def get_sets(df, lfc=0.25, p=0.05):
    up = set(df[(df['logfoldchanges'] > lfc) & (df['pvals_adj'] < p)]['names'])
    down = set(df[(df['logfoldchanges'] < -lfc) & (df['pvals_adj'] < p)]['names'])
    return up, down

def get_density(adata):
  print("Calculating UMAP densities for Figure 2...")
  rsc.get.anndata_to_GPU(adata)
  # Density for AD Status
  rsc.tl.embedding_density(adata, basis='umap', groupby='Overall AD neuropathological Change')
  # Density for Genotype
  rsc.tl.embedding_density(adata, basis='umap', groupby='APOE Genotype')
  rsc.get.anndata_to_CPU(adata)

def prep_response_discrepancy_matrix(df_e3, df_e4, p_val=0.05, top_n=50, shared_diff_thresh=0.5, metabolism_filtering=False, kegg_modules=None, custom_genes=None):
    """
    Identifies top discrepant genes between E3 AD response and E4 AD response.
    """
    if metabolism_filtering:
        if kegg_modules is None:
            raise ValueError("metabolism_filtering is True, but no kegg_modules list was provided!")
        
        import gseapy as gp
        print(f"Fetching KEGG genes for modules matching: {kegg_modules}...")
        
        # Download/Load the KEGG pathway dictionary
        kegg_dict = gp.get_library('KEGG_2021_Human')
        
        target_genes = set()
        found_pathways = []
        
        if custom_genes is not None:
            target_genes.update(custom_genes)

        # Search the KEGG database for matching pathway names (case-insensitive)
        for target_module in kegg_modules:
            for pathway_name, genes in kegg_dict.items():
                if target_module.lower() in pathway_name.lower():
                    target_genes.update(genes)
                    found_pathways.append(pathway_name)
                    
        print(f"  -> Found {len(target_genes)} unique genes across these KEGG pathways:")
        for p in set(found_pathways):
            print(f"     - {p}")
            
        if not target_genes:
            print("No genes found for your requested KEGG modules. Check spelling.")
            return None

        # Filter both input dataframes to only keep these specific KEGG genes
        df_e3 = df_e3[df_e3['names'].isin(target_genes)].copy()
        df_e4 = df_e4[df_e4['names'].isin(target_genes)].copy()
    #Merge dataframes on gene names
    merged = pd.merge(
        df_e3[['names', 'logfoldchanges', 'pvals_adj']], 
        df_e4[['names', 'logfoldchanges', 'pvals_adj']], 
        on='names', suffixes=('_E3', '_E4')
    )
    
    #Determine significance
    merged['sig_E3'] = merged['pvals_adj_E3'] < p_val
    merged['sig_E4'] = merged['pvals_adj_E4'] < p_val
    
    #Zero out non-significant LFCs for the difference math
    merged['lfc_plot_E3'] = np.where(merged['sig_E3'], merged['logfoldchanges_E3'], 0.0)
    merged['lfc_plot_E4'] = np.where(merged['sig_E4'], merged['logfoldchanges_E4'], 0.0)
    
    #Calculate Absolute Difference
    merged['abs_diff'] = abs(merged['lfc_plot_E3'] - merged['lfc_plot_E4'])
    
    #Apply the User's Logic Masks
    only_E3 = merged['sig_E3'] & ~merged['sig_E4']
    only_E4 = ~merged['sig_E3'] & merged['sig_E4']
    shared_sig = merged['sig_E3'] & merged['sig_E4'] & (merged['abs_diff'] > shared_diff_thresh)
    
    #Combine valid genes
    valid_mask = only_E3 | only_E4 | shared_sig
    filtered = merged[valid_mask].copy()
    
    #Drop Artifacts (LINC, AC, etc.)
    pattern = r'^(LINC|AC[0-9]+|AL[0-9]+|AF[0-9]+|AP[0-9]+|MT-)'
    filtered = filtered[~filtered['names'].str.contains(pattern, regex=True, na=False)].copy()
    
    if filtered.empty:
        return None

    #Extract Top N and sort them logically for a beautiful heatmap
    # First, grab the top N by absolute difference
    top_genes = filtered.nlargest(top_n, 'abs_diff').copy()
    
    #Then, sort them so the heatmap groups "E3 Only" -> "E4 Only" -> "Shared"
    def assign_category(row):
        if row['sig_E3'] and not row['sig_E4']: return 1
        if not row['sig_E3'] and row['sig_E4']: return 2
        return 3
        
    top_genes['category'] = top_genes.apply(assign_category, axis=1)
    top_genes = top_genes.sort_values(by=['category', 'abs_diff'], ascending=[True, False])
    
    #Format into a 2xN matrix
    matrix = top_genes.set_index('names')[['lfc_plot_E3', 'lfc_plot_E4']].T
    matrix.index = ['E3 AD Response', 'E4 AD Response']
    
    return matrix