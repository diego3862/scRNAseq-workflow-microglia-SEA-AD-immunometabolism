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

  return balanced_indices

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
    
    

#--------------------------------------------- used in figure_3.ipynb ---------------------------------------------


def get_validated_ferroptosis(file_path):
    """Filters FerrDb CSVs for 'validated' and 'ferroptosis' entries."""
    import pandas as pd
    df = pd.read_csv(file_path)
    mask = (df['Confidence'].str.lower() == 'validated') & (df['RCD'].str.lower() == 'ferroptosis')
    return df['Symbol'][mask].unique().tolist()

def get_sig_sets_for_list(df, target_list, lfc=0.25, p=0.05):
    """Returns Up and Down gene sets filtered by a specific target gene list."""
    sig_df = df[(df['pvals_adj'] < p) & (df['names'].isin(target_list))]
    up = set(sig_df[sig_df['logfoldchanges'] > lfc]['names'])
    down = set(sig_df[sig_df['logfoldchanges'] < -lfc]['names'])
    return up, down
    
#--------------------------------------------- used in figure_4.ipynb ---------------------------------------------

def identify_target_milestones(adata, destination_subtypes, threshold=0.2, only_leaf= False,milestone_key='milestones', subtype_key='subtype'):
    #Build proportion table
    ct = pd.crosstab(adata.obs[milestone_key], adata.obs[subtype_key], normalize='index')
    if only_leaf:
        #Identify leaf nodes (tips with degree 1, excluding root)
        graph = adata.uns['graph']
        adj = graph['B']  # Adjacency matrix
        degrees = np.array(adj.sum(axis=1)).flatten()
        
        #Get milestone names that correspond to degree-1 nodes (and aren't the root index)
        leaf_milestones = [
            m for m, idx in graph['milestones'].items() 
            if degrees[idx] == 1 and idx != graph.get('root', -1)
        ]
        ct = ct.loc[ct.index.isin(leaf_milestones)]

    target_state = {}
    for s in destination_subtypes:
        if s in ct.columns:
            # Filter by threshold and sort by purity (highest proportion first)
            matches = ct[ct[s] >= threshold][s].sort_values(ascending=False).index.tolist()
            # Convert to int if numeric-string, else keep as is (scFates often uses strings)
            target_state[s] = [int(float(m)) if str(m).replace('.0','').isdigit() else m for m in matches]
        else:
            print(f"Warning: {s} not found in {subtype_key}")
    print(f"Nodes in target subtypes: {target_state}")
    return target_state


def generate_branch_expression(adata, root_nodes=None, target_states=None, target_genes=None):
    #Default Parameters based on your exact definitions
    if root_nodes is None:
        
        print("no root_nodes provided")
        return  

    if target_states is None:
        print("no target_states provided")
        return

    if target_genes is None:
        target_genes = list(set([
            'P2RY12','CX3CR1','TMEM119','APOE','TREM2','GPNMB','CD74','SPP1',
            'SLC7A7','SLC1A2','SLC1A5','SLC1A3','SLC1A2','SLC38A2','DNMT3A','DNMT1',
            'OGDH','IDH2','ACO2','PPT1','PKM','ENO1','PGK1','GAPDH','NAMPT','ALOX15B',
            'ALOX5','ALOX12','ACSL1','ACSL4','GSTP1','FOXO1','PDK4','TFEB','NCOA4',
            'LPCAT1','LPCAT3','FTL','FTH1','CD163','TFRC','GPX4','SLC7A11','SLC3A2',
            'NFE2L2','HIF1A','CLEC7A', 'CD68', 'ITGAX'
        ]))

    #-- extract adjacency matrix from tree --
    adj_matrix = adata.uns['graph']['B']

    #-- gracefully handle dense or sparse matrix formats --
    if hasattr(adj_matrix, "toarray"):
        adj_matrix = adj_matrix.toarray()
    elif hasattr(adj_matrix, "todense"):
        adj_matrix = np.array(adj_matrix.todense())

    #-- build graph from numpy array --
    G = nx.from_numpy_array(adj_matrix)

    #-- trace shortest path from closest root to grouped leaves --
    all_branches = {}
    for state_name, terminals in target_states.items():
        state_nodes = set()
        for leaf in terminals:
            best_path = []
            min_length = float('inf')

            # Check path from each root and find the closest one
            for root in root_nodes:
                if nx.has_path(G, source=root, target=leaf):
                    current_path = nx.shortest_path(G, source=root, target=leaf)
                    if len(current_path) < min_length:
                        min_length = len(current_path)
                        best_path = current_path

            if not best_path:
                print(f"Warning: No path found to terminal node {leaf} from any root.")

            # Update set to combine shared trunks and distinct tips
            state_nodes.update([str(node) for node in best_path])

        all_branches[state_name] = list(state_nodes)

    print(f"Generated {len(all_branches)} biological branches")
    for name, nodes in all_branches.items():
        print(f"{name}: {nodes}")

    #dynamically assign cells to branches 
    # Ensure milestones are strings for matching
    adata.obs['milestones'] = adata.obs['milestones'].astype(str)

    branch_columns = []
    for branch_name, branch_nodes in all_branches.items():
        col_name = f'path_{branch_name}'
        adata.obs[col_name] = adata.obs['milestones'].isin(branch_nodes)
        branch_columns.append(col_name)

    #generate branch expression dataframe 
    # Check if adata is on GPU and move it to CPU safely inside the utility
    if hasattr(adata.X, 'device'):
        try:
            import rapids_singlecell as rsc
            rsc.get.anndata_to_CPU(adata)
        except ImportError:
            pass

    #verify target genes exist in object 
    genes_to_pull = [g for g in target_genes if g in adata.var_names]

    # pull metadata and dynamic branch columns 
    # Added a safe check for 't' (pseudotime) in case it hasn't been calculated yet
    keys_to_extract = ['milestones', 'APOE Genotype', 'Overall AD neuropathological Change', 'Brain Region', 'subtype'] + branch_columns + genes_to_pull
    if 't' in adata.obs.columns:
        keys_to_extract.append('t')

    df_genes = sc.get.obs_df(adata, keys=keys_to_extract)

    #filter apoe cleanly 
    df_genes = df_genes[df_genes['APOE Genotype'].isin(['3/3', '3/4', '4/4'])]
    if hasattr(df_genes['APOE Genotype'], 'cat'):
        df_genes['APOE Genotype'] = df_genes['APOE Genotype'].cat.remove_unused_categories()

    #melt dataframe to long format 
    branch_expression_df = df_genes.melt(
        id_vars=[c for c in df_genes.columns if c not in branch_columns],
        value_vars=branch_columns,
        var_name='Branch_ID',
        value_name='is_in_branch'
    )

    #keep only cells assigned to the branch 
    branch_expression_df = branch_expression_df[branch_expression_df['is_in_branch'] == True].copy()

    # drop boolean helper column 
    branch_expression_df.drop(columns=['is_in_branch'], inplace=True)

    #clean branch id formatting 
    branch_expression_df['Branch_ID'] = branch_expression_df['Branch_ID'].str.replace('path_', '')

    print(f"\nSuccess! Generated 'branch_expression_df' with shape: {branch_expression_df.shape}")
    
    # Return everything you need for the downstream plotting
    return branch_expression_df, all_branches, G


def prepare_trajectory_plotting_data(adata, branch_expression_df, selected_branches=None):
    if selected_branches is None:
        print("Error: selected_branches was not initialized")
        return None

    # Align selection with available data 
    # Ensure we only try to plot branches that actually exist in the dataframe
    existing_branches = branch_expression_df['Branch_ID'].unique()
    valid_selection = [b for b in selected_branches if b in existing_branches]
    
    # Identify missing branches to alert the user
    missing = set(selected_branches) - set(existing_branches)
    if missing:
        print(f"Warning: Branches {missing} not found in data. Skipping.")

    #Define Mapping & Filter Data 
    plot_mapping = {b: b for b in valid_selection}
    df_p_all = branch_expression_df[branch_expression_df['Branch_ID'].isin(valid_selection)].copy()

    #Config & Palettes 
    geno_map = {'3/3': 'E3', '3/4': 'E3/4', '4/4': 'E4'}
    geno_palette = {'E3': '#1f77b4', 'E3/4': '#ff7f0e', 'E4': '#d62728'}
    ad_map = {'Not AD': 'No AD', 'Not ADNC': 'No AD', 'Low': 'AD', 'Intermediate': 'AD', 'High': 'AD'}

    violin_palette = {
        'E3 No AD': geno_palette['E3'], 'E3 AD': geno_palette['E3'],
        'E3/4 AD': geno_palette['E3/4'], 'E4 AD': geno_palette['E4']
    }
    target_cats = ['E3 No AD', 'E3 AD', 'E3/4 AD', 'E4 AD']

    #Metadata Preparation
    def map_adnc_to_num(x):
        s = str(x).lower()
        if 'not' in s: return 0
        if 'low' in s: return 1
        if 'intermediate' in s or 'mid' in s: return 2
        if 'high' in s: return 3
        return np.nan

    meta = pd.DataFrame({
        'CPS': adata.obs.get('CPS', np.nan),
        'ADNC_Raw': adata.obs.get('Overall AD neuropathological Change', np.nan),
        'Genotype': adata.obs['APOE Genotype'].map(geno_map),
        'AD_Status': adata.obs['Overall AD neuropathological Change'].map(ad_map)
    }, index=adata.obs_names)

    meta['ADNC_Num'] = meta['ADNC_Raw'].apply(map_adnc_to_num)
    meta['Violin_Group'] = meta['Genotype'].astype(str) + " " + meta['AD_Status'].astype(str)
    
    df_p_all['Genotype'] = df_p_all['APOE Genotype'].map(geno_map)

    return meta, df_p_all, plot_mapping, geno_palette, violin_palette, target_cats


def draw_branch_composition(ax, df_pseudo, subtype_palette, branch_id, display_title, n_bins):
    """
    Calculates and plots the proportion (0-1) of each subtype across pseudotime bins.
    Identical binning logic to the provided gene expression code.
    """
    # Filter for the specific branch
    subset_branch = df_pseudo[df_pseudo['Branch_ID'] == branch_id].copy()

    if subset_branch.empty:
        ax.set_title(f"{display_title}\n(No cells)")
        ax.set_ylim(0, 1)
        return

    # Define pseudotime bins (Same logic as draw_branch_means)
    t_vals = subset_branch['t'].values
    bins = np.linspace(t_vals.min(), t_vals.max(), n_bins + 1)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])

    # Get the unique subtypes we want to track (from the palette)
    subtypes = list(subtype_palette.keys())

    # Pre-calculate proportions per bin
    # We create a dictionary to store the Y-values for each subtype
    plot_data = {s: [] for s in subtypes}

    for i in range(n_bins):
        # Total cells in this pseudotime bin
        mask = (subset_branch['t'] >= bins[i]) & (subset_branch['t'] < bins[i+1])
        bin_cells = subset_branch[mask]
        total_in_bin = len(bin_cells)

        for s in subtypes:
            if total_in_bin == 0:
                plot_data[s].append(np.nan)
            else:
                # Count occurrences of subtype in this bin
                count_s = len(bin_cells[bin_cells['subtype'] == s])
                plot_data[s].append(count_s / total_in_bin)

    # Plot lines for each subtype
    for s in subtypes:
        y_vals = np.array(plot_data[s])
        valid = ~np.isnan(y_vals)

        if valid.sum() > 1:
            ax.plot(bin_centers[valid], y_vals[valid],
                    color=subtype_palette[s], linewidth=4, alpha=0.9, label=s)

    ax.set_title(display_title, fontweight='bold', fontsize=14)
    ax.set_xlabel("Pseudotime")
    ax.set_ylabel("Proportion")
    ax.set_ylim(0, 1.05) # Proportion 0 to 1