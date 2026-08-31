import io
import numpy as np
import pandas as pd
import scanpy as sc
import gseapy as gp
import rapids_singlecell as rsc
import requests
import scFates as fps
import networkx as nx
import scipy.sparse
from scipy import stats
from scipy.stats import ks_2samp, mannwhitneyu, chi2_contingency
import itertools
import statsmodels.formula.api as smf
import decoupler as dc
import scikit_posthocs as sp
from statsmodels.stats.multitest import multipletests
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from typing import Optional, Dict


#--------------used in gene set enrichment analyses-------------------
def get_signed_enrichment_long(gene_dict, libraries, p_cutoff=0.05, top_n=5):
    """
    Expects gene_dict formatted as: { ('Subtype/Group', 'Up'/'Down'): ['gene1', 'gene2'] }
    """
    results = []
    for (subtype, direction), genes in gene_dict.items():
        if len(genes) < 5: continue
        
        enr = gp.enrichr(gene_list=genes, gene_sets=libraries, organism='homo sapiens').results
        enr = enr[enr['Adjusted P-value'] < p_cutoff].copy()
        if enr.empty: continue
        
        enr['Subtype'] = subtype
        sign = 1 if direction == 'Up' else -1
        enr['Signed_P'] = -np.log10(enr['Adjusted P-value'].replace(0, 1e-300)) * sign
        enr['Gene_Ratio'] = enr['Overlap'].apply(lambda x: float(x.split('/')[0])/float(x.split('/')[1]))
        results.append(enr)
            
    if not results: return None
    full_df = pd.concat(results)
    full_df['abs_P'] = full_df['Signed_P'].abs()
    full_df = (full_df.sort_values('abs_P', ascending=False)
               .drop_duplicates(subset=['Term', 'Subtype'])
               .drop(columns=['abs_P']))
    
    top_terms = full_df.sort_values('Adjusted P-value').groupby('Subtype').head(top_n)['Term']
    return full_df[full_df['Term'].isin(top_terms)]

#--------------------------------------------- used in workflow .py files ---------------------------------------------
def assign_ad_groups(adata):
    #Annotates AD_Status and Venn_Group without downsampling cells.
    
    # Map AD Neuropathological change
    ad_map = {'Not AD': 'No AD', 'Low': 'AD', 'Intermediate': 'AD', 'High': 'AD'}
    adata.obs['AD_Status'] = adata.obs['Overall AD neuropathological Change'].map(ad_map)

    # Assign study cohorts
    def group_logic(obs):
        genotype = str(obs['APOE Genotype'])
        ad = str(obs['AD_Status'])
        if '3/3' in genotype and ad == 'No AD': return 'E33_Ctl'
        if '3/3' in genotype and ad == 'AD': return 'E33_AD'
        if '3/4' in genotype and ad == 'AD': return 'E34_AD'
        if '4/4' in genotype and ad == 'AD': return 'E44_AD'
        return 'Ignore'

    adata.obs['Venn_Group'] = adata.obs.apply(group_logic, axis=1)

    return adata

#--------------------------------------------- used in Figure_1.ipynb ---------------------------------------------
def map_clusters_to_prater(cluster_markers_df, prater_excel_path):
    # Map local cluster markers to Prater paper clusters and return overlap pivot table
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

    ref_df['Cluster_Name'] = ref_df['Cluster'].map(lambda x: f"{x}: {paper_identity_map.get(x, 'Unknown')}")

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
    # Return percentage composition of subtypes within each group
    counts = pd.crosstab(df[group_col], df['subtype'])
    props = counts.div(counts.sum(axis=1), axis=0) * 100
    return props.reindex(columns=subtype_order).fillna(0)

def get_sets(df, lfc=0.25, p=0.05):
    # Return sets of up- and down-regulated genes based on thresholds
    up = set(df[(df['logfoldchanges'] > lfc) & (df['pvals_adj'] < p)]['names'])
    down = set(df[(df['logfoldchanges'] < -lfc) & (df['pvals_adj'] < p)]['names'])
    return up, down

def get_density(adata):
    # Compute UMAP embedding densities for AD status and genotype
    print("Calculating UMAP densities for Figure 2...")
    rsc.get.anndata_to_GPU(adata)
    rsc.tl.embedding_density(adata, basis='umap', groupby='Overall AD neuropathological Change')
    rsc.tl.embedding_density(adata, basis='umap', groupby='APOE Genotype')
    rsc.get.anndata_to_CPU(adata)

def prep_response_discrepancy_matrix(df_e3, df_e4, p_val=0.05, top_n=50, shared_diff_thresh=0.5, metabolism_filtering=False, kegg_modules=None, custom_genes=None):
    # Identify top discrepant genes between E3 and E4 AD responses and return an E3xE4 matrix
    if metabolism_filtering:
        if kegg_modules is None:
            raise ValueError("metabolism_filtering is True, but no kegg_modules list was provided!")
        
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
    # Merge dataframes on gene names
    merged = pd.merge(
        df_e3[['names', 'logfoldchanges', 'pvals_adj']], 
        df_e4[['names', 'logfoldchanges', 'pvals_adj']], 
        on='names', suffixes=('_E3', '_E4')
    )
    
    # Determine significance
    merged['sig_E3'] = merged['pvals_adj_E3'] < p_val
    merged['sig_E4'] = merged['pvals_adj_E4'] < p_val
    
    # Zero out non-significant LFCs for the difference math
    merged['lfc_plot_E3'] = np.where(merged['sig_E3'], merged['logfoldchanges_E3'], 0.0)
    merged['lfc_plot_E4'] = np.where(merged['sig_E4'], merged['logfoldchanges_E4'], 0.0)
    
    # Calculate Absolute Difference
    merged['abs_diff'] = abs(merged['lfc_plot_E3'] - merged['lfc_plot_E4'])
    
    # Apply the user's logic masks
    only_E3 = merged['sig_E3'] & ~merged['sig_E4']
    only_E4 = ~merged['sig_E3'] & merged['sig_E4']
    shared_sig = merged['sig_E3'] & merged['sig_E4'] & (merged['abs_diff'] > shared_diff_thresh)
    
    # Combine valid genes
    valid_mask = only_E3 | only_E4 | shared_sig
    filtered = merged[valid_mask].copy()
    
    # Drop Artifacts (LINC, AC, etc.)
    pattern = r'^(LINC|AC[0-9]+|AL[0-9]+|AF[0-9]+|AP[0-9]+|MT-)'
    filtered = filtered[~filtered['names'].str.contains(pattern, regex=True, na=False)].copy()
    
    if filtered.empty:
        return None

    # Extract Top N and sort them for plotting
    top_genes = filtered.nlargest(top_n, 'abs_diff').copy()
    
    # Then, sort them so the heatmap groups "E3 Only" -> "E4 Only" -> "Shared"
    def assign_category(row):
        if row['sig_E3'] and not row['sig_E4']: return 1
        if not row['sig_E3'] and row['sig_E4']: return 2
        return 3
        
    top_genes['category'] = top_genes.apply(assign_category, axis=1)
    top_genes = top_genes.sort_values(by=['category', 'abs_diff'], ascending=[True, False])
    
    # Format into a 2xN matrix
    matrix = top_genes.set_index('names')[['lfc_plot_E3', 'lfc_plot_E4']].T
    matrix.index = ['E3 AD Response', 'E4 AD Response']
    
    return matrix
    
        
#--------------------------------------------- used in figure_3.ipynb ---------------------------------------------
def identify_target_milestones(adata, destination_subtypes, threshold=0.2, only_leaf= False,milestone_key='milestones', subtype_key='subtype'):
    # Identify milestone nodes most representative of desired subtypes; returns dict of subtype->milestones
    ct = pd.crosstab(adata.obs[milestone_key], adata.obs[subtype_key], normalize='index')
    if only_leaf:
        graph = adata.uns['graph']
        adj = graph['B']
        degrees = np.array(adj.sum(axis=1)).flatten()
        leaf_milestones = [
            m for m, idx in graph['milestones'].items()
            if degrees[idx] == 1 and idx != graph.get('root', -1)
        ]
        ct = ct.loc[ct.index.isin(leaf_milestones)]

    target_state = {}
    for s in destination_subtypes:
        if s in ct.columns:
            matches = ct[ct[s] >= threshold][s].sort_values(ascending=False).index.tolist()
            target_state[s] = [int(float(m)) if str(m).replace('.0','').isdigit() else m for m in matches]
        else:
            print(f"Warning: {s} not found in {subtype_key}")
    print(f"Nodes in target subtypes: {target_state}")
    return target_state


def generate_branch_expression(adata, root_nodes=None, target_states=None, target_genes=None):
    # Create branch assignment DataFrame and graph for plotting; returns (branch_expression_df, all_branches, G)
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

    adj_matrix = adata.uns['graph']['B']

    if hasattr(adj_matrix, "toarray"):
        adj_matrix = adj_matrix.toarray()
    elif hasattr(adj_matrix, "todense"):
        adj_matrix = np.array(adj_matrix.todense())

    G = nx.from_numpy_array(adj_matrix)

    all_branches = {}
    for state_name, terminals in target_states.items():
        state_nodes = set()
        for leaf in terminals:
            best_path = []
            min_length = float('inf')
            for root in root_nodes:
                if nx.has_path(G, source=root, target=leaf):
                    current_path = nx.shortest_path(G, source=root, target=leaf)
                    if len(current_path) < min_length:
                        min_length = len(current_path)
                        best_path = current_path

            if not best_path:
                print(f"Warning: No path found to terminal node {leaf} from any root.")

            state_nodes.update([str(node) for node in best_path])

        all_branches[state_name] = list(state_nodes)

    print(f"Generated {len(all_branches)} biological branches")
    for name, nodes in all_branches.items():
        print(f"{name}: {nodes}")

    adata.obs['milestones'] = adata.obs['milestones'].astype(str)

    branch_columns = []
    for branch_name, branch_nodes in all_branches.items():
        col_name = f'path_{branch_name}'
        adata.obs[col_name] = adata.obs['milestones'].isin(branch_nodes)
        branch_columns.append(col_name)

    if hasattr(adata.X, 'device'):
        try:
            import rapids_singlecell as rsc
            rsc.get.anndata_to_CPU(adata)
        except ImportError:
            pass

    genes_to_pull = [g for g in target_genes if g in adata.var_names]

    keys_to_extract = ['milestones', 'APOE Genotype', 'Overall AD neuropathological Change', 'Brain Region', 'subtype','Venn_Group', 'Ferroptosis_Score','Donor ID'] + branch_columns + genes_to_pull
    if 't' in adata.obs.columns:
        keys_to_extract.append('t')

    df_genes = sc.get.obs_df(adata, keys=keys_to_extract)

    df_genes = df_genes[df_genes['APOE Genotype'].isin(['3/3', '3/4', '4/4'])]
    if hasattr(df_genes['APOE Genotype'], 'cat'):
        df_genes['APOE Genotype'] = df_genes['APOE Genotype'].cat.remove_unused_categories()

    branch_expression_df = df_genes.melt(
        id_vars=[c for c in df_genes.columns if c not in branch_columns],
        value_vars=branch_columns,
        var_name='Branch_ID',
        value_name='is_in_branch'
    )

    branch_expression_df = branch_expression_df[branch_expression_df['is_in_branch'] == True].copy()
    branch_expression_df.drop(columns=['is_in_branch'], inplace=True)
    branch_expression_df['Branch_ID'] = branch_expression_df['Branch_ID'].str.replace('path_', '')

    print(f"\nSuccess! Generated 'branch_expression_df' with shape: {branch_expression_df.shape}")
    return branch_expression_df, all_branches, G

#--------------------------------------------- used in figure_4 .ipynb ---------------------------------------------

def pseudobulk_cpm(data, donor_col, group):
    # Create pseudobulk CPM from cell-level UMIs and log-transform
    pdata = dc.pp.pseudobulk(
        data,
        sample_col=donor_col,
        groups_col=group,
        layer='UMIs',
        mode='sum'
    )
    sc.pp.normalize_total(pdata, target_sum=1e6)
    sc.pp.log1p(pdata)
    return pdata


def prepare_data_multiple(pdata, genes):
    # Extract expression for multiple genes into a dataframe; warns if gene missing
    plot_df = pdata.obs.copy()
    for gene in genes:
        if gene in pdata.var_names:
            gene_idx = pdata.var_names.get_loc(gene)
            if scipy.sparse.issparse(pdata.X):
                plot_df[gene] = pdata.X[:, gene_idx].toarray().flatten()
            else:
                plot_df[gene] = pdata.X[:, gene_idx].flatten()
        else:
            print(f"Warning: {gene} not found in object.")
    return plot_df


def test_e3_vs_e4_subtypes(plot_df, gene_col, group_col='Venn_Group', stratify_col='subtype', min_n=3):
    # Compare expression between E33_AD and E44_AD per subtype; returns results dataframe
    results = []
    g1, g2 = 'E33_AD', 'E44_AD'

    for subtype, sub_df in plot_df.groupby(stratify_col):
        counts = sub_df[group_col].value_counts()
        if counts.get(g1, 0) < min_n or counts.get(g2, 0) < min_n:
            continue

        v1 = sub_df.loc[sub_df[group_col] == g1, gene_col].values
        v2 = sub_df.loc[sub_df[group_col] == g2, gene_col].values

        stat, p_val = stats.mannwhitneyu(v1, v2, alternative='two-sided')
        logfc = np.mean(v2) - np.mean(v1)

        results.append({
            'Gene': gene_col,
            'Subtype': subtype,
            'N_E33': len(v1),
            'N_E44': len(v2),
            'LogFC': logfc,
            'p_value': p_val
        })

    results_df = pd.DataFrame(results)
    if len(results_df) > 0:
        results_df['p_value_fdr'] = multipletests(results_df['p_value'], method='fdr_bh')[1]

    return results_df


def cramers_v(chi2, contingency_table):
    # Compute Cramér's V from chi2 and contingency table
    n = contingency_table.sum().sum()
    r, k = contingency_table.shape
    return np.sqrt(chi2 / (n * (min(r, k) - 1)))


def check_confound_cell_level(adata, group_col, confound_col):
    # Assess association at cell level and return Cramér's V
    table = pd.crosstab(adata.obs[group_col], adata.obs[confound_col])
    chi2, p, dof, expected = chi2_contingency(table)
    v = cramers_v(chi2, table)
    print(f"\n--- Cell-level: {confound_col} vs {group_col} ---")
    print(f"Cramér's V = {v:.3f} (Values <0.1 are negligible, >0.5 are large)")
    return v


def check_confound_donor_level(adata, donor_col, group_col, confound_col):
    # Assess association at donor level and return Cramér's V
    donor_conf = adata.obs.groupby([donor_col, confound_col]).size().unstack(fill_value=0)
    donor_dominant = donor_conf.div(donor_conf.sum(axis=1), axis=0).idxmax(axis=1)
    donor_group = adata.obs.groupby(donor_col)[group_col].first()

    table = pd.crosstab(donor_group, donor_dominant)
    chi2, p, dof, expected = chi2_contingency(table)
    v = cramers_v(chi2, table)

    print(f"\n--- Donor-level: {confound_col} vs {group_col} ---")
    print(f"Cramér's V = {v:.3f} (Values <0.1 are negligible, >0.5 are large)")
    return v


def test_subtype_proportions(
    data,
    group1='E33_AD',
    group2='E44_AD',
    subtypes=None,
    donor_col='Donor ID',
    subtype_col='Branch_ID',
    group_col='Venn_Group',
    min_donors=3,
    verbose=True
):
    #tests for differences in subtype proportions between two groups using Mann-Whitney U test and FDR correction; returns results dataframe
    #Extract metadata if AnnData was passed
    obs = data.obs if hasattr(data, 'obs') else data
    clean_obs = obs.dropna(subset=[donor_col, subtype_col, group_col]).copy()

    #Calculate percentage of each subtype per donor
    props_df = pd.crosstab(
        clean_obs[donor_col],
        clean_obs[subtype_col],
        normalize='index'
    ) * 100

    # Map group back to each donor
    donor_to_group = clean_obs.groupby(donor_col, observed=False)[group_col].first()
    props_df[group_col] = props_df.index.map(donor_to_group)

    # Filter for target groups
    props_filtered = props_df[props_df[group_col].isin([group1, group2])].copy()

    # Determine which subtypes to test
    all_subtypes = [col for col in props_df.columns if col != group_col]
    if subtypes is None:
        subtypes_to_test = all_subtypes
    elif isinstance(subtypes, str):
        subtypes_to_test = [subtypes]
    else:
        subtypes_to_test = [s for s in subtypes if s in all_subtypes]

    #Statistical Testing (Mann-Whitney U per subtype)
    results = []
    for st in subtypes_to_test:
        if st not in props_filtered.columns:
            continue

        v1 = props_filtered.loc[props_filtered[group_col] == group1, st].values
        v2 = props_filtered.loc[props_filtered[group_col] == group2, st].values

        if len(v1) < min_donors or len(v2) < min_donors:
            continue

        _, p_val = stats.mannwhitneyu(v1, v2, alternative='two-sided')

        results.append({
            'Subtype': st,
            f'N_{group1}': len(v1),
            f'N_{group2}': len(v2),
            f'Mean_%_{group1}': np.mean(v1),
            f'Mean_%_{group2}': np.mean(v2),
            f'Median_%_{group1}': np.median(v1),
            f'Median_%_{group2}': np.median(v2),
            f'Diff ({group2} - {group1})': np.mean(v2) - np.mean(v1),
            'p_value': p_val
        })

    results_df = pd.DataFrame(results)

    #Apply FDR correction (if more than 1 test was performed)
    if len(results_df) > 0:
        if len(results_df) > 1:
            results_df['p_value_fdr'] = multipletests(results_df['p_value'], method='fdr_bh')[1]
        else:
            results_df['p_value_fdr'] = results_df['p_value']

        results_df = results_df.sort_values(by='p_value').reset_index(drop=True)

    if verbose and len(results_df) > 0:
        print(f"\n=== COMPOSITIONAL ANALYSIS: {group1} vs {group2} ===")
        print(results_df.round(4).to_string(index=False))

    return results_df




def KS_MW_test_iterative(
    df, 
    branch_col='Branch_ID',
    group_col='Venn_Group', 
    donor_col='Donor ID', 
    time_col='t',
    agg_func='median',
    min_cells_per_donor=3,
    min_donors=3
):

    #Computes pairwise p-values (KS and Mann-Whitney U, two-tailed) across all branches and all subtype pairs with pseudoreplication removed.
    
    # Clean NaNs
    clean_df = df.dropna(subset=[branch_col, donor_col, group_col, time_col])
    
    branches = sorted(clean_df[branch_col].unique())
    all_groups = sorted(clean_df[group_col].unique())
    tests = ['KS', 'MWU']
    
    # 4D NumPy Tensor: (2 tests, N_branches, N_groups, N_groups)
    n_tests = len(tests)
    n_branches = len(branches)
    n_groups = len(all_groups)
    tensor_4d = np.full((n_tests, n_branches, n_groups, n_groups), np.nan)
    
    ks_dict = {}
    mwu_dict = {}
    tidy_rows = []
    
    print(f"Processing {len(branches)} branches across {len(all_groups)} subtypes...\n")
    
    for b_idx, branch in enumerate(branches):
        branch_df = clean_df[clean_df[branch_col] == branch]
        
        # 1. Aggregate at donor level for this branch
        donor_summary = (
            branch_df.groupby([donor_col, group_col], observed=False)[time_col]
            .agg(donor_pseudotime=agg_func, cell_count='count')
            .reset_index()
        )
        donor_summary = donor_summary[donor_summary['cell_count'] >= min_cells_per_donor]
        
        # Groups that actually have data on this branch
        available_groups = donor_summary[group_col].unique()
        group_values = {
            g: donor_summary[donor_summary[group_col] == g]['donor_pseudotime'].values
            for g in available_groups
        }
        
        # Initialize 2D matrices for this branch
        ks_mat = pd.DataFrame(np.nan, index=all_groups, columns=all_groups)
        mwu_mat = pd.DataFrame(np.nan, index=all_groups, columns=all_groups)
        
        # 2. Pairwise subtype comparisons
        for g1_idx, g1 in enumerate(all_groups):
            for g2_idx, g2 in enumerate(all_groups):
                # Diagonal (same group)
                if g1 == g2:
                    if g1 in group_values and len(group_values[g1]) >= min_donors:
                        ks_mat.loc[g1, g2] = 1.0
                        mwu_mat.loc[g1, g2] = 1.0
                        tensor_4d[0, b_idx, g1_idx, g2_idx] = 1.0
                        tensor_4d[1, b_idx, g1_idx, g2_idx] = 1.0
                    continue
                
                # Check if both groups exist and meet donor threshold
                if g1 in group_values and g2 in group_values:
                    t_g1 = group_values[g1]
                    t_g2 = group_values[g2]
                    
                    if len(t_g1) >= min_donors and len(t_g2) >= min_donors:
                        # KS Test (two-tailed)
                        _, ks_p = ks_2samp(t_g1, t_g2)
                        ks_mat.loc[g1, g2] = ks_p
                        tensor_4d[0, b_idx, g1_idx, g2_idx] = ks_p
                        
                        # Mann-Whitney U Test (two-tailed)
                        _, mwu_p = mannwhitneyu(t_g1, t_g2, alternative='two-sided')
                        mwu_mat.loc[g1, g2] = mwu_p
                        tensor_4d[1, b_idx, g1_idx, g2_idx] = mwu_p
                        
                        # Save to tidy table (only upper triangle to prevent redundant rows)
                        if g1 < g2:
                            tidy_rows.append({
                                'Branch': branch,
                                'Group1': g1,
                                'Group2': g2,
                                'N_Donors_G1': len(t_g1),
                                'N_Donors_G2': len(t_g2),
                                'KS_pval': ks_p,
                                'MWU_pval': mwu_p
                            })
                            
        ks_dict[branch] = ks_mat
        mwu_dict[branch] = mwu_mat
        
    return {
        'KS': ks_dict,
        'MWU': mwu_dict,
        'tidy_df': pd.DataFrame(tidy_rows),
        'array_4d': tensor_4d,
        'metadata': {
            'tests': tests,
            'branches': branches,
            'groups': all_groups
        }
    }



def compare_trajectory_endpoints_and_slopes(
    df,
    ref_branch='DYS1',
    comp_branches=['DAM', 'LDAM'],
    score_col='Ferroptosis_Score',
    branch_col='Branch_ID',
    donor_col='Donor ID',
    time_col='t',
    late_threshold=0.75,
    min_cells_per_donor=3,
    mwu_alternative='two-sided'
):
    #Compares terminal endpoints and slopes of pseudotime trajectories between a reference branch and one or more comparison branches.
    if isinstance(comp_branches, str):
        comp_branches = [comp_branches]
        
    all_branches = [ref_branch] + [b for b in comp_branches if b != ref_branch]
    
    #Filter and normalize progression
    subset_df = df[df[branch_col].isin(all_branches)].dropna(
        subset=[donor_col, branch_col, score_col, time_col]
    ).copy()
    
    #Create clean temporary column names for formula modeling
    subset_df['_donor_id'] = subset_df[donor_col].astype(str)
    subset_df['_branch'] = subset_df[branch_col].astype(str)
    subset_df['_score'] = subset_df[score_col].astype(float)
    subset_df['_progression'] = subset_df.groupby('_branch', observed=False)[time_col].transform(
        lambda x: (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else 0.0
    )
    
    #Terminal Endpoint Table (Donor-Level Medians)
    late_df = subset_df[subset_df['_progression'] >= late_threshold]
    donor_late = (
        late_df.groupby(['_donor_id', '_branch'], observed=False)['_score']
        .agg(median_score='median', cell_count='count')
        .query(f'cell_count >= {min_cells_per_donor}')
        .reset_index()
    )
    
    ref_late = donor_late[donor_late['_branch'] == ref_branch]['median_score'].values
    
    terminal_rows = []
    for comp in comp_branches:
        comp_late = donor_late[donor_late['_branch'] == comp]['median_score'].values
        
        if len(ref_late) >= 3 and len(comp_late) >= 3:
            p_val = mannwhitneyu(ref_late, comp_late, alternative=mwu_alternative).pvalue
        else:
            p_val = np.nan
            
        terminal_rows.append({
            'Comparison': f"{ref_branch} vs {comp}",
            f'N_Donors_{ref_branch}': len(ref_late),
            f'N_Donors_{comp}': len(comp_late),
            f'Median_{ref_branch}': np.median(ref_late) if len(ref_late) > 0 else np.nan,
            f'Median_{comp}': np.median(comp_late) if len(comp_late) > 0 else np.nan,
            f'Diff ({ref_branch} - {comp})': (np.median(ref_late) - np.median(comp_late)) if len(ref_late) > 0 and len(comp_late) > 0 else np.nan,
            'MWU_pvalue': p_val
        })
    table_terminal = pd.DataFrame(terminal_rows)
    
    #Slope Comparison Table (Linear Mixed Model)
    formula = f"_score ~ _progression * C(_branch, Treatment('{ref_branch}'))"
    model = smf.mixedlm(formula, data=subset_df, groups=subset_df["_donor_id"]).fit()
    
    base_slope = model.params.get('_progression', np.nan)
    base_se = model.bse.get('_progression', np.nan)
    
    slope_rows = [{
        'Branch': f"{ref_branch} (Baseline)",
        'Estimated_Slope': base_slope,
        f'Slope_Diff_vs_{ref_branch}': 0.0,
        'Std_Err': base_se,
        'p_value_diff': np.nan
    }]
    
    for comp in comp_branches:
        term = f"_progression:C(_branch, Treatment('{ref_branch}'))[T.{comp}]"
        diff_slope = model.params.get(term, np.nan)
        se = model.bse.get(term, np.nan)
        p_val = model.pvalues.get(term, np.nan)
        
        slope_rows.append({
            'Branch': comp,
            'Estimated_Slope': base_slope + diff_slope if not np.isnan(base_slope) and not np.isnan(diff_slope) else np.nan,
            f'Slope_Diff_vs_{ref_branch}': diff_slope,
            'Std_Err': se,
            'p_value_diff': p_val
        })
    table_slopes = pd.DataFrame(slope_rows)
    
    return table_terminal, table_slopes

def export_supplementary_excel(
    output_path: str = "Supplementary_Data_Tables.xlsx",
    df_global_genes: Optional[pd.DataFrame] = None,
    df_subtype_genes: Optional[pd.DataFrame] = None,
    df_proportions: Optional[pd.DataFrame] = None,
    df_pseudotime_dist: Optional[pd.DataFrame] = None,
    df_terminal_endpoints: Optional[pd.DataFrame] = None,
    df_slopes: Optional[pd.DataFrame] = None,
    df_confounders: Optional[pd.DataFrame] = None,
    custom_sheets: Optional[Dict[str, pd.DataFrame]] = None
):
    
    #Exports statistical results into a styled, multi-page Excel workbook with an automated Table of Contents.
    
    #Map tables and default descriptions
    candidate_sheets = [
        ('Table_S1_Confounders', df_confounders, 'Confounder Analysis', "Cramer's V association tests for Sex and Brain Region with AD/Genotype."),
        ('Table_S2_Global_DEG', df_global_genes, 'Global Gene Expression', 'Donor-level pseudobulk Mann-Whitney U test comparisons between E33_AD and E44_AD.'),
        ('Table_S3_Subtype_DEG', df_subtype_genes, 'Subtype Gene Expression', 'Pseudobulk expression comparisons between E33_AD and E44_AD within each annotated subtype.'),
        ('Table_S4_Subtype_Props', df_proportions, 'Subtype Proportions', 'Donor-level compositional differences in subtype percentages between E33_AD and E44_AD.'),
        ('Table_S5_Pseudotime_Dist', df_pseudotime_dist, 'Pseudotime Distributions', 'Pairwise Kolmogorov-Smirnov and Mann-Whitney U tests across branches and genotype groups.'),
        ('Table_S6_Trajectory_Endpoints', df_terminal_endpoints, 'Trajectory Endpoints', 'Comparison of late-stage score distributions between reference branch and comparison branches.'),
        ('Table_S7_Trajectory_Slopes', df_slopes, 'Trajectory Slopes (LMM)', 'Linear mixed-effects model fixed interaction terms comparing progression slopes against baseline.')
    ]

    # Collect valid sheets
    sheets_to_write = {}
    toc_rows = [{
        'Sheet Name': 'README_TOC',
        'Table Title': 'Table of Contents',
        'Description': 'Overview and index of all supplementary data tables in this workbook.'
    }]

    for sheet_name, df, title, desc in candidate_sheets:
        if df is not None and not df.empty:
            sheets_to_write[sheet_name[:31]] = df
            toc_rows.append({
                'Sheet Name': sheet_name[:31],
                'Table Title': title,
                'Description': desc
            })

    if custom_sheets:
        for sheet_name, df in custom_sheets.items():
            if df is not None and not df.empty:
                safe_name = sheet_name[:31]
                sheets_to_write[safe_name] = df
                toc_rows.append({
                    'Sheet Name': safe_name,
                    'Table Title': sheet_name,
                    'Description': 'Custom statistical analysis output.'
                })

    if not sheets_to_write:
        print("No valid DataFrames provided to export.")
        return

    # Table of Contents as the first sheet
    sheets_to_write = {'README_TOC': pd.DataFrame(toc_rows), **sheets_to_write}

    # Write raw data to Excel
    print(f"Writing {len(sheets_to_write)} sheets to '{output_path}'...")
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        for name, df in sheets_to_write.items():
            df.to_excel(writer, sheet_name=name, index=False)

    wb = openpyxl.load_workbook(output_path)

    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")  # Navy Blue
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    data_font = Font(name="Calibri", size=10)
    thin_border = Border(
        left=Side(style='thin', color='D9D9D9'),
        right=Side(style='thin', color='D9D9D9'),
        top=Side(style='thin', color='D9D9D9'),
        bottom=Side(style='thin', color='D9D9D9')
    )

    for ws in wb.worksheets:
        ws.views.sheetView[0].showGridLines = True
        ws.freeze_panes = "A2"  # Freeze top header

        # Style header row
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

        # Style data cells and auto-adjust column width
        for col in ws.columns:
            max_len = 0
            col_letter = col[0].column_letter
            for cell in col:
                cell.border = thin_border
                if cell.row > 1:
                    cell.font = data_font
                    # Numeric and p-value formatting
                    if isinstance(cell.value, (int, float)):
                        cell.alignment = Alignment(horizontal="right", vertical="center")
                        if isinstance(cell.value, float) and abs(cell.value) < 0.001 and cell.value != 0:
                            cell.number_format = '0.00E+00'
                        elif isinstance(cell.value, float):
                            cell.number_format = '0.0000'
                    else:
                        cell.alignment = Alignment(horizontal="left", vertical="center")

                val_str = str(cell.value or '')
                max_len = max(max_len, len(val_str))

            ws.column_dimensions[col_letter].width = max(max_len + 4, 12)

    wb.save(output_path)
    print(f"Successfully generated formatted Excel file: '{output_path}'\n")