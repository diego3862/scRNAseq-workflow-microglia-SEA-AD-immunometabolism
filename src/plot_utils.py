# Add to src/plot_utils.py
import matplotlib.pyplot as plt
import scanpy as sc
import seaborn as sns
import os
import numpy as np
import pandas as pd
import textwrap
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy.cluster.hierarchy import linkage, leaves_list
import matplotlib.patches as patches
from matplotlib_venn import venn2
import scipy.sparse as sp
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import matplotlib.patches as patches

#--------------------------------------------- used in all notebook .ipynb files --------------------------------------------- 
def set_paper_theme(font_size=10):
    sc.settings.set_figure_params(dpi=200, frameon=False, facecolor='white', fontsize=font_size)
    # Global Font Sizes
    F_TITLE, F_LABEL, F_TICK, F_ANNOTATION = 20, 16, 14, 12
    
    plt.rcParams.update({
        'font.size': F_LABEL,
        'axes.titlesize': F_TITLE,
        'axes.titleweight': 'bold',
        'axes.labelsize': F_LABEL,
        'axes.linewidth': 2,
        'xtick.labelsize': F_TICK,
        'ytick.labelsize': F_TICK,
        'legend.title_fontsize': F_LABEL,
        'legend.fontsize': F_TICK,
        'figure.titlesize': F_TITLE,
        'figure.titleweight': 'bold',
        'svg.fonttype': 'none' # Crucial for editing in Illustrator/Inkscape
    })
    sns.set_context("talk", font_scale=1.0)
    sns.set_style("ticks")
    subtypes = ['HOM1','HOM2','HOM3','DYS1','DYS2','DAM','LDAM', 'PROL','macrophage','lymphocyte']
    colours = ['#008000',"#033F03","#8BF28B",'#0000FF',"#7272A7", '#FF0000','#FFA500',"#EE2AA9",'#a9a9a9',"#484848"]
    custom_palette = dict(zip(subtypes, colours))
    return custom_palette


def finalize_panel(filename, fig=None, save=True, output_dir="../results/figures/"):
    if fig is None:
        fig = plt.gcf()

    if save:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, f"{filename}.svg")
        plt.savefig(path, format='svg', bbox_inches='tight', transparent=True)
        plt.close()
        print(f"Exported: {path}")
    else:
        plt.show()

#--------------------------------------------- used in Figure_1.ipynb ---------------------------------------------

def annotate_bars(ax, min_pct=2.0, font_size=12):
    """
    Overlays percentage labels on stacked bars.
    min_pct: Only show labels for segments larger than this (prevents clutter)
    """
    for c in ax.containers:
        # Get the height of each segment in the stack
        labels = [f'{v.get_height():.1f}%' if v.get_height() > min_pct else '' for v in c]
        
        # Place the labels in the center of each segment
        ax.bar_label(c, labels=labels, label_type='center', 
                     fontsize=font_size, color='white', fontweight='bold')

def plot_volcano_panel(df, ax, title, n_top=15, highlight_genes=None):
    """Volcano plot with corner labels."""
    df = df.copy()
    if 'nlog10_p' not in df.columns:
        import numpy as np
        # We replace 0 with a tiny number to avoid infinity errors
        df['nlog10_p'] = -np.log10(df['pvals_adj'].replace(0, 1e-300))
    ax.set_xlim(-9.5, 9.5)
    ax.set_ylim(-10, 350)
    ax.scatter(df['logfoldchanges'], df['nlog10_p'], color='lightgrey', alpha=0.3, s=15)

    
    # Significance Masks
    mask_up = (df['pvals_adj'] < 0.05) & (df['logfoldchanges'] > 0.25)
    mask_down = (df['pvals_adj'] < 0.05) & (df['logfoldchanges'] < -0.25)
    ax.scatter(df[mask_up]['logfoldchanges'], df[mask_up]['nlog10_p'], color='#d6154c', s=35)
    ax.scatter(df[mask_down]['logfoldchanges'], df[mask_down]['nlog10_p'], color='#15afd6', s=35)

    # If highlight_genes is provided, we only annotate those
    sig_df = df[df['pvals_adj'] < 0.05].copy()
    
    sig_df = sig_df[~sig_df['names'].str.contains(r'^(LINC|AC[0-9]+|AL[0-9]+|AF[0-9]+|AP[0-9]+)', regex=True, na=False)]#

    if highlight_genes is not None:
        sig_df = sig_df[sig_df['names'].isin(highlight_genes)]
    
    top_up = sig_df[sig_df['logfoldchanges'] > 0].sort_values('logfoldchanges', ascending=False).head(n_top)
    top_down = sig_df[sig_df['logfoldchanges'] < 0].sort_values('logfoldchanges', ascending=True).head(n_top)

    def _annotate_list(gene_df, side):
        y_coords = np.linspace(320, 50, len(gene_df)) if len(gene_df) > 1 else [320]
        for i, (idx, row) in enumerate(gene_df.iterrows()):
            x, y, name = row['logfoldchanges'], row['nlog10_p'], row['names']
            tx, ha, col = (5.0, 'left', '#d6154c') if side == 'up' else (-5.5, 'right', '#15afd6')
            ax.annotate(name, xy=(x, y), xytext=(tx, y_coords[i]), ha=ha, va='center',
                        fontsize=12, fontweight='bold', color=col,
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.5))

    _annotate_list(top_up, 'up')
    _annotate_list(top_down, 'down')
    ax.set_title(title)
    ax.axvline(0, color='black', lw=1, alpha=0.2)

def plot_enrichment_barchart_grid(df, subtypes, title,width=10, row_height=2, max_no=5):
    """
    Creates a grid of bar charts: Rows = Subtypes, Cols = (Up, Down).
    """
    n_rows = len(subtypes)
    fig, axes = plt.subplots(nrows=n_rows, ncols=2, figsize=(width, row_height * n_rows), constrained_layout=True)
    fig.suptitle(title, fontsize=20, fontweight='bold')

    for i, subtype in enumerate(subtypes):
        ax_up = axes[i, 0]
        ax_dn = axes[i, 1]
        
        # Subset data for this specific microglial state
        df_sub = df[df['Subtype'] == subtype].copy()
        
        # Up-regulated (Signed_P > 0)
        df_up = df_sub[df_sub['Signed_P'] > 0].sort_values('Signed_P', ascending=False).head(max_no)
        # Down-regulated (Signed_P < 0)
        df_dn = df_sub[df_sub['Signed_P'] < 0].sort_values('Signed_P', ascending=True).head(max_no)
        df_dn['abs_P'] = df_dn['Signed_P'].abs() # Use absolute value for bar length

        #Helper to format long pathway names
        def clean_terms(terms):
            return [textwrap.fill(str(t), width=30) for t in terms]

        #Plot Left Column (UP)
        if not df_up.empty:
            sns.barplot(data=df_up, y='Term', x='Signed_P', ax=ax_up, color='#d6154c')
            ax_up.set_yticklabels(clean_terms(df_up['Term']), fontsize=12)
        else:
            ax_up.text(0.5, 0.5, "No significant terms", ha='center', va='center', color='gray')
            ax_up.set_yticks([])

        #Plot Right Column (DOWN)
        if not df_dn.empty:
            sns.barplot(data=df_dn, y='Term', x='abs_P', ax=ax_dn, color='#15afd6')
            
            ax_dn.set_yticks(range(len(df_dn)))
            ax_dn.set_yticklabels(clean_terms(df_dn['Term']), fontsize=12)
        else:
            ax_dn.text(0.5, 0.5, "No sig. terms", ha='center', va='center', color='gray')
            ax_dn.set_yticks([])

        #Formatting per row
        for ax in [ax_up, ax_dn]:
            ax.set_ylabel('')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            # Only show X-axis labels on the bottom row
            if i == n_rows - 1:
                ax.set_xlabel('-log10(Adj. P)', fontweight='bold')
            else:
                ax.set_xlabel('')
        
        ax_up.set_ylabel(subtype, fontweight='bold', fontsize=16, labelpad=20)

    #Set Column Titles
    axes[0, 0].set_title('Up-regulated', fontsize=16, fontweight='bold', color='#d6154c')
    axes[0, 1].set_title('Down-regulated', fontsize=16, fontweight='bold', color='#15afd6')

    return fig

#--------------------------------------------- used in Figure_2.ipynb ---------------------------------------------

def add_density_colorbar(fig, cmap_name, label='Density'):
    """Helper to standardize the density colorbars"""
    cbar_ax = fig.add_axes([0.92, 0.25, 0.015, 0.5])
    sm = ScalarMappable(cmap=cmap_name, norm=Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_ticks([0, 0.5, 1])
    cbar.set_label(label, fontweight='bold')
    # Adjust layout to make room for colorbar
    fig.subplots_adjust(right=0.85)

def plot_regulon_spider(plot_df, title, ax):
    """Plots a polar radar chart for TF regulon LFC."""
    labels = plot_df.index.tolist()
    num_vars = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]

    # Background fills
    v_min, v_max = plot_df.min().min() - 0.5, plot_df.max().max() + 0.5
    ax.fill_between(angles, v_min, 0, color='grey', alpha=0.1)
    ax.fill_between(angles, 0, v_max, color='skyblue', alpha=0.1)
    
    for col in plot_df.columns:
        values = plot_df[col].tolist()
        values += values[:1]
        ax.plot(angles, values, label=col, linewidth=2)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_title(title, pad=30)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2)


def plot_discrepancy_heatmap(matrix, title):
    """
    Plots a 2xN heatmap of Discrepant DE responses.
    """
    if matrix is None or matrix.empty:
        print("No genes met the criteria to plot.")
        return None
        
    # Dynamic width based on how many genes we plot
    fig, ax = plt.subplots(figsize=(max(12, matrix.shape[1] * 0.4), 3))
    
    # Ensure zero is perfectly white by setting symmetric limits
    vmax = abs(matrix.values).max()
    
    sns.heatmap(
        matrix, 
        cmap='RdBu_r', 
        center=0, 
        vmin=-vmax, 
        vmax=vmax,
        linewidths=1.5,      # Creates clear separation between blocks
        linecolor='white', 
        ax=ax,
        cbar_kws={'label': 'Log2 Fold Change\n(Non-sig = 0)', 'shrink': 0.8}
    )
    
    ax.set_title(title, pad=20, fontweight='bold', fontsize=18)
    ax.set_xlabel('')
    ax.set_ylabel('')
    return fig
    
    

#--------------------------------------------- used in Figure_4.ipynb ---------------------------------------------

    
def plot_branch_umaps(adata, all_branches, G):
    """
    Calculates exact UMAP coordinates for nodes and plots individual branch UMAPs 
    with network overlays.
    """
    # 1. Calculate exact UMAP coordinates for your nodes
    if 'X_R' in adata.obsm:
        R = adata.obsm['X_R']
    else:
        R = adata.uns['graph']['R']

    if sp.issparse(R) or hasattr(R, "toarray"):
        R = R.toarray()

    # Weighted average of cell positions to find node centers
    R_sum = R.sum(axis=0, keepdims=True)
    R_sum[R_sum == 0] = 1e-9
    node_umap_coords = (R / R_sum).T @ adata.obsm['X_umap']

    # Setup the subplots
    num_branches = len(all_branches)
    fig, axes = plt.subplots(1, num_branches, figsize=(2 * num_branches, 2))
    
    # Handle single subplot case
    if num_branches == 1:
        axes = [axes]

    # Plot each branch individually
    for ax, (branch_name, branch_nodes) in zip(axes, all_branches.items()):
        col = f'path_{branch_name}'

        # Plot the cells (Red for branch, faint grey for rest)
        sc.pl.umap(adata,
                   color=col,
                   palette={'True': '#e63946', 'False': '#f1faee'},
                   size=3,
                   ax=ax,
                   legend_loc='none',
                   show=False,
                   frameon=False)

        # Convert node strings back to integers for coordinate mapping
        branch_nodes_int = [int(n) for n in branch_nodes]

        # Draw ONLY the edges that belong to this specific branch
        for u, v in G.edges():
            if u in branch_nodes_int and v in branch_nodes_int:
                ax.plot([node_umap_coords[u, 0], node_umap_coords[v, 0]],
                        [node_umap_coords[u, 1], node_umap_coords[v, 1]],
                        color='black', linewidth=2, zorder=3)

        # Overlay the specific nodes for this branch as black dots
        for node in branch_nodes_int:
            ax.scatter(node_umap_coords[node, 0], node_umap_coords[node, 1],
                       color='black', s=30, zorder=4)

        # Clean up title
        ax.set_title(f'{branch_name}')

    plt.tight_layout()
    return fig

def draw_overall_violin(ax, df_gene, gene_name, target_cats,violin_palette):
    """Independent Scaling"""
    df_v = df_gene[df_gene['Violin_Group'].isin(target_cats)].copy()
    df_v['Violin_Group'] = pd.Categorical(df_v['Violin_Group'], categories=target_cats)

    sns.violinplot(data=df_v, x='Violin_Group', y='Expression', ax=ax, hue='Violin_Group',
                   legend=False, inner=None, palette=violin_palette, alpha=0.2, cut=0)

    for j, cat in enumerate(target_cats):
        subset = df_v[df_v['Violin_Group'] == cat]['Expression']
        if not subset.empty:
            ax.scatter(j, subset.mean(), marker='o', color='white', s=60, edgecolors='black', zorder=5)
            pct = (len(subset[subset > 0])/len(subset))*100
            ax.text(j, 0.95, f"{pct:.0f}%", ha='center', va='top', fontsize=12,
                    fontweight='bold', color='blue', transform=ax.get_xaxis_transform())

    ax.set_title(f"{gene_name}\nOverall")
    ax.set_xticklabels(['E3\nNo', 'E3\nAD', 'E3/4\nAD', 'E4\nAD'])
    ax.set_xlabel('')
    ax.set_ylabel('Expression')

def draw_branch_means(ax, df_pseudo, gene_name, geno_palette, branch_id, display_title, row_ymax, n_bins):
    """Standardized Scaling per row"""
    subset_branch = df_pseudo[df_pseudo['Branch_ID'] == branch_id].copy()
    if subset_branch.empty:
        ax.set_title(f"{display_title}\n(No cells)")
        return

    t_vals = subset_branch['t'].values
    bins = np.linspace(t_vals.min(), t_vals.max(), n_bins + 1)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])

    for g in ['E3', 'E3/4', 'E4']:
        g_data = subset_branch[subset_branch['Genotype'] == g]
        if g_data.empty: continue

        t_g, y_g = g_data['t'].values, g_data[gene_name].values
        bin_means, bin_sems = [], []

        for i in range(n_bins):
            mask = (t_g >= bins[i]) & (t_g < bins[i+1])
            if mask.sum() == 0:
                bin_means.append(np.nan); bin_sems.append(np.nan)
            else:
                vals = y_g[mask]
                bin_means.append(np.mean(vals))
                bin_sems.append(np.std(vals) / np.sqrt(len(vals)))

        valid = ~np.isnan(bin_means)
        if valid.sum() > 1:
            x_plot = bin_centers[valid]
            y_plot = np.array(bin_means)[valid]
            err_plot = np.array(bin_sems)[valid]

            ax.plot(x_plot, y_plot, color=geno_palette[g], linewidth=4, alpha=0.9)
            ax.fill_between(x_plot, y_plot - err_plot, y_plot + err_plot, color=geno_palette[g], alpha=0.2)

    ax.set_title(display_title)
    ax.set_xlabel("Pseudotime")
    ax.set_ylim(0, row_ymax) # Fixed to max plotted across branches

def draw_overall_progression(ax, df_gene, gene_name, geno_palette):
    """Independent Scaling"""
    x_col = 'CPS' if df_gene['CPS'].notna().any() else 'ADNC_Num'
    sns.lineplot(data=df_gene[df_gene['Genotype'].isin(['E3', 'E3/4', 'E4'])],
                 x=x_col, y='Expression', hue='Genotype', palette=geno_palette,
                 linewidth=4, ax=ax, errorbar='se', legend=False)
    ax.set_title("Overall ADNC\nProgression")
    ax.set_xlabel('AD Stage')
    ax.set_ylabel('')

def draw_trajectory_grid(adata, genes_to_plot, plot_mapping, selected_branches, df_p_all, n_bins_calc, meta, geno_palette, violin_palette, target_cats):
    """
    Generates the large trajectory grid plot with Violins, Branches, and ADNC Progression.
    """
    n_rows = len(genes_to_plot)
    n_branches = len(selected_branches)

    total_cols = 1 + n_branches + 1

    
    fig = plt.figure(figsize=(2.5 * total_cols, 2 * n_rows), constrained_layout=True)

    gs = gridspec.GridSpec(n_rows, total_cols, figure=fig)

    X_subset = np.asarray(adata[:, genes_to_plot].X.todense()) if hasattr(adata.X, 'todense') else adata[:, genes_to_plot].X

    for row_idx, gene in enumerate(genes_to_plot):

        # 1. Pre-calculate max plotted Y (Mean + SEM) across branches only
        branch_plot_heights = []
        for branch_id in selected_branches:
            branch_df = df_p_all[df_p_all['Branch_ID'] == branch_id]
            for g in ['E3', 'E3/4', 'E4']:
                g_data = branch_df[branch_df['Genotype'] == g]
                if g_data.empty: continue

                t_g, y_g = g_data['t'].values, g_data[gene].values
                bins = np.linspace(t_g.min(), t_g.max(), n_bins_calc + 1)
                for i in range(n_bins_calc):
                    mask = (t_g >= bins[i]) & (t_g < bins[i+1])
                    if mask.sum() > 0:
                        vals = y_g[mask]
                        branch_plot_heights.append(np.mean(vals) + (np.std(vals) / np.sqrt(len(vals))))

        # Standardized limit for the branch plots in this row
        row_branch_ymax = max(branch_plot_heights) * 1.05 if branch_plot_heights else 1.0

        #Extract gene data for non-branch plots
        df_gene = meta.copy()
        df_gene['Expression'] = X_subset[:, row_idx]


        # Plot Violin (Placed in Column 0)
        ax_v = fig.add_subplot(gs[row_idx, 0])
        draw_overall_violin(ax_v, df_gene, gene, target_cats, violin_palette)

        # Plot Branches (Placed in Columns 1 through N)
        for i, (branch_id, display_name) in enumerate(plot_mapping.items()):
            ax_p = fig.add_subplot(gs[row_idx, i + 1])
            draw_branch_means(ax_p, df_p_all, gene, geno_palette, branch_id, display_name, row_branch_ymax, n_bins=n_bins_calc)

        # Plot Overall Progression (Placed in the Last Column)
        ax_prog = fig.add_subplot(gs[row_idx, -1])
        draw_overall_progression(ax_prog, df_gene, gene, geno_palette)

    # -- Legend --
    handles = [Line2D([0], [0], color=v, lw=8, label=k) for k, v in geno_palette.items()]

    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0), ncol=3,
               title="APOE Genotype", frameon=False)

    sns.despine()
    
    # Return the figure object so finalize_panel can save it
    return fig
  

def plot_branch_composition_grid(branch_expression_df, plot_mapping, subtype_palette,width=5,row_height=4.5, n_bins_calc=n_bins_calc):
    """
    Generates a multi-panel plot using the branch_expression_df.
    """
    n_branches = len(plot_mapping)

    # Setup Figure: One row, one column per branch
    fig = plt.figure(figsize=(width * n_branches, row_height), constrained_layout=True)
    gs = gridspec.GridSpec(1, n_branches, figure=fig)

    # Iteratively plot each branch
    for i, (branch_id, display_name) in enumerate(plot_mapping.items()):
        ax = fig.add_subplot(gs[0, i])
        draw_branch_composition(ax, branch_expression_df, subtype_palette,
                                branch_id, display_name, n_bins_calc)

    #Shared Legend
    # Creating legend handles based on the subtype palette
    handles = [Line2D([0], [0], color=v, lw=8, label=k) for k, v in subtype_palette.items()]

    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.05),
               ncol=min(len(handles), 5), title="Cell Subtypes", frameon=False, fontsize=12)

    sns.despine()

    return fig

