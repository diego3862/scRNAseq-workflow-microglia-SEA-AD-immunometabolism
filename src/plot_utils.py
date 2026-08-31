import os
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
import matplotlib.pyplot as plt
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
from scipy import stats


#--------------------------------------------- used in all notebook .ipynb files --------------------------------------------- 
def set_paper_theme(font_size=10):
    # Configure global plotting theme and return a custom palette
    sc.settings.set_figure_params(dpi=200, frameon=False, facecolor='white', fontsize=font_size)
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
        'svg.fonttype': 'none'
    })
    sns.set_context("talk", font_scale=1.0)
    sns.set_style("ticks")
    subtypes = ['HOM1','HOM2','HOM3','DYS1','DYS2','DAM','LDAM', 'PROL','macrophage','lymphocyte']
    colours = ['#008000',"#033F03","#8BF28B",'#0000FF',"#7272A7", '#FF0000','#FFA500',"#EE2AA9",'#a9a9a9',"#484848"]
    custom_palette = dict(zip(subtypes, colours))
    return custom_palette


def finalize_panel(filename, fig=None, save=True, output_dir="../results/figures/"):
    # Save or show the current figure; exports SVG when saving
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

def plot_enrichment_barchart_grid(df, subtypes, title,width=10, row_height=2, max_no=5):
    # Create grid of up/down enrichment bar charts and return the figure
    n_rows = len(subtypes)
    fig, axes = plt.subplots(nrows=n_rows, ncols=2, figsize=(width, row_height * n_rows), constrained_layout=True)
    fig.suptitle(title, fontsize=20, fontweight='bold')

    for i, subtype in enumerate(subtypes):
        ax_up = axes[i, 0]
        ax_dn = axes[i, 1]
        
        df_sub = df[df['Subtype'] == subtype].copy()
        df_up = df_sub[df_sub['Signed_P'] > 0].sort_values('Signed_P', ascending=False).head(max_no)
        df_dn = df_sub[df_sub['Signed_P'] < 0].sort_values('Signed_P', ascending=True).head(max_no)
        df_dn['abs_P'] = df_dn['Signed_P'].abs()

        def clean_terms(terms):
            return [textwrap.fill(str(t), width=30) for t in terms]

        # Plot Left Column (UP)
        if not df_up.empty:
            sns.barplot(data=df_up, y='Term', x='Signed_P', ax=ax_up, color='#d6154c')
            ax_up.set_yticklabels(clean_terms(df_up['Term']), fontsize=12)
        else:
            ax_up.text(0.5, 0.5, "No significant terms", ha='center', va='center', color='gray')
            ax_up.set_yticks([])

        # Plot Right Column (DOWN)
        if not df_dn.empty:
            sns.barplot(data=df_dn, y='Term', x='abs_P', ax=ax_dn, color='#15afd6')
            
            ax_dn.set_yticks(range(len(df_dn)))
            ax_dn.set_yticklabels(clean_terms(df_dn['Term']), fontsize=12)
        else:
            ax_dn.text(0.5, 0.5, "No sig. terms", ha='center', va='center', color='gray')
            ax_dn.set_yticks([])

        # Formatting per row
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

    # Set Column Titles
    axes[0, 0].set_title('Up-regulated', fontsize=16, fontweight='bold', color='#d6154c')
    axes[0, 1].set_title('Down-regulated', fontsize=16, fontweight='bold', color='#15afd6')

    return fig

#--------------------------------------------- used in Figure_2.ipynb ---------------------------------------------


def annotate_bars(ax, min_pct=2.0, font_size=12):
    # Annotate stacked bar segments with percent labels when above threshold
    for c in ax.containers:
        labels = [f'{v.get_height():.1f}%' if v.get_height() > min_pct else '' for v in c]
        ax.bar_label(c, labels=labels, label_type='center', fontsize=font_size, color='white', fontweight='bold')

def plot_volcano_panel(df, ax, title, n_top=15,p_cutoff=0.05,lfc_thresh=0.25):
    # Create volcano scatter with highlighted genes and corner annotations
    df = df.copy()
    if 'nlog10_p' not in df.columns:
        import numpy as np
        # We replace 0 with a tiny number to avoid infinity errors
        df['nlog10_p'] = -np.log10(df['pvals_adj'].replace(0, 1e-300))
    ax.set_xlim(-9.5, 9.5)
    ax.set_ylim(-10, 350)
    ax.scatter(df['logfoldchanges'], df['nlog10_p'], color='lightgrey', alpha=0.3, s=15)

    
    # Significance masks
    mask_up = (df['pvals_adj'] < p_cutoff) & (df['logfoldchanges'] > lfc_thresh)
    mask_down = (df['pvals_adj'] < p_cutoff) & (df['logfoldchanges'] < -lfc_thresh)
    ax.scatter(df[mask_up]['logfoldchanges'], df[mask_up]['nlog10_p'], color='#d6154c', s=35)
    ax.scatter(df[mask_down]['logfoldchanges'], df[mask_down]['nlog10_p'], color='#15afd6', s=35)


    #build significant gene dataframe for annotation
    sig_df = df[mask_up | mask_down].copy()
    
    # Filter nomenclature for non-coding RNAs and pseudogenes (LINC, AC, AL, AF, AP)
    sig_df = sig_df[~sig_df['names'].str.contains(r'^(LINC|AC[0-9]+|AL[0-9]+|AF[0-9]+|AP[0-9]+)', regex=True, na=False)]
    
    # Extract top up and down genes (they already pass the p_cutoff and lfc_thresh due to masking above)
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


def add_density_colorbar(fig, cmap_name, label='Density'):
    # Add a standardized density colorbar to the right of the figure
    cbar_ax = fig.add_axes([0.92, 0.25, 0.015, 0.5])
    sm = ScalarMappable(cmap=cmap_name, norm=Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_ticks([0, 0.5, 1])
    cbar.set_label(label, fontweight='bold')
    fig.subplots_adjust(right=0.85)

def plot_discrepancy_heatmap(matrix, title):
    # Plot a 2xN heatmap of discrepant DE responses; returns figure or None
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
    
#--------------------------------------------- used in Figure_3.ipynb ---------------------------------------------

    
def plot_branch_umaps(adata, all_branches, G):
    # Plot UMAPs per branch with network overlays and return the figure
    if 'X_R' in adata.obsm:
        R = adata.obsm['X_R']
    else:
        R = adata.uns['graph']['R']

    if sp.issparse(R) or hasattr(R, "toarray"):
        R = R.toarray()

    R_sum = R.sum(axis=0, keepdims=True)
    R_sum[R_sum == 0] = 1e-9
    node_umap_coords = (R / R_sum).T @ adata.obsm['X_umap']

    num_branches = len(all_branches)
    fig, axes = plt.subplots(1, num_branches, figsize=(2 * num_branches, 2))
    if num_branches == 1:
        axes = [axes]

    for ax, (branch_name, branch_nodes) in zip(axes, all_branches.items()):
        col = f'path_{branch_name}'
        sc.pl.umap(adata,
                   color=col,
                   palette={'True': '#e63946', 'False': '#f1faee'},
                   size=3,
                   ax=ax,
                   legend_loc='none',
                   show=False,
                   frameon=False)

        branch_nodes_int = [int(n) for n in branch_nodes]

        for u, v in G.edges():
            if u in branch_nodes_int and v in branch_nodes_int:
                ax.plot([node_umap_coords[u, 0], node_umap_coords[v, 0]],
                        [node_umap_coords[u, 1], node_umap_coords[v, 1]],
                        color='black', linewidth=2, zorder=3)

        for node in branch_nodes_int:
            ax.scatter(node_umap_coords[node, 0], node_umap_coords[node, 1], color='black', s=30, zorder=4)

        ax.set_title(f'{branch_name}')

    plt.tight_layout()
    return fig

def draw_branch_composition(ax, df_pseudo, proportion_choice, palette, branch_id, display_title, n_bins, percentage_proportion=False):
    # Plot subtype proportions along pseudotime bins for a branch on the provided axis
    subset_branch = df_pseudo[df_pseudo['Branch_ID'] == branch_id].copy()

    if subset_branch.empty:
        ax.set_title(f"{display_title}\n(No cells)")
        if not percentage_proportion:
            ax.set_ylim(0, 1)
        return

    t_vals = subset_branch['t'].values
    bins = np.linspace(t_vals.min(), t_vals.max(), n_bins + 1)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])

    subtypes = list(palette.keys())
    plot_data = {s: [] for s in subtypes}

    for i in range(n_bins):
        mask = (subset_branch['t'] >= bins[i]) & (subset_branch['t'] < bins[i+1])
        bin_cells = subset_branch[mask]
        total_in_bin = len(bin_cells)

        for s in subtypes:
            if total_in_bin == 0:
                plot_data[s].append(np.nan)
            else:
                count_s = len(bin_cells[bin_cells[proportion_choice] == s])
                plot_data[s].append(count_s / total_in_bin)

    for s in subtypes:
        y_vals = np.array(plot_data[s], dtype=float)
        valid = ~np.isnan(y_vals)

        if valid.sum() > 1:
            if percentage_proportion:
                p0 = y_vals[valid][0]
                if p0 > 0:
                    y_vals = ((y_vals - p0) / p0) * 100
                else:
                    y_vals[:] = np.nan
                    print(f"Warning: '{s}' starts at 0% in {display_title}. Cannot calculate % change.")

            ax.plot(bin_centers[valid], y_vals[valid], color=palette[s], linewidth=4, alpha=0.9, label=s)

    ax.set_title(display_title, fontweight='bold', fontsize=14)
    ax.set_xlabel("Pseudotime")
    if percentage_proportion:
        ax.set_ylabel("Proportion change(%)")
        ax.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.7)
    else:
        ax.set_ylabel("Proportion")
        ax.set_ylim(0, 1.05)

n_bins_calc = 5

def plot_branch_composition_grid(branch_expression_df, plot_mapping, palette, width=5, row_height=5, n_bins_calc=n_bins_calc, proportion_choice='Venn_Group', percentage_proportion=False):
    # Generate a grid of branch composition panels and return the figure
    n_branches = len(plot_mapping)
    fig = plt.figure(figsize=(width * n_branches, row_height), constrained_layout=True)
    gs = gridspec.GridSpec(1, n_branches, figure=fig)

    for i, (branch_id, display_name) in enumerate(plot_mapping.items()):
        ax = fig.add_subplot(gs[0, i])
        draw_branch_composition(ax, branch_expression_df, proportion_choice, palette, branch_id, display_name, n_bins_calc, percentage_proportion)
        if i > 0:
            ax.set_ylabel("")

    handles = [Line2D([0], [0], color=v, lw=8, label=k) for k, v in palette.items()]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.05), ncol=min(len(handles), 5), title="Cell Subtypes", frameon=False, fontsize=12)
    sns.despine()
    return fig


def draw_branch_score(ax, df_pseudo, score_col, branch_id, display_title, n_bins, y_min, y_max, line_color='black'):
    # Plot mean score and standard error across pseudotime bins for a branch
    subset_branch = df_pseudo[df_pseudo['Branch_ID'] == branch_id].copy()

    if subset_branch.empty:
        ax.set_title(f"{display_title}\n(No cells)")
        ax.set_ylim(y_min, y_max)
        return

    t_vals = subset_branch['t'].dropna().values
    if len(t_vals) == 0:
        ax.set_ylim(y_min, y_max)
        return

    bins = np.linspace(t_vals.min(), t_vals.max(), n_bins + 1)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])

    means, sems = [], []
    for i in range(n_bins):
        mask = (subset_branch['t'] >= bins[i]) & (subset_branch['t'] < bins[i+1])
        scores = subset_branch.loc[mask, score_col].dropna().values
        if len(scores) > 2:
            means.append(np.mean(scores))
            sems.append(stats.sem(scores))
        else:
            means.append(np.nan)
            sems.append(np.nan)

    means = np.array(means)
    sems = np.array(sems)
    valid = ~np.isnan(means)

    if valid.sum() > 1:
        ax.plot(bin_centers[valid], means[valid], color=line_color, linewidth=3)
        ax.fill_between(bin_centers[valid], means[valid] - sems[valid], means[valid] + sems[valid], color=line_color, alpha=0.2)

    ax.set_title(display_title, fontweight='bold', fontsize=14)
    ax.set_xlabel("Pseudotime")
    ax.set_ylim(y_min, y_max)

def plot_branch_score_grid(branch_expression_df, plot_mapping, score_col='Ferroptosis_Score', width=3, row_height=3, n_bins_calc=5, line_color='black'):
    # Generate grid of branch score panels standardized across panels and return the figure
    n_branches = len(plot_mapping)
    fig = plt.figure(figsize=(width * n_branches, row_height), constrained_layout=True)
    gs = gridspec.GridSpec(1, n_branches, figure=fig)

    y_min = 0
    y_max = 0.6

    for i, (branch_id, display_name) in enumerate(plot_mapping.items()):
        ax = fig.add_subplot(gs[0, i])
        draw_branch_score(ax, branch_expression_df, score_col, branch_id, display_name, n_bins_calc, y_min, y_max, line_color=line_color)
        if i == 0:
            ax.set_ylabel(f"{score_col.replace('_', ' ')}")
        else:
            ax.set_ylabel("")

    sns.despine()
    return fig