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
