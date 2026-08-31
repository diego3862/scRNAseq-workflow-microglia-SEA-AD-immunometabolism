import os
import gc
import pandas as pd
import scanpy as sc
import numpy as np
import rapids_singlecell as rsc
from scipy import stats
from scipy.stats import kruskal, chi2_contingency

from src.data_utils import assign_ad_groups

#load prerequisites
print("Loading data...")
adata = sc.read_h5ad('data/SEA-AD_Processed.h5ad')
print("Data successfully loaded!")

adata=assign_ad_groups(adata)

#remove non-microglial clusters (lymphocyte, macrophage)
rsc.get.anndata_to_GPU(adata)
adata = adata[~adata.obs['Venn_Group'].isin(['Ignore'])].copy()
gc.collect()

DONOR_COL     = "Donor ID"
GROUP_COL     = "Venn_Group"
GROUP_ORDER   = ["E33_Ctl", "E33_AD", "E34_AD", "E44_AD"]

AGE_COL       = "Age at Death"             
SEX_COL       = "Sex"
PMI_COL       = "PMI"
BRAAK_COL     = "Braak"
THAL_COL      = "Thal"
N_GENES_COL   = "Genes detected" 

OUTPUT_DIR      = "data"
OUTPUT_FILENAME = "table1_cohort_properties.xlsx"

# FORMATTING HELPER FUNCTIONS

def format_mean_sd(series):
    series = series.dropna()
    if len(series) == 0:
        return "NA"
    return f"{series.mean():.1f} \u00b1 {series.std():.1f}"

def format_median_iqr(series):
    series = series.dropna()
    if len(series) == 0:
        return "NA"
    q1, med, q3 = np.percentile(series, [25, 50, 75])
    return f"{med:.0f} [{q1:.0f}\u2013{q3:.0f}]"

def format_count_pct(count, total):
    if total == 0:
        return "NA"
    return f"{count} ({100 * count / total:.1f}%)"

def kruskal_pvalue(groups_dict):
    arrays = [g.dropna().values for g in groups_dict.values() if g.dropna().shape[0] > 0]
    if len(arrays) < 2:
        return np.nan
    try:
        _, p = kruskal(*arrays)
        return p
    except ValueError:
        return np.nan

def chi2_pvalue(crosstab):
    ct = crosstab.loc[:, (crosstab.sum(axis=0) > 0)]
    ct = ct.loc[(ct.sum(axis=1) > 0), :]
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return np.nan
    try:
        _, p, _, _ = chi2_contingency(ct)
        return p
    except ValueError:
        return np.nan

def get_donor_level_df(adata, donor_col, cols):
    obs = adata.obs[[donor_col] + cols].copy()
    donor_df = obs.groupby(donor_col, observed=True).first().reset_index()
    return donor_df

# NUMERIC CLEANING FUNCTION - for converting string to int categories.

def parse_mixed_numeric(series, is_stage=False):
    """
    Strips text and extracts numbers from messy metadata columns.
    Converts Roman numerals to standard numbers for staging columns.
    """
    s = series.astype(str).str.upper().str.strip()
    if is_stage:
        roman_map = {
            r'\bVI\b': '6', r'\bV\b': '5', r'\bIV\b': '4',
            r'\bIII\b': '3', r'\bII\b': '2', r'\bI\b': '1', r'\bNONE\b': '0'
        }
        for roman, arabic in roman_map.items():
            s = s.replace(roman, arabic, regex=True)
            
    extracted = s.str.extract(r'(\d+\.?\d*)')[0]
    return pd.to_numeric(extracted, errors='coerce')



def build_table1(adata):
    obs = adata.obs.copy() 

    # DONOR-LEVEL dataframe for all patient-level tests
    donor_cols = [c for c in [GROUP_COL, AGE_COL, SEX_COL, PMI_COL, BRAAK_COL, THAL_COL] if c is not None]
    donor_df = get_donor_level_df(adata, DONOR_COL, donor_cols)

    for col in [AGE_COL, PMI_COL]:
        if col and col in donor_df.columns:
            donor_df[col] = parse_mixed_numeric(donor_df[col], is_stage=False)
            
    for col in [BRAAK_COL, THAL_COL]:
        if col and col in donor_df.columns:
            donor_df[col] = parse_mixed_numeric(donor_df[col], is_stage=True)

    if N_GENES_COL and N_GENES_COL in obs.columns:
        obs[N_GENES_COL] = parse_mixed_numeric(obs[N_GENES_COL], is_stage=False)

    rows = []

    #N donors 
    row = {"Characteristic": "N donors"}
    for g in GROUP_ORDER:
        row[g] = (donor_df[GROUP_COL] == g).sum()
    row["Test"] = "\u2014"
    row["p-value"] = ""
    rows.append(row)

    #N nuclei (cell-level)
    row = {"Characteristic": "N nuclei"}
    for g in GROUP_ORDER:
        row[g] = (obs[GROUP_COL] == g).sum()
    row["Test"] = "\u2014"
    row["p-value"] = ""
    rows.append(row)

    # Age
    if AGE_COL:
        groups = {g: donor_df.loc[donor_df[GROUP_COL] == g, AGE_COL] for g in GROUP_ORDER}
        row = {"Characteristic": "Age at death, years (mean \u00b1 SD)"}
        for g in GROUP_ORDER:
            row[g] = format_mean_sd(groups[g])
        row["Test"] = "Kruskal-Wallis"
        row["p-value"] = f"{kruskal_pvalue(groups):.3f}"
        rows.append(row)

    # Sex
    if SEX_COL:
        ct = pd.crosstab(donor_df[SEX_COL], donor_df[GROUP_COL]).reindex(columns=GROUP_ORDER, fill_value=0)
        row = {"Characteristic": "Sex, n male (%)"}
        for g in GROUP_ORDER:
            total = ct[g].sum()
            n_male = ct.loc["M", g] if "M" in ct.index else (ct.loc["Male", g] if "Male" in ct.index else 0)
            row[g] = format_count_pct(n_male, total)
        row["Test"] = "Chi-square"
        row["p-value"] = f"{chi2_pvalue(ct):.3f}"
        rows.append(row)

    # PMI
    if PMI_COL:
        groups = {g: donor_df.loc[donor_df[GROUP_COL] == g, PMI_COL] for g in GROUP_ORDER}
        row = {"Characteristic": "PMI, hours (mean \u00b1 SD)"}
        for g in GROUP_ORDER:
            row[g] = format_mean_sd(groups[g])
        row["Test"] = "Kruskal-Wallis"
        row["p-value"] = f"{kruskal_pvalue(groups):.3f}"
        rows.append(row)

    # Braak stage 
    if BRAAK_COL:
        groups = {g: donor_df.loc[donor_df[GROUP_COL] == g, BRAAK_COL] for g in GROUP_ORDER}
        row = {"Characteristic": "Braak stage (median [IQR])"}
        for g in GROUP_ORDER:
            row[g] = format_median_iqr(groups[g])
        row["Test"] = "Kruskal-Wallis"
        row["p-value"] = f"{kruskal_pvalue(groups):.3f}"
        rows.append(row)

    # Thal phase 
    if THAL_COL:
        groups = {g: donor_df.loc[donor_df[GROUP_COL] == g, THAL_COL] for g in GROUP_ORDER}
        row = {"Characteristic": "Thal phase (median [IQR])"}
        for g in GROUP_ORDER:
            row[g] = format_median_iqr(groups[g])
        row["Test"] = "Kruskal-Wallis"
        row["p-value"] = f"{kruskal_pvalue(groups):.3f}"
        rows.append(row)

    # -QC: median genes per nucleus (Donor-level test to avoid pseudoreplication)
    if N_GENES_COL:
        # Calculate the median genes per nucleus for each donor first
        donor_qc = obs.groupby(DONOR_COL, observed=True)[N_GENES_COL].median().reset_index()
        # Merge the group labels back onto these donor medians
        donor_qc = donor_qc.merge(donor_df[[DONOR_COL, GROUP_COL]], on=DONOR_COL)
        
        #Generate text for the table using the raw cell-level medians 
        cell_groups = {g: obs.loc[obs[GROUP_COL] == g, N_GENES_COL] for g in GROUP_ORDER}
        row = {"Characteristic": "Median genes/nucleus (QC)"}
        for g in GROUP_ORDER:
            row[g] = format_median_iqr(cell_groups[g])
            
        #Run the statistical test using the donor-level medians 
        donor_groups = {g: donor_qc.loc[donor_qc[GROUP_COL] == g, N_GENES_COL] for g in GROUP_ORDER}
        row["Test"] = "Kruskal-Wallis (Donor-level)"
        row["p-value"] = f"{kruskal_pvalue(donor_groups):.3f}"
        rows.append(row)

    table1 = pd.DataFrame(rows)
    table1 = table1[["Characteristic"] + GROUP_ORDER + ["Test", "p-value"]]
    return table1

def save_table1(table1, output_dir=OUTPUT_DIR, filename=OUTPUT_FILENAME):
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, filename)
    table1.to_excel(out_path, index=False, sheet_name="Table1")
    print(f"Saved Table 1 to {out_path}")
    return out_path

#RUN
table1 = build_table1(adata)
save_table1(table1)
print(table1)