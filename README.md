# SEA-AD Microglia scRNA‑seq dataset Immunometabolism Analysis Workflow
A reproducible workflow for preprocessing, clustering, annotation, and downstream analysis of the publicly available Seattle Alzheimer's Disease Brain Cell Atlas (SEA-AD) microglia single‑cell RNA‑seq dataset. The repository includes preprocessing scripts, figure‑generation notebooks, and environment specifications for Colab and local execution.
This analysis explores the SEA-AD microglia dataset from the perspective of microglial immunometabolism. Our study aims to characterise metabolic differences in the APOE4/4 alzheimer's disease response in microglia with the aim of pinpointing therapeutic targets for the disease.

## Repository structure:
### workflow
* 01_cluster_and_annotate - Takes the author .h5ad file as input and applies all preprocessing steps including annotation to generate the processed .h5ad file used for all downstream analyses. The dataset is not included in this repository due to size and licensing restrictions. See data availability below.
* 02_subtype_markers_gsea - Generates gene set enrichment analysis (GSEA) result dataframes (KEGG pathway) for subtype marker genes.
* 03_compute_AD_response_DE - Generates APOE3 and APOE4 AD response differential expression dataframes, controlling for brain region and sex (via downsampling). 
* 04_compute_homeostatic_DE - Computes differential expression of all subtypes against a reference homeostatic cluster to allow for comparison with prater et al. 2023, clusters.
* 05_AD_APOE_gsea - Generates GSEA result dataframes (KEGG pathway) for the AD response differential expression genes.

### figures
* Any generated images will be saved here.
### notebooks
* Run_Pipeline - runs all .py files in workflow folder. 
* Figure_1_processing - Generates processing figures that visualise subtypes, compare them with author and 3rd party subtypes, and visualise KEGG enrichment analysis. This evidence informs the subtype annotations used.
* Figure_2_characterisation -  Generates characterisation figures describe dataset stratification, and summarise the APOE3 and APOE4 alzheimer's disease responses. This evidence informs the metabolic themes and gene candidates taken forward for in vivo studies and further downstream analyses.
* Figure_3_trajectory - Presents a scFates trajectory analysis workflow highlighting key DEG changes along the different microglia cell fate trajectories.
### src
* data_utils.py - Contains data processing helper functions for various files in this repository. 
* plot_utils.py - Contains plotting helper functions for various files in this repository.

## References and Data Availability
The SEA-AD consortium aims to build a map of brain cell types in aging and AD. It achieves this by generating publicly available multi-omic resources such as that used in this repository. 
* **Original Paper:** Gabitto et al. (2024) -[*Integrated multimodal cell atlas of Alzheimer’s disease*](https://pmc.ncbi.nlm.nih.gov/articles/PMC11614693/)
* **3rd party cluster comparison:** Prater et al. (2023) -[*Human microglia show unique transcriptional changes in Alzheimer’s disease*](https://www.nature.com/articles/s43587-023-00424-y)
* **Data available:** The full scRNAseq and scATACseq dataset, alongside their processed scRNAseq microglia datset(used in this resporitory) can be found here (https://brain-map.org/consortia/sea-ad/our-data)

## Installation
* Running in google Colab (recommended). Open the notebook:notebooks/run_workflow.ipynb. Follow google drive comment instructions.
* Running locally (pip install -r requirements.txt)
