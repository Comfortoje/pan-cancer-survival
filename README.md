# Multi-Omics Fusion for Pan-Cancer Survival Prediction

  
**"Attention-Weighted Deep Learning Fusion of Multi-Omics Data for Pan-Cancer Overall Survival Prediction: A Comparative Study"**  
Comfort E. Ojedapo, Solomon O. Rotimi, Olufunke O. Oladipupo  
Covenant University, Nigeria

## Overview

Systematic comparison of three deep learning fusion strategies — early, late, and attention-weighted — for overall survival prediction from matched RNA-seq, CNV, and somatic mutation data across five TCGA cancer cohorts (BRCA, LUAD, KIRC, UCEC, LGG), comprising 2,342 patients.

## Repository Structure

| Folder | Contents |
|--------|----------|
| `src/` | Reusable Python modules: model classes, dataset, training, evaluation |
| `notebooks/` | Main Colab notebook with all experiments |
| `results/` | C-index tables, confidence intervals, alpha weights |
| `figures/` | Publication-ready figures |

## Reproducibility

| Item | Value |
|------|-------|
| Python | 3.10 |
| PyTorch | 2.x |
| lifelines | 0.27.x |
| Random seed | 42 |
| Hardware | Google Colab T4 GPU |

## Data

Data sourced from TCGA via GDC Data Portal REST API.  
Five cohorts after inner-join intersection: BRCA (n=847), LUAD (n=404), KIRC (n=310), UCEC (n=431), LGG (n=349).

## Key Results

| Model | Pan-Cancer C-index |
|-------|--------------------|
| Early Fusion | 0.7005 |
| Attention Fusion | 0.6925 |
| Late Fusion | 0.6631 |

Bootstrap 95% confidence intervals and per-cohort results in `results/ci_results.csv`.

## How to Reproduce

```bash
git clone https://github.com/Comfortoje/pan-cancer-survival.git
cd pan-cancer-survival
pip install -r requirements.txt
```

Then open `notebooks/PanCancerSurvival.ipynb` in Google Colab.  
Data must be downloaded from GDC separately (see notebook Section 1).

## Citation

If you use this code, please cite:  
[Paper citation to be added upon publication]
