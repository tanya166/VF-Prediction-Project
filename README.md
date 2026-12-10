# Glaucoma Visual Field Prediction from Retinal Fundus Images

## Overview

This project investigates the prediction of visual field (VF) sensitivity maps from color fundus photographs (CFPs) using deep learning and longitudinal patient information.

The objective is to estimate the sensitivity values at **59 Octopus G1 visual field locations** directly from retinal fundus images, with the additional use of previous visual field measurements to improve prediction.

The project explores whether combining image-based representations with longitudinal clinical information can provide more accurate visual field predictions than image-only or history-only approaches.

## Research Objectives

- Predict pointwise visual field sensitivity from color fundus photographs.
- Investigate the contribution of optic disc and optic cup segmentation information.
- Evaluate whether longitudinal visual field history improves prediction performance.
- Compare CNN-based architectures and Transformer-based image representations.
- Assess whether combining image and history-based predictions outperforms individual approaches.
- Evaluate model reliability through patient-level validation and statistical comparisons.

## Dataset

The project uses the **GRAPE (Glaucoma Retinal Analysis and Progression Evaluation) dataset**, a multimodal dataset containing retinal fundus photographs and longitudinal visual field information.

### Input data

- Color fundus photographs (CFP).
- Optic disc (OD) and optic cup (OC) annotations.
- Previous visual field measurements, where available.
- Clinical and demographic information.

### Prediction target

The model predicts sensitivity values at 59 Octopus G1 visual field locations.

The dataset contains 631 records, with 368 records having available prior-visit history, covering 106 unique patients in the history-based evaluation.

## Methodology

### 1. Image preprocessing

The image-processing pipeline incorporates retinal fundus photographs and segmentation annotations.

The preprocessing steps include:

1. Loading the original color fundus photographs.
2. Extracting optic disc and optic cup polygon annotations from JSON files.
3. Generating binary optic disc and optic cup masks.
4. Combining the image and segmentation information.
5. Preparing the resulting inputs for model training.

The ResNet50 segmentation-aware pipeline uses a five-channel input representation consisting of RGB image channels and optic disc/optic cup masks.

### 2. Deep learning architectures

The following architectures are explored:

| Architecture | Model family |
|---|---|
| ResNet50 | CNN |
| DenseNet201 | CNN |
| EfficientNetB3 | CNN |
| MobileNetV3-Large | CNN |
| Swin-T | Vision Transformer |

### 3. Longitudinal feature engineering

Previous visual field information is incorporated through longitudinal features.

The features include:

- `PREV`: Measurements from the most recent earlier visit.
- `HIST`: Mean measurements across earlier visits.
- `GAP`: Difference in visit numbers.
- `NPREV`: Number of previous visits.
- `HASPREV`: Indicator of whether previous-visit information is available.

For first visits, previous-history features are initialized using training-set mean visual field values.

### 4. Prediction fusion

The project investigates different prediction strategies:

- Image-only prediction.
- History-only prediction.
- Image and longitudinal feature fusion.
- Ensemble predictions combining CNN and Swin-T representations.
- Longitudinal prediction blends combining image-based predictions with history-based baselines.

The headline configuration is:

**DenseNet201 + Swin-T with ROI, OD/OC, clinical, and longitudinal information.**

## Model Evaluation

The primary evaluation metric is Mean Absolute Error (MAE).

Additional metrics include:

- Root Mean Squared Error (RMSE).
- Coefficient of determination (R²).
- Bland–Altman analysis.
- Calibration analysis.
- Anatomical structure-function correlation.
- Subgroup performance analysis.

### Validation strategy

To assess generalization and reduce information leakage, the project incorporates:

- Patient-level cross-validation.
- Patient-level leakage audits.
- Multi-seed stability evaluation.
- History-feature ablation studies.
- Statistical comparisons against history-only baselines.
- Prediction calibration and uncertainty analysis.

## Experimental Results

### 1. Multi-seed stability (T1)

The headline DenseNet201 + Swin-T longitudinal blend was evaluated across three seeds: 42, 43, and 44.

| Model | Seed 42 | Seed 43 | Seed 44 | Mean MAE |
|---|---:|---:|---:|---:|
| Headline blend | 3.0848 | 3.0901 | 3.0847 | 3.0865 |
| Image-only ensemble | 4.2387 | 4.2061 | 4.2175 | 4.2208 |

The headline blend outperformed the image-only ensemble and the evaluated history-only baselines across all three seeds.

**T1 result: PASS**

### 2. Patient-level statistical comparisons (X2)

The headline blend was compared against four history-only baselines using paired patient-level comparisons.

The evaluation included 106 patients.

| History-only baseline | Baseline MAE | Blend MAE | Improvement |
|---|---:|---:|---:|
| Last visit carried forward | 3.5217 | 3.2712 | 0.2505 |
| Mean of earlier visits | 3.4504 | 3.2712 | 0.1792 |
| Ridge (α = 100) | 3.4452 | 3.2712 | 0.1740 |
| Ridge (α = 300) | 3.3629 | 3.2712 | 0.0917 |

All four pointwise MAE comparisons were statistically significant after Holm correction.

| Baseline | Holm-adjusted p-value |
|---|---:|
| Last visit carried forward | 0.00020 |
| Mean of earlier visits | 0.00020 |
| Ridge (α = 100) | 0.00020 |
| Ridge (α = 300) | 0.00130 |

**X2 result: PASS**

The mean-sensitivity absolute error comparisons were not statistically significant. Statistical significance of pointwise prediction improvements does not, by itself, establish clinical significance.

### 3. Metric aggregation

Two MAE aggregation methods are reported:

| Metric | MAE |
|---|---:|
| Pooled pointwise MAE | 3.0821 |
| Patient-level macro MAE | 3.2712 |

Pooled pointwise MAE weights every measured VF location equally. Patient-level macro MAE first calculates the error for each patient and then averages across patients.

These metrics are not interchangeable and should be reported with their aggregation definitions.

*Note: The pooled MAE reproduced by the latest diagnostic is 3.0821, while the earlier T1 table reported 3.0848. This small difference should be reconciled against the final saved evaluation outputs before publication.*

## Repository Structure

A suggested repository structure:

```text
glaucoma-vf-prediction/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── README.md
│
├── notebooks/
│   ├── data_preprocessing.ipynb
│   ├── model_training.ipynb
│   ├── ensemble_analysis.ipynb
│   └── validation.ipynb
│
├── src/
│   ├── data_preprocessing.py
│   ├── vf_models.py
│   ├── vf_gnn.py
│   ├── feature_engineering.py
│   ├── training.py
│   └── evaluation.py
│
├── results/
│   ├── cv/
│   ├── metrics/
│   └── figures/
│
├── verification/
│   ├── leakage_audit.py
│   ├── seed_stability.py
│   ├── statistical_tests.py
│   └── calibration.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone <YOUR_REPOSITORY_URL>
cd glaucoma-vf-prediction
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset Setup

The GRAPE dataset is not included in this repository.

Obtain access to the dataset through its official distribution channel and place the downloaded files in the appropriate `data/raw/` directory.

Update dataset paths and configuration variables before running preprocessing or training scripts.

## Reproducibility

- Patient-level folds are used for model evaluation.
- Random seeds are explicitly tracked.
- Out-of-fold predictions are saved for subsequent ensemble and validation analyses.
- Validation scripts reuse stored predictions where possible, avoiding unnecessary model retraining.
- Final performance reporting should use consistent patient subsets, prediction arrays, and metric definitions.

## Limitations

- The dataset is relatively limited in size.
- Longitudinal history is available for only a subset of records.
- The current dataset table does not provide actual visit dates, limiting calendar-time-based validation.
- Performance differences across patient subgroups require careful interpretation.
- The clinical significance of the observed MAE improvements has not yet been established.
- Conformal prediction results should not be interpreted as formally certified coverage guarantees without independent patient-disjoint calibration and test sets.

## Research Scope

This project focuses on evaluating the feasibility of combining retinal image representations and longitudinal visual field information for pointwise visual field prediction.

The goal is not to replace standard clinical visual field testing, but to investigate whether retinal imaging and available patient history can provide useful complementary information for glaucoma assessment.

## Acknowledgements

The project uses the GRAPE dataset for multimodal glaucoma research.

Please refer to the original dataset publication for dataset details and appropriate citation requirements.

## License

Add the appropriate license after confirming the licensing terms of the source dataset and project code.
