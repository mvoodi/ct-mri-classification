# Automatic classification of CT and MRI images with machine learning and deep learning

Code for a patient-level, confound-controlled evaluation of CT vs MRI slice classification.

**Article:** Shortcut cues in CT/MRI modality classification: a patient-level, confound-controlled evaluation with external validation (manuscript in preparation).

**Authors:** Aleksandra Arykova, Dilnaz Zhumabaeva, Mekia Shigute Gaso (corresponding author), Department of Computer Science and Engineering, Ala-Too International University, Bishkek, Kyrgyzstan.

**Maintainer:** this repository (GitHub account `mvoodi`) is maintained by Aleksandra Arykova.

**ORCID:** [Aleksandra Arykova](https://orcid.org/0009-0005-7247-9828), [Dilnaz Zhumabaeva](https://orcid.org/0009-0005-8084-1647), [Mekia Shigute Gaso](https://orcid.org/0009-0000-1748-4927).

**Data** (public, The Cancer Imaging Archive):
* development: **CMB-OV** (doi:10.7937/4nx6-e061) and **CMB-CRC** (doi:10.7937/djg7-gz87), CC BY 4.0;
* external test: **TCGA-LIHC** (doi:10.7937/K9/TCIA.2016.IMMQW8UQ) and **TCGA-KIRC** (doi:10.7937/K9/TCIA.2016.V6PBVTDR), CC BY 3.0; **CPTAC-CCRCC** (doi:10.7937/K9/TCIA.2018.OBLAMN27), CC BY 4.0.

The images are not part of this repository. Main results are summarised under [Key findings](#key-findings).

## Repository contents

| Path | Contents |
|---|---|
| `01_dataset_inventory.ipynb` | inventory of patients, studies, series and slices; DICOM metadata quality |
| `02_cleaning_preprocessing.ipynb` | series filtering, slice selection and balancing, normalisation, 224×224, patient-level split |
| `03_eda_visualization.ipynb` | exploratory analysis: classes, intensity histograms, matrix size, slice thickness, planes, scanners, examples |
| `04_classical_ml.ipynb` | 51 hand-crafted features (statistics, histogram, GLCM, LBP, edges) + logistic regression, random forest, SVM |
| `05_deep_learning.ipynb` | small CNN from scratch, ResNet18 (ImageNet) as feature extractor, ResNet18 with fine-tuned layer4 |
| `06_comparison_statistics.ipynb` | model comparison, confidence intervals, significance tests, within-collection accuracy, bias checks |
| `07_error_analysis_gradcam.ipynb` | error analysis, Grad-CAM |
| `08_matched_export_checks.ipynb` | region- and plane-matched subset, background removal (occlusion and body-only retraining), simulated PNG/JPEG exports |
| `09_export_training.ipynb` | training with viewer-windowed images, test on simulated exports |
| `10_external_validation.ipynb` | external test of the frozen models on TCGA-LIHC, TCGA-KIRC and CPTAC-CCRCC (269 patients, 116 with MRI) |
| `ctmri.py` | DICOM reading, cleaning, normalisation, features, networks, Grad-CAM |
| `evaluation.py` | metrics, patient bootstrap, McNemar, corrected resampled t-test, permutation test |
| `extra_checks.py` | body masks, viewer windows and export simulation (notebooks 08–10) |
| `plotstyle.py` | common plot style |
| `threshold_analysis.py` | threshold adjustment on the windowed external slices (Table 12 of the article); uses the saved scores in `results/tables/10_external_predictions.csv` |
| `revision_checks.py` | background-only test on the external slices and confidence intervals with 10,000 bootstrap resamples; writes to `results/revision/`, the final tables are in `results/tables/` (`08_*`, `09_*`, `12_*`) |
| `score_figure.py` | score distributions on clean and windowed external slices (Fig. 8 of the article) |
| `external_download.py` | downloads the fixed external sample from TCIA (seed 42; can be restarted) |
| `data_prepared/dataset_index.csv` | **split table**: source DICOM path (relative to the folder with `cmb_ov` and `cmb_crc`), patient, series, collection, modality, `fold` (0–4), `split` (train/val/test), geometry |
| `data_prepared/patient_split.csv` | patient → fold / split |
| `data_external/series_plan.json` | the fixed external sample (TCIA series) |
| `results/tables/` | all result tables (CSV) |
| `requirements.txt` | Python packages |

## How to run

1. Environment (once):
   ```
   conda create -n ctmri python=3.11 -y
   conda activate ctmri
   pip install -r requirements.txt
   python -m ipykernel install --user --name ctmri --display-name "Python (ctmri)"
   ```
2. Download CMB-OV and CMB-CRC from TCIA (NBIA Data Retriever) and set the DICOM folders in `DATA` in notebook 01.
3. Run notebooks 01–09 in order (`jupyter notebook`, kernel *Python (ctmri)*). They create the image arrays, models and figures.
4. External test: `python external_download.py`, then notebook 10, then `python threshold_analysis.py`, `python revision_checks.py background` and `python score_figure.py`.
5. Intervals of the article: `python revision_checks.py bootstrap`. All intervals in the article use 10,000 resamples; for the cross-validation, hold-out and external tests they are listed in `results/tables/12_intervals_10000.csv` (tables `06_*`, `10_*` and `11_*` still show the earlier intervals with 1,000 resamples).

All notebooks are stored with their outputs. Notebook 05 also runs on a GPU (`cuda` is used when available). The original DICOM files are only read, never modified.

## Method in brief

* **Cleaning:** scouts/localizers, colour screenshots and dose reports, series with < 10 slices, images < 64 px, nearly empty slices and exact duplicates are removed.
* **Identical normalisation for CT and MRI:** clipping to the 1st–99th percentile → [0, 1] → zero-padding to a square → 224×224. The models never see Hounsfield units.
* **Balancing:** slices per series chosen so that the classes are about equal (1,979 CT / 1,988 MR); the contribution of one patient is capped.
* **Patient-level split:** 5 folds stratified by collection × modalities of the patient; checked that no patient or series appears in two folds.
* **Evaluation:** 5-fold patient-grouped cross-validation (primary), hold-out fold (secondary), patient-bootstrap confidence intervals, significance tests, within-collection accuracy and shortcut checks (collection, scanner, background, geometry).

## Key findings

1. **CT and MRI are separated very reliably from a single slice.** Balanced accuracy in 5-fold patient-grouped CV ranges from 0.983 (small CNN) to 0.998 (fine-tuned ResNet18); ROC-AUC ≥ 0.997 for all models.
2. **Deep learning is better, but only slightly.** ResNet18 beats the classical models by about 1 percentage point. The patient-level permutation test finds this significant, the conservative corrected t-test on folds does not.
3. **The models learn modality rather than collection, as far as this can be tested.** Within CMB-CRC, accuracy is 0.984–0.997; CT slices hardly reveal their collection (0.54–0.56). On axial abdomen/pelvis slices only, accuracy is 0.995–1.000.
4. **Non-anatomical cues exist.** Image geometry alone gives 0.855; the background alone gives the fine-tuned ResNet18 0.880 on external patients and 0.949 on the hold-out patients. Retraining on body-only images gives 0.970–0.980.
5. **Errors** are mostly CT maximum-intensity projections, oblique diffusion MR, MRCP and coronal T2 MR.
6. **Simulated PNG/JPEG exports:** models trained on clean slices drop to 0.636–0.935; adding viewer-windowed images to training restores 0.967–0.987 for the best model.
7. **External test** (116 MR and 180 CT patients, 3,504 slices from three other TCIA collections): the frozen models reach 0.990–0.993. Remaining errors are mainly MR angiography and coronal/sagittal MR. On viewer-windowed PNGs accuracy falls to 0.517–0.725; adjusting only the decision threshold raises the fine-tuned ResNet18 from 0.725 to 0.912.

**Limitations:** only 15 training patients have MRI (14 CMB-CRC, 1 CMB-OV). All data come from adult cancer patients, mainly chest, abdomen and pelvis. All results are associations; Grad-CAM shows *where* the network looks, not *why*.

## Licence

* **Code:** MIT License, see `LICENSE`.
* **Slice lists and result tables** (`data_prepared/`, `data_external/`, `results/tables/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
* **Source images** are not included and keep the terms of their TCIA collections: CMB-OV, CMB-CRC and CPTAC-CCRCC CC BY 4.0; TCGA-LIHC and TCGA-KIRC CC BY 3.0. Please cite the collections (DOIs above) when you reuse the lists.
