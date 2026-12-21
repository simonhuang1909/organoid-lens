# Organoid-Lens

[![Live App](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://organoid-lens.streamlit.app/)
[![Model Weights](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/simonhuang1909/organoid-lens-weights)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Organoid-Lens** is a CPU-deployable computer vision pipeline and web application designed to automate quality-control (QC) screening of brightfield organoid cultures. Given a standard brightfield or phase-contrast microscopy image, the tool locates and segments every organoid, extracts interpretable physical measurements, and triages each instance into one of three actionable states: **Healthy**, **At-Risk**, or **Uncertain** (automatically flagged for human review when model confidence falls below a configurable threshold). Researchers can use the bundled cerebral organoid classifier out of the box or adapt the triage head to their own microscope, organ type, or assay in seconds using a handful of labeled images.

Automated brightfield QC typically faces a trade-off between interpretability and cross-laboratory robustness. Classical morphometric descriptors (size, intensity, shape) are physically meaningful but degrade sharply across microscopes due to uncalibrated magnification and illumination shifts, whereas end-to-end deep classifiers act as black boxes and require extensive relabeling for each new setup. Organoid-Lens resolves this tension by decoupling multi-organ segmentation, explicit physical measurement, and frozen foundation-model representation learning into a lightweight, modular workflow.

<table>
  <tr>
    <td width="46%" align="center" valign="middle">
      <img src="assets/figures/web_figure1.JPG" alt="Organoid-Lens dashboard header and batch triage summary" width="100%">
      <br><sub><b>Dashboard &amp; Batch Summary</b> — 90 detected (22 Healthy, 35 At-Risk, 33 Uncertain)</sub>
    </td>
    <td width="54%" align="center" valign="middle">
      <img src="assets/figures/web_figure2.JPG" alt="Multi-organoid YOLOv8n-seg contours and 3-state QC triage overlay" width="100%">
      <br><sub><b>Segmentation &amp; 3-State QC Overlay</b> — Original brightfield vs. YOLOv8n-seg contours</sub>
    </td>
  </tr>
</table>

---

## Pipeline Architecture

The system processes standard brightfield or phase-contrast microscopy images through three decoupled stages, all runnable on CPU:

1. **Multi-Organ Instance Segmentation (`YOLOv8n-seg`)** — A lightweight segmentation network (3.39M parameters, 11.9 GFLOPs) fine-tuned on brightfield organoids across four tissue types (Brain, Colon, Intestine, and PDAC) detects individual organoids and extracts pixel-accurate instance masks and crops.
2. **Interpretable Morphometrics (`OpenCV`)** — Twelve physical biomarkers are computed per segmented mask—including area, perimeter, circularity, solidity, aspect ratio, equivalent diameter, and core-to-border intensity ratio—providing transparent, exportable measurements for downstream statistical analysis.
3. **Cross-Lab QC Triage & Explainability (`DINOv2-small` + Linear Head)** — A frozen `DINOv2-small` backbone (`vit_small_patch14_dinov2.lvd142m`, 384-d) extracts scale- and illumination-resilient visual embeddings alongside spatial relevance maps. A regularized `LogisticRegression` head (`C = 0.01` by default) performs 3-state QC triage, routing low-confidence predictions (`p < 0.70`) to an **Uncertain** state for human review.

For deployment on new microscopes or organ types, the application supports **CPU few-shot adaptation** via two strategies: **L2-SP weight transfer** (adapting the pre-trained Brain QC head while keeping the feature scaler frozen and regularizing toward the source weights, $\frac{1}{2}\Vert{}w - w_0\Vert{}_2^2$) or **training from scratch** on custom class labels. Adapted heads can be exported and reloaded as `.joblib` files.

---

## Experimental Benchmarks

### 1. Multi-Organ Segmentation (`YOLOv8n-seg` on OrgLine Subset)

`YOLOv8n-seg` was trained at `imgsz=640` on 1,343 training images and evaluated on 414 validation images (14,857 organoid instances) spanning Brain, Colon, Intestine, and PDAC organoids from the OrgLine dataset. Training converged with early stopping (`patience=10`), achieving its best validation checkpoint at epoch 11:

| Task | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: |
| **Bounding Box** | 0.874 | 0.807 | 0.882 | 0.585 |
| **Instance Mask** | 0.830 | 0.748 | 0.813 | 0.412 |

<p align="center">
  <img src="assets/figures/yolo_training_curves.png" alt="YOLOv8n-seg training and validation curves on the OrgLine subset" width="88%">
</p>

### 2. Strict Cross-Lab Generalization (`LabA → LabB`)

Cross-microscope QC generalization was evaluated on the **Brain Organoid Cross-Lab** dataset (Schröter et al., *Scientific Data* 2024; 1,407 brightfield images across 64 physical organoids: 16 control `wt2D` and 48 neurodevelopmental disease clones imaged on both `LabA` [703 JPEG] and `LabB` [704 TIF]). To prevent data leakage, evaluation uses a strict **5-fold `org_id` split** in which models are trained exclusively on `LabA` and tested on unseen physical organoids imaged on `LabB`.

*(Note: Because the Brain Organoid Cross-Lab images are included in OrgLine, `YOLOv8n-seg` mask agreement across both microscopes reflects segmentation consistency rather than unseen-dataset generalization. In contrast, `DINOv2-small` remains strictly frozen and the QC classification head is evaluated purely zero-shot across unseen organoids and microscopes.)*

| Feature Representation | Zero-Shot Bal. Acc | Zero-Shot Macro-F1 | Zero-Shot ROC-AUC | Confident Bal. Acc ($\ge 0.70$) |
| :--- | :---: | :---: | :---: | :---: |
| **OpenCV Morphometrics (12-d)** | 0.497 ± 0.058 | 0.489 | 0.527 ± 0.087 | 0.486 *(7.4% cov.)* |
| **DINOv2-small (384-d) — Default** | **0.645 ± 0.042** | **0.629** | **0.740 ± 0.023** | **0.708** *(60.2% cov.)* |
| **Fused (DINOv2 + OpenCV, 396-d)** | 0.629 ± 0.027 | 0.625 | 0.734 ± 0.021 | 0.671 *(67.0% cov.)* |

Without optical calibration ($\mu\text{m}/\text{px}$), pure morphometrics fall to chance level under microscope shift (`0.497` Balanced Accuracy), whereas frozen `DINOv2-small` retains strong discriminative signal (`0.740` ROC-AUC). Routing ambiguous organoids to the `Uncertain` state (`p < 0.70`) further lifts confident Balanced Accuracy from `0.645` to `0.708` (+6.3 points). Adding just 2 to 8 labeled `LabB` organoids via few-shot adaptation raises performance to ~`0.72` Balanced Accuracy and ~`0.81` ROC-AUC, closing over half the gap to the intra-lab `LabB → LabB` ceiling (`0.759` Balanced Accuracy, `0.855` ROC-AUC).

<p align="center">
  <img src="assets/figures/crosslab_benchmark.png" alt="Strict cross-lab generalization and few-shot adaptation curves from LabA to LabB" width="92%">
</p>

Because `DINOv2-small` alone achieves the highest zero-shot robustness on uncalibrated microscopes, it serves as the default triage head, while the 12 OpenCV morphometrics remain computed and displayed for every organoid to preserve quantitative biological interpretability (and can be included via the `fused` mode when calibrating on a single microscope).

---

## Web Application

The deployed Streamlit interface ([organoid-lens.streamlit.app](https://organoid-lens.streamlit.app/)) is organized into three modules. **Analyze & Explain** runs segmentation, 3-state QC triage, dense-field contour visualization with inspected-organoid highlighting, DINOv2 spatial relevance overlays, and CSV export of all 12 physical biomarkers. **Few-Shot Adaptation** lets researchers calibrate the default Brain head via L2-SP weight transfer or train a new head from scratch on CPU in seconds, with persistent `.joblib` export and reload from the sidebar. **Benchmark & Scope** documents the cross-lab protocol, evaluation curves, and biological scope limitations.

<p align="center">
  <img src="assets/figures/web_figure3.JPG" alt="Organoid inspector showing cropped instance, DINOv2 spatial relevance map, triage probabilities, and OpenCV biomarkers" width="90%">
  <br>
  <em><b>Organoid Inspector &amp; Explainability:</b> individual crop, DINOv2 spatial relevance map, 3-state triage probabilities, and OpenCV physical biomarkers.</em>
</p>

---

## Local Installation & Usage

Clone the repository and install the CPU-optimized dependencies in a virtual environment (Python 3.11 or 3.12 recommended):

```bash
git clone https://github.com/simonhuang1909/organoid-lens.git
cd organoid-lens
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Launch the Streamlit dashboard locally (model weights are fetched automatically from Hugging Face on first run):

```bash
streamlit run app.py
```

Run the local CPU smoke tests to verify morphometric extraction, DINOv2 embeddings, and 3-state triage serialization:

```bash
python -m tests.test_triage
python -m tests.test_features
python -m tests.test_smoke_dinov2
```

### Repository Structure

```text
organoid-lens/
├── app.py                              # Streamlit web application
├── src/
│   ├── segmentation.py                 # YOLOv8n-seg wrapper & HF weight loader
│   ├── morphometrics.py                # 12 OpenCV physical biomarkers
│   ├── embeddings.py                   # Frozen DINOv2-small extractor & relevance maps
│   └── triage.py                       # 3-state QC classifier & L2-SP few-shot adaptation
├── notebooks/
│   ├── 01_train_yolo_orgline.ipynb     # YOLOv8n-seg training notebook (Colab GPU)
│   └── 02_benchmark_crosslab.ipynb     # Strict LabA -> LabB benchmark & few-shot study
├── scripts/
│   └── plot_yolo_log.py                # Reproducible training curve plotter
├── assets/
│   ├── examples/                       # Cross-lab demo images (LabA & LabB)
│   └── figures/                        # Benchmark and training curve figures
├── tests/                              # CPU smoke tests
├── requirements.txt                    # CPU-only PyTorch & app dependencies
└── packages.txt                        # Linux system libs for Streamlit Cloud
```

---

## Limitations & Intended Scope

Organoid-Lens is a **research and quality-control triage prototype** and is not intended for clinical or diagnostic use. The bundled default QC head is trained specifically on cerebral organoids (`wt2D` controls vs. neurodevelopmental disease clones) and should not be interpreted zero-shot as a universal viability score on other organ types (such as intestinal, colonic, or pancreatic organoids); for other tissues or imaging setups, users should calibrate a dedicated head in the Few-Shot Adaptation tab. The segmentation model is trained exclusively on brightfield and phase-contrast microscopy; fluorescence imagery is out of domain.

---

## Datasets, Models & Acknowledgments

Pre-trained backbones and core libraries are credited to **Ultralytics** (`YOLOv8n-seg`), **Meta AI** (`DINOv2-small`, loaded via `timm`), **PyTorch**, **OpenCV**, **scikit-learn**, and **Streamlit**.

The multi-organ segmentation subset was sourced from the **OrgLine** benchmark collection ([zenodo.org/records/16355179](https://zenodo.org/records/16355179)), and the cross-lab generalization study uses the **Brain Organoid Cross-Lab** dataset. In accordance with OrgLine attribution guidelines, the original dataset publications underlying the four organ types used in this project are credited below:

| Organoid Type | Original Dataset | Reference | Link / DOI |
| :--- | :--- | :--- | :--- |
| **Brain** | Brain Organoid Cross-Lab | Schröter et al. (2024) | [doi:10.5281/zenodo.10301912](https://doi.org/10.5281/zenodo.10301912) |
| **Intestine** | OrgaQuant | Kassis et al. (2019) | [osf.io/etz8r](https://osf.io/etz8r) |
| **Intestine** | OrgaSegment | Lefferts et al. (2024) | [doi:10.5281/zenodo.10278229](https://doi.org/10.5281/zenodo.10278229) |
| **Intestine** | Tellu | Domènech-Moreno et al. (2023) | [doi:10.5281/zenodo.6768583](https://doi.org/10.5281/zenodo.6768583) |
| **Lung*** | DeepLUMEN | Abdul et al. (2021) | [osf.io/g2a7r](https://osf.io/g2a7r/) |
| **Colon** | OrgaExtractor | Park et al. (2023) | [github.com/tpark16/orgaextractor](https://github.com/tpark16/orgaextractor) |
| **PDAC** | OrganoID | Matthews et al. (2022) | [osf.io/xmes4](https://osf.io/xmes4/) |
| **PDAC** | OrganoidNet | Ferreira et al. (2025) | [zenodo.org/records/10643410](https://zenodo.org/records/10643410) |

*Included in OrgLine (detection annotations without instance masks; not used during `YOLOv8n-seg` mask training).