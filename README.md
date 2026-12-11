# DeepBin: Seven-Class Primary Waste Material Classification with Transfer Learning & Grad-CAM

Official TensorFlow/Keras implementation and primary dataset curation pipeline for **"DeepBin: Klasifikasi Tujuh Jenis Material Sampah Berbasis Dataset Citra Primer Menggunakan Transfer Learning dan Interpretabilitas Grad-CAM"** (IS794 Deep Learning, Universitas Multimedia Nusantara, Odd Semester 2026/2027).

**Live Web Application (ONNX Runtime Web on Vercel):** https://deepbin-waste-classifier.vercel.app

---

## 📋 Overview

Waste sorting at the source remains a major bottleneck in Indonesian municipal solid waste management, where national generation reached **32.8 million tons** across 303 regencies/cities in 2024 (SIPSN / ANTARA, 2025) with food waste (39.87%), plastics (19.54%), and paper/cardboard (11.09%) dominating the stream. Prior literature (Single et al., 2023) shows that classifiers trained on clean studio datasets suffer severe domain shift (dropping to 49.69% accuracy on real-world landfill waste versus 89.19% when trained on real-world imagery).

**DeepBin** addresses this by curating a **100% primary, leak-free, audited image dataset** (without secondary Kaggle datasets) across **7 recyclable and organic waste streams** (`cardboard`, `glass`, `metal`, `organic`, `paper`, `plastic`, `fabric`), benchmarking **5 CNN architectures** under a strict validation-only selection protocol, explaining model behavior with pre-softmax **Grad-CAM**, calibrating a **smart-bin confidence gate**, and deploying both a **client-side ONNX web app on Vercel** and a **Gradio inference prototype**.

### Key Features

- **100% Primary Audited Dataset (0 Leakage):** Curated from 2,511 raw images across three primary collection paths (Openverse API, Wikimedia Commons, and manual Google Images curation) down to **1,260 clean `224x224` RGB images** using SHA-256, 64-bit dHash union-find clustering, zero-shot OpenAI CLIP relevance filtering, and manual contact-sheet review.
- **Controlled 5-Architecture Benchmark:** Compares `CNN Scratch`, `MobileNetV2`, `EfficientNetB0`, `EfficientNetV2S`, and `ConvNeXtTiny` (9 candidate runs) using identical stratified group-aware splits (`940 train / 160 val / 160 test`), 2-stage transfer learning (frozen head warmup followed by non-BatchNorm fine-tuning), AdamW, and label smoothing (`0.08`).
- **Pre-Softmax Grad-CAM & Domain Gap Audit:** Visualizes spatial attention directly from pre-softmax logits to distinguish true material focus from background shortcuts, alongside per-source (`google_images`, `original`, `commons_extra`) test reporting and Bootstrap 95% confidence intervals (2,000 iterations).
- **Smart-Bin Confidence Calibration:** Separates correct predictions (mean confidence `81.1%`) from errors (`53.8%`), enabling an operational confidence gate (`>= 0.60`) that automatically sorts **77.5%** of waste at **89.52% accuracy** while routing ambiguous cases (`22.5%`) to manual review.
- **Dual-Path Deployment (Serverless Web + Localhost/Gradio):** Deployed as a zero-backend static **Next.js + ONNX Runtime Web** app on Vercel (`EfficientNetB0 ~16 MB` with forward-pass CAM equivalent to Grad-CAM for our `GAP -> Dense` head) and as an interactive **Gradio** web/localhost prototype (`EfficientNetV2S` / `EfficientNetB0`).

---

## 🎯 Key Contributions

1. **Methodological Finding on Primary Web-Collected Vision Data:** Out of 1,251 rejected images, **99.6% (1,246 images)** were removed by content-relevance auditing (CLIP zero-shot + manual contact-sheet review) rather than technical defects (only 5 images), proving that technical deduplication alone is insufficient for primary waste imagery.
2. **Empirical Proof of Transfer Learning Under Small-Data Constraints:** Training a custom 4-block CNN from scratch on 940 primary images achieves only `36.88%` validation accuracy (Macro-F1 `0.3394`), virtually tied with the non-deep-learning UTS color + logistic regression baseline (`36.2%`, Macro-F1 `0.350`). Two-stage transfer learning with `EfficientNetV2S` (+TTA) delivers a **+40.7 percentage-point jump** on the held-out test set (`76.88%` accuracy, `0.7535` Macro-F1).
3. **Transparent Domain-Shift & Error Analysis:** Quantifies the `-8.1` point Val-to-Test gap through source-proportion shift (`google_images` drops from `51.2%` in Val to `44.4%` in Test while real-world `original` rises from `28.1%` to `34.4%`) and documents four physical failure modes (multi-material occlusion, residual label noise, transparent optical reflection, and thin paper-vs-cardboard boundaries).
4. **Practical Cloud vs. Edge Deployment Strategy:** Demonstrates that `EfficientNetB0 Fine-tuned` (`31.9 MB` Keras / `~16 MB` ONNX) is **3.4x smaller** than `EfficientNetV2S` (`109.4 MB`) with only a `-0.0011` validation Macro-F1 trade-off (`0.8390` vs `0.8401`), making it ideal for browser/edge smart-bin deployment.

---

## Project Architecture / Research Workflow

<p align="center">
  <img src="assets/deepbin_architecture.png" alt="DeepBin End-to-End CRISP-DM Architecture and Research Workflow" width="100%">
</p>

1. **Stage 1 (Problem Understanding):** Maps national waste composition (SIPSN 2024) and real-world domain shift (Single et al., 2023) to a 7-class primary vision task.
2. **Stage 2 (Primary Data Understanding & Preparation — Notebook 1):** Collects 2,511 primary images, computes 12 image quality descriptors, removes non-waste noise via CLIP + manual review, applies SHA-256 & dHash group-aware splitting (`940 / 160 / 160`, verified `0` leakage), and saves `clean_224/` + `clean_manifest.csv`.
3. **Stage 3 (Modeling — Notebook 2):** RAM-cached `tf.data` pipeline with train-only augmentations and inverse-frequency class weights (`0.696–1.679`); trains 5 CNN architectures (9 candidates) with 2-stage transfer learning and locks model + TTA selection strictly on Validation Macro-F1.
4. **Stage 4 (Evaluation & XAI — Notebook 2):** Single-shot Test evaluation with Bootstrap 95% CIs, 7x7 confusion matrices, per-source domain audit, top-12 error analysis, pre-softmax Grad-CAM, and smart-bin confidence threshold calibration.
5. **Stage 5 (Dual-Path Deployment):** Exports verified `.keras` (`<1e-4` reload diff) and `.onnx` (`<8e-7` diff) models powering the serverless Vercel web app (`deepbin-waste-classifier.vercel.app`) and the Gradio local/Colab apps.

---

## 🚀 Installation

### Requirements

- Python `3.10+` (tested on `3.12.10` locally and `3.12` on Google Colab)
- TensorFlow `2.21.0` / Keras `3.13.2`
- Gradio `>= 5.0.0` (tested on `6.32.0`)
- NVIDIA L4 / T4 GPU recommended for training (~15–25 minutes on Colab); standard CPU sufficient for live inference (~0.2–1.0 s/image)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/<your-username>/deepbin-waste-classifier.git
cd deepbin-waste-classifier
```

2. Create and activate a virtual environment:
```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download the trained `.keras` model weights from Google Drive (see links below) and place them inside `deployment/models/` (or `local_demo/models/`), then launch the local web app:
```bash
python deployment/app_local.py
```

---

## 📊 Dataset Preparation

### DeepBin Primary Waste Image Dataset

All images were collected directly by the project team through three primary acquisition channels without using secondary Kaggle waste datasets:
- **Openverse API (`original`):** 979 raw -> 387 clean
- **Wikimedia Commons (`commons_extra`):** 656 raw -> 262 clean
- **Manual Google Images Curation (`google_images`):** 876 raw -> 611 clean

After multi-layer cleaning (5 technical removals, 544 CLIP zero-shot non-waste/people removals, 63 archival grayscale removals, and 639 manual contact-sheet removals), **1,260 clean `224x224` RGB images** remain and are partitioned via stratified group-aware splitting (`0` near-duplicate leakage across splits):

| Waste Class | Indonesian Label | Train | Validation | Test | Total | Train Class Weight |
|---|---|---:|---:|---:|---:|---:|
| `organic` | Organik | 193 | 33 | 33 | 259 | 0.696 |
| `plastic` | Plastik | 165 | 28 | 28 | 221 | 0.814 |
| `glass` | Kaca | 147 | 25 | 25 | 197 | 0.914 |
| `metal` | Logam | 136 | 23 | 23 | 182 | 0.989 |
| `cardboard` | Kardus | 135 | 23 | 23 | 181 | 0.994 |
| `paper` | Kertas | 84 | 14 | 14 | 112 | 1.607 |
| `fabric` | Kain | 80 | 14 | 14 | 108 | 1.679 |
| **TOTAL** | **7 Classes** | **940** | **160** | **160** | **1,260** | — |

<p align="center">
  <img src="assets/sample_images_per_class.png" alt="Primary Dataset Sample Images Across All 7 Waste Classes" width="95%">
</p>

### Download

The full 1,260-image cleaned dataset, metadata CSVs, and trained `.keras` weights are hosted publicly on Google Drive:

- **Primary Dataset (`IS794_final_dataset`):** https://drive.google.com/drive/folders/1bpqeUv2SZiOyYA20KmoWHJpGJQ-YK8fX
- **Trained Model Weights (`.keras`):** https://drive.google.com/drive/folders/1Ttyv_-LiT0qIqJj6RqlPYVtttDMTkndx

Once downloaded, organize the dataset folder as follows (matching `dataset/clean_manifest.csv` already included in this repo):
```text
IS794_final_dataset/
├── clean_224/
│   ├── cardboard/
│   ├── fabric/
│   ├── glass/
│   ├── metal/
│   ├── organic/
│   ├── paper/
│   └── plastic/
├── clean_manifest.csv
├── eda_insights.csv
└── relevance_scores.csv
```

---

## 🏋️ Training

All experiments are reproducible (`SEED = 42`) and run end-to-end in Google Colab:

1. **Data Preparation & EDA:** Run [`notebooks/01_IS794_DeepBin_Data_Prep_EDA.ipynb`](notebooks/01_IS794_DeepBin_Data_Prep_EDA.ipynb) to audit raw images, filter via CLIP, verify zero split leakage, and generate `clean_224/` + `clean_manifest.csv`.
2. **Multi-Architecture Training, Evaluation & Grad-CAM:** Open [`notebooks/02_IS794_DeepBin_Modeling_Evaluation_Week13.ipynb`](notebooks/02_IS794_DeepBin_Modeling_Evaluation_Week13.ipynb) on a Google Colab **NVIDIA L4 or T4 GPU** runtime and run all cells.
3. **1-Click Live Demo (No Retraining):** Open [`notebooks/DeepBin_Live_Demo_Gradio.ipynb`](notebooks/DeepBin_Live_Demo_Gradio.ipynb) on a free Colab CPU/GPU runtime to load the saved `.keras` weights from Drive and launch Gradio.

### Key Hyperparameters

| Hyperparameter | Setting | Design Rationale |
|---|---|---|
| Input Resolution | `224 x 224` RGB (`float32 [0, 255]`) | Native ImageNet backbone resolution with embedded model preprocessing |
| Transfer Protocol | Stage 1 Frozen (`lr=1e-3`) -> Stage 2 FT (`lr=2e-5..3e-5`) | Protects pretrained features during head warmup, then adapts gently on 940 samples |
| BatchNorm Policy | `trainable=False` during Fine-Tuning | Prevents small batch size (`32`) from corrupting ImageNet running statistics |
| Optimizer & Loss | `AdamW (wd=1e-4)`, `CategoricalCrossentropy (label_smoothing=0.08)` | Regularizes against small-data overfitting and ambiguous multi-material labels |
| Classifier Head | `GlobalAveragePooling2D -> Dropout(0.35) -> Dense(7, logits) -> Softmax` | Enables exact pre-softmax Grad-CAM and mathematically equivalent forward-pass CAM |
| Callbacks & TTA | Max `25` epochs/stage, `EarlyStopping` + `ReduceLROnPlateau`, Horizontal Flip TTA | Restores best `val_loss` weights automatically; TTA gated strictly on Val Macro-F1 |

---

## 📊 Results

### 1. Validation Benchmark Across 5 Architectures (n = 160)

| Rank & Model | Params | Val Loss | Val Accuracy | Val Macro-F1 |
|---|---:|---:|---:|---:|
| **1. EfficientNetV2S Fine-tuned (+TTA)** | **20.3M** | **0.8045** | **85.00%** *(84.38% raw)* | **0.8477** *(0.8401 raw)* |
| 2. EfficientNetB0 Fine-tuned | 4.1M | 0.8375 | 84.38% | 0.8390 |
| 3. EfficientNetV2S Frozen | 20.3M | 0.8245 | 83.13% | 0.8258 |
| 4. EfficientNetB0 Frozen | 4.1M | 0.8679 | 82.50% | 0.8174 |
| 5. ConvNeXtTiny Fine-tuned | 27.8M | 0.8624 | 81.25% | 0.8095 |
| 6. ConvNeXtTiny Frozen | 27.8M | 0.8876 | 80.00% | 0.7964 |
| 7. MobileNetV2 Frozen | 2.3M | 1.0012 | 74.37% | 0.7349 |
| 8. MobileNetV2 Fine-tuned | 2.3M | 0.9892 | 73.75% | 0.7340 |
| 9. CNN Scratch (Baseline NN) | 0.4M | 1.6433 | 36.88% | 0.3394 |

<p align="center">
  <img src="assets/training_curves_chained.png" alt="Training and Validation Learning Curves" width="90%">
</p>

### 2. Single-Shot Held-Out Test Set Performance (n = 160)

- **Test Accuracy:** **76.88%** (`123 / 160`, 95% Bootstrap CI: `70.6% – 83.8%`) — **+40.7 points** above the UTS Color + Logistic Regression baseline (`36.2%`).
- **Test Macro-F1:** **0.7535** (95% Bootstrap CI: `0.675 – 0.822`) | **Macro Precision:** `78.37%` | **Balanced Accuracy:** `74.63%`.
- **Strongest Classes:** `organic` (F1 `0.857`), `glass` (Recall `92.0%`), `plastic` (F1 `0.778`).
- **Most Challenging Classes (`n = 14`):** `paper` (F1 `0.643`) and `fabric` (Precision `100.0%`, Recall `57.1%`).

<p align="center">
  <img src="assets/test_confusion_matrix.png" alt="Test Set Confusion Matrix Counts and Recall Percentage" width="95%">
</p>

### 3. Per-Source Domain Gap Audit & Pre-Softmax Grad-CAM

| Source (`part`) | Val (`n / %`) | Val Acc | Test (`n / %`) | Test Acc | Test Macro-F1 |
|---|---:|---:|---:|---:|---:|
| `google_images` | 82 (51.2%) | 90.2% | 71 (44.4%) | 80.3% | 0.782 |
| `original` (Openverse) | 45 (28.1%) | 77.8% | 55 (34.4%) | 74.5% | 0.679 |
| `commons_extra` (Wikimedia) | 33 (20.6%) | 81.8% | 34 (21.2%) | 73.5% | 0.678 |

<p align="center">
  <img src="assets/gradcam_analysis.png" alt="Pre-Softmax Grad-CAM Visual Explanations for Correct and Misclassified Cases" width="95%">
</p>

### 4. Smart-Bin Confidence Calibration & Deployment

| Confidence Threshold | Auto-Sorted Coverage | Accuracy Above Threshold | Operational Role |
|---|---:|---:|---|
| `>= 0.00` (No gate) | 100.0% (160) | 76.88% | Baseline all-auto |
| `>= 0.50` | 81.2% (130) | 87.69% | High coverage |
| **`>= 0.60` (Recommended)** | **77.5% (124)** | **89.52%** | **Optimal smart-bin gate (22.5% routed to manual check)** |
| `>= 0.70` | 64.4% (103) | 91.26% | High precision |
| `>= 0.80` | 49.4% (79) | 93.67% | Strict precision |

- **Serverless Live Web App (Vercel):** https://deepbin-waste-classifier.vercel.app — runs `EfficientNetB0` exported to ONNX (`~16 MB`, parity `<8e-7` vs. Keras) completely in-browser via Next.js + `onnxruntime-web` with live camera scan, 60% smart-bin gate, recycling tips, and forward-pass CAM heatmaps.
- **Localhost / Colab Gradio App:** Run `python deployment/app_local.py` or `notebooks/DeepBin_Live_Demo_Gradio.ipynb` for live USB phone camera streaming, `EfficientNetV2S` / `EfficientNetB0` switching, and TensorFlow Grad-CAM.

---

## 🏗️ Project Structure

```text
deepbin-waste-classifier/
├── assets/
│   ├── deepbin_architecture.png                        # End-to-end CRISP-DM workflow diagram
│   ├── sample_images_per_class.png                     # Primary dataset samples across 7 classes
│   ├── training_curves_chained.png                     # Frozen -> Fine-tuning learning curves
│   ├── test_confusion_matrix.png                       # Dual test confusion matrix (counts & recall %)
│   └── gradcam_analysis.png                            # Pre-softmax Grad-CAM correct vs. error gallery
├── dataset/
│   ├── clean_manifest.csv                              # Full metadata, splits, & quality metrics (1,260 rows)
│   └── eda_insights.csv                                # Quantitative EDA findings -> modeling decisions
├── deployment/
│   ├── app.py                                          # Standalone Gradio inference app
│   ├── app_local.py                                    # Localhost multi-model & live USB camera Gradio app
│   └── requirements.txt                                # Lightweight inference dependencies
├── notebooks/
│   ├── 01_IS794_DeepBin_Data_Prep_EDA.ipynb            # Primary acquisition, CLIP cleaning, leak-free split, EDA
│   ├── 02_IS794_DeepBin_Modeling_Evaluation_Week13.ipynb # 5-model benchmark, test audit, Grad-CAM, export
│   └── DeepBin_Live_Demo_Gradio.ipynb                  # 1-click Colab live Gradio demo launcher
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## 📝 Citation

If you reference this project or primary dataset curation workflow in academic work, please cite:

```bibtex
@misc{setiawan2026deepbin,
  title        = {DeepBin: Seven-Class Primary Waste Material Classification Using Transfer Learning and Grad-CAM Interpretability},
  author       = {Setiawan, Filbert Delvino and Sandro, Benedict Amadeus},
  year         = {2026},
  howpublished = {IS794 Deep Learning Final Project, Universitas Multimedia Nusantara},
  note         = {Live Demo: https://deepbin-waste-classifier.vercel.app}
}
```

---

## 🙏 Acknowledgments

- **Big Data Lab, Information Systems Study Program, Universitas Multimedia Nusantara (UMN).**
- Course Lecturer: **Monika Evelin Johan, S.Kom., M.M.S.I.** (IS794 Deep Learning).
- Lab Assistant: **Muhammad F'aiq Hakim Ulinnuha**.
- Open-license image contributors via **Openverse** and **Wikimedia Commons** used in our primary dataset curation (attributions preserved in `dataset/clean_manifest.csv`).

---

## 📧 Contact

For questions, feedback, or issues, please open a GitHub issue or reach out to the project team:

- **Filbert Delvino Setiawan** *(Group Leader — NIM 00000118094)*: `fbtybs@gmail.com`
- **Benedict Amadeus Sandro** *(Member — NIM 00000103840)*
- **Live Demo:** https://deepbin-waste-classifier.vercel.app

---

## 📜 License

This project's source code is released under the **MIT License**. See [LICENSE](LICENSE) for details.
*Note:* Images collected from Google Images and Creative Commons NC/ND sources in the primary dataset are strictly restricted to non-commercial academic research and course evaluation.
