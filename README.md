<div align="center">

# 🫀 Lightweight vs. Conventional CNNs for Cardiac Amyloidosis Detection

**A patient-level comparison of accuracy, efficiency and interpretability in echocardiography videos**

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-3.12-D00000?logo=keras&logoColor=white)](https://keras.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-JBCS%20(under%20review)-blue)](#-citation)

</div>

---

## 📌 Overview

This repository contains the code and the out-of-fold predictions for the paper:

> **Lightweight versus Conventional CNN Architectures for Cardiac Amyloidosis Detection in Echocardiography: A Patient-Level Comparison of Accuracy, Efficiency and Interpretability**
> *Journal of the Brazilian Computer Society* (under review)

We compare **eight ImageNet-pretrained CNNs** for detecting cardiac amyloidosis (CA) in transthoracic echocardiogram (TTE) videos from **132 patients** (66 CA, 66 non-CA):

| Lightweight | Conventional |
|---|---|
| MobileNet · MobileNetV3-Large · EfficientNet-B0 | VGG16 · InceptionV3 · Xception · ResNet-50 · DenseNet-121 |

### What makes the evaluation robust

- 🧑‍⚕️ **Patient-level splits.** Stratified group 5-fold cross-validation, so no patient appears in more than one partition.
- 🔁 **Repeated runs.** 3 random seeds × 5 folds × 8 models, for **120 runs** in total.
- ⚙️ **Fair preprocessing.** Each network receives the input normalization it was pretrained with.
- 🎞️ **Video-level metrics.** The probability of a video is the mean over its 25 frames.
- 📊 **Statistics.** Patient-level bootstrap 95% CIs and DeLong tests with Holm correction.
- 🔍 **Quantitative Grad-CAM.** Deletion/insertion faithfulness, randomization sanity checks, attention outside the ultrasound sector, and temporal consistency.
- ⚡ **Efficiency.** Parameters, GFLOPs, model size, and GPU and CPU latency.

---

## 📈 Key results

Pooled out-of-fold predictions at video level (132 patients), with 95% CIs from patient-level bootstrap:

| Model | Params (M) | GFLOPs | CPU 1-core (ms) | AUC [95% CI] | Accuracy |
|---|---:|---:|---:|:---:|:---:|
| **ResNet-50** | 24.8 | 7.75 | 64 | **0.918** [0.864–0.963] | **0.833** |
| VGG16 | 15.1 | 30.71 | 212 | 0.895 [0.835–0.942] | 0.833 |
| EfficientNet-B0 | 4.8 | 0.80 | 22 | 0.870 [0.806–0.924] | 0.765 |
| MobileNet | 3.9 | 1.15 | 15 | 0.863 [0.797–0.922] | 0.773 |
| InceptionV3 | 23.0 | 5.70 | 46 | 0.863 [0.800–0.919] | 0.758 |
| Xception | 22.0 | 9.14 | 74 | 0.849 [0.778–0.910] | 0.780 |
| MobileNetV3-Large | 3.6 | 0.44 | 9 | 0.839 [0.769–0.902] | 0.758 |
| DenseNet-121 | 7.7 | 5.70 | 52 | 0.835 [0.761–0.901] | 0.750 |

> 💡 **Takeaway:** ResNet-50 is the most accurate model and is statistically tied with VGG16. The best lightweight models, EfficientNet-B0 and MobileNet, score about **0.05 AUC lower** while using **5–6× fewer parameters**, **7–10× fewer operations** and running **3–4× faster on a single CPU core**. The choice is a trade-off between accuracy and computational budget, not a matter of one family being superior.

---

## 🔬 Pipeline

```mermaid
flowchart LR
    A[TTE videos<br/>132 patients] --> B[25 frames per video<br/>+ sector mask]
    B --> C[Patient-level<br/>5-fold CV × 3 seeds]
    C --> D[8 pretrained CNNs<br/>2-phase fine-tuning]
    D --> E[Frame probabilities<br/>→ video mean]
    E --> F[Metrics, bootstrap CI<br/>DeLong + Holm]
    D --> G[Grad-CAM<br/>quantitative evaluation]
    D --> H[Efficiency<br/>GFLOPs · GPU · CPU]
```

---

## 🗂️ Repository structure

```
.
├── src/
│   └── extract_frames.py                     # 25 frames per video + fixed ultrasound-sector mask
├── notebooks/
│   ├── 01_patient_level_cv_experiments.ipynb # training, evaluation, statistics, Grad-CAM, GPU efficiency
│   └── 02_efficiency_gflops_cpu.ipynb        # GFLOPs and CPU latency
├── scripts/
│   └── reproduce_tables.py                   # rebuilds Tables 1–2 and the DeLong tests from predictions
├── results/
│   ├── predictions/
│   │   └── oof_frame_predictions.csv.gz      # out-of-fold probabilities, all 120 runs
│   └── tables/                               # tables reported in the paper
├── requirements.txt
└── LICENSE
```

> ℹ️ Code comments in the notebooks are in Portuguese.

---

## 🚀 Quick start: reproduce the paper's tables

No data and no GPU are needed. The script uses only the released predictions.

```bash
git clone https://github.com/joaopsilvam/cardiac-amyloidosis-cnn-comparison.git
cd cardiac-amyloidosis-cnn-comparison
pip install numpy pandas scipy scikit-learn
python scripts/reproduce_tables.py
```

It recomputes:

- **Table 1:** mean ± SD over the 15 runs of each architecture;
- **Table 2:** pooled video-level metrics with 95% bootstrap CIs;
- **DeLong tests:** every model against the best one, with Holm correction.

---

## 🧪 Running the full pipeline

> ⚠️ The echocardiographic videos are not public (see [Data availability](#-data-availability)).

**1. Extract the frames**

```bash
python src/extract_frames.py --videos_dir <videos> --out_dir frames_extraidos
```

`<videos>` must contain the folders `amiloidose/` and `nao_amiloidose/`.

**2. Install the dependencies**

```bash
pip install -r requirements.txt
```

Tested with Python 3.10, TensorFlow 2.22 and Keras 3.12, on Google Colab (T4) and on Ubuntu/WSL2 with an RTX 4050 (6 GB).

**3. Train and evaluate.** Open `notebooks/01_patient_level_cv_experiments.ipynb`, set the paths in the *Caminhos* cell and keep `MODO = 'completo'`. Each run is saved as it finishes, so the notebook resumes automatically if interrupted.

**4. Measure CPU efficiency.** Run `notebooks/02_efficiency_gflops_cpu.ipynb` in a fresh kernel.

---

## 📄 Prediction file format

`results/predictions/oof_frame_predictions.csv.gz`

| Column | Description |
|---|---|
| `patient_id` | Anonymized code: `CA_xxx` = cardiac amyloidosis, `NCA_xxx` = non-CA (one video per patient) |
| `frame` | Frame index (0–24) |
| `label` | Reference diagnosis (1 = CA) |
| `prob` | Predicted probability of CA, from the model of the fold in which the patient was in the test set |
| `model` | Architecture |
| `seed` | Random seed (42, 123, 2024) |
| `fold` | Outer fold (0–4) |

---

## 🔒 Data availability

The TTE videos cannot be shared publicly because of patient privacy and ethical restrictions. They may be made available by the corresponding author upon reasonable request and with approval of the research ethics committee. All patient identifiers in this repository are anonymized codes.

---

## 📚 Citation

If you use this code, please cite:

```bibtex
@article{martins2026lightweight,
  title   = {Lightweight versus Conventional {CNN} Architectures for Cardiac Amyloidosis Detection in Echocardiography: A Patient-Level Comparison of Accuracy, Efficiency and Interpretability},
  author  = {Martins, Jo{\~a}o Paulo Silva and Rodrigues, Miguel Elias Silva and Ara{\'u}jo, Lucas Lima de and Pereira, Natalia de Melo and Hotta, Viviane Tiemi and Santorio, Nathalia Conci and Bueno, Bruno Vaz Kerges and Fernandes, F{\'a}bio and Oishi, Gard{\^e}nia da Silva Lobo and Barbosa, Yuri de Almeida Malheiros and Melo, Marcelo Dantas Tavares de and R{\^e}go, Tha{\'i}s Gaudencio do},
  journal = {Journal of the Brazilian Computer Society},
  year    = {2026},
  note    = {Under review}
}
```

---

## 🏛️ Affiliations

<div align="center">

**Universidade Federal da Paraíba (UFPB)** · Centro de Informática
**Universidade de São Paulo (USP)** · InCor/FMUSP

</div>

---

## 📝 License

Released under the [MIT License](LICENSE).
