# 🔧 ANN & XAI Project — Predictive Maintenance System

**Course:** Machine Vision — Spring Term 2026  
**Department:** Mechatronics Department — Team 2  
**Dataset:** [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (UCI Machine Learning Repository)  
**Task:** Binary & Multi-Class Machine Failure Classification with Explainable AI (SHAP & LIME)

---

## 📋 Overview

This project presents an end-to-end **Predictive Maintenance & Diagnostic System** built using Artificial Neural Networks (Multi-Layer Perceptrons) and Explainable AI (XAI) techniques. Using industrial sensor readings from the AI4I 2020 dataset (`10,000` samples), the pipeline engineers domain-specific mechatronic features, addresses severe class imbalance (`3.39%` failure rate) via SMOTE, benchmarks multiple neural network architectures and classical ML baselines, and integrates local and global explainability into an interactive diagnostic system.

---

## 🗂️ Project Structure

| Section | Module | Description |
| :--- | :--- | :--- |
| **1** | **Data Loading & Feature Engineering** | Ingestion of AI4I 2020 dataset, target cleaning, and derivation of 3 physics-based mechatronics features. |
| **2** | **Exploratory Data Analysis (EDA)** | Class balance analysis, Torque KDE danger-zone mapping, Speed vs. Torque stress plots, correlation heatmap, and failure subtype distribution. |
| **3** | **Imbalanced Data Handling & Preprocessing** | Stratified `70/15/15` split, `StandardScaler` normalization, and `SMOTE` oversampling on training data only. |
| **4** | **ANN Architecture Exploration & Training** | Benchmarking 4 MLP architectures (`Shallow`, `Medium`, `Deep`, `Wide`) and epoch-by-epoch learning curve tracking. |
| **5** | **Full Model Evaluation** | Precision, Recall, F1-Score, Confusion Matrix, ROC-AUC, and Precision-Recall curve analysis. |
| **6** | **Hyperparameter Tuning** | `RandomizedSearchCV` optimization targeting F1-score across layer topologies, activations, solvers, and regularization. |
| **7** | **Explainable AI (SHAP + LIME)** | Global feature attribution via `KernelExplainer`, local waterfall plots, LIME tabular explanations, and cross-method consensus validation. |
| **8** | **Baselines, Multi-Class & Diagnostic System** | Benchmarking against Logistic Regression, Random Forest, and SVM; 6-class failure subtype classification; interactive XAI diagnostic CLI. |

---

## ⚙️ Feature Engineering

Starting from 6 raw operational variables (`Type`, `Air_Temp`, `Process_Temp`, `Rotational_Speed`, `Torque`, `Tool_Wear`), three physics-informed mechatronics features were derived to capture thermal, mechanical, and fatigue stress:

| Feature | Formula | Physical Interpretation |
| :--- | :--- | :--- |
| **`Temp_Diff`** | $\text{Process\_Temp} - \text{Air\_Temp}$ | Thermal gradient and heat dissipation strain between the process and ambient environment (`[K]`). |
| **`Power`** | $\tau \times \omega = \text{Torque} \times \left(\text{Rotational\_Speed} \times \frac{2\pi}{60}\right)$ | Instantaneous mechanical rotational power delivered by the spindle (`[W]`). |
| **`Wear_Load`** | $\text{Tool\_Wear} \times \text{Torque}$ | Cumulative mechanical fatigue and cutting resistance load (`[min·Nm]`). |

---

## ⚖️ Data Splitting & Class Imbalance Handling

* **Original Dataset:** `10,000` records (`9,661` Healthy / `339` Failure — **3.39%** failure prevalence).
* **Stratified Split (`70% / 15% / 15%`):**
  * **Training Set:** `7,000` samples (`6,763` Healthy, `237` Failure)
  * **Validation Set:** `1,500` samples
  * **Test Set:** `1,500` samples (`1,449` Healthy, `51` Failure)
* **SMOTE Oversampling (Training Set Only):** Balanced the training set to **`13,526` samples** (`6,763` Healthy / `6,763` Failure) after `StandardScaler` fitting, preventing any data leakage into validation or test splits.

---

## 🧠 Model Exploration, Tuning & Benchmarks

### 1. ANN Architecture Exploration (Validation F1 Selection)

| Architecture | Hidden Layers | Val F1 | Test F1 | Val Accuracy | ROC-AUC | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Medium (Selected)** | `(128, 64)` | **0.6789** | 0.6290 | **0.9767** | **0.9723** | 33.18 |
| **Wide** | `(256, 128, 64)` | 0.6429 | **0.6387** | 0.9733 | 0.9579 | 54.53 |
| **Shallow** | `(64,)` | 0.5644 | 0.5000 | 0.9527 | 0.9687 | 8.52 |
| **Deep** | `(128, 64, 32)` | 0.5538 | 0.5634 | 0.9613 | 0.9700 | 32.71 |

### 2. Epoch-by-Epoch ANN `(128, 64)` Test Evaluation (100 Epochs)
* **ROC-AUC Score:** `0.9735`
* **Test Accuracy:** `96.67%`
* **Failure F1-Score:** `0.6212` (Precision: `0.51`, Recall: `0.80`)
* **Confusion Matrix (`1,500` test samples):** `1,409` True Negatives | `41` True Positives | `40` False Positives | `10` False Negatives

### 3. Hyperparameter Tuning (`RandomizedSearchCV`)
* **Best Hyperparameters:** `hidden_layer_sizes=(128, 64)`, `activation='tanh'`, `solver='adam'`, `alpha=0.0001`, `learning_rate='constant'`, `max_iter=500`
* **Cross-Validation F1 Score:** `0.9844`
* **Test Set ROC-AUC:** `0.9776` | **Test Failure F1:** `0.5469` (Precision: `0.45`, Recall: `0.69`)

### 4. Classical ML Baseline Comparison (Test Set)

| Model | Accuracy | Failure F1 | ROC-AUC | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest (`class_weight='balanced'`)** | **0.9787** | **0.7288** | **0.9844** | 12.27 |
| **ANN — Baseline `(128, 64)`** | 0.9693 | 0.6290 | 0.9723 | 33.28 |
| **ANN — Tuned `(128, 64, tanh)`** | 0.9613 | 0.5469 | 0.9776 | — |
| **SVM (`class_weight='balanced'`)** | 0.9240 | 0.4356 | 0.9763 | 16.51 |
| **Logistic Regression (`class_weight='balanced'`)** | 0.8667 | 0.3056 | 0.9379 | **0.10** |

### 5. Multi-Class Failure Subtype Classification (`80/20` Split + SMOTE)
Trained a multi-class `MLPClassifier(128, 64)` to distinguish healthy operation from the 5 specific failure modes (`2,000` test samples, **97% overall accuracy**):
* **Healthy (`0`):** F1 = `0.99` (Support: `1,930`)
* **Overstrain Failure — OSF (`4`):** F1 = `0.88` (Precision: `0.83`, Recall: `0.94`, Support: `16`)
* **Power Failure — PWF (`3`):** F1 = `0.85` (Precision: `0.93`, Recall: `0.78`, Support: `18`)
* **Heat Dissipation Failure — HDF (`2`):** F1 = `0.77` (Precision: `0.75`, Recall: `0.78`, Support: `23`)
* **Tool Wear Failure — TWF (`1`) & Random Failure — RNF (`5`):** Support of `9` and `4` samples respectively

---

## 🔍 Explainable AI (XAI) & Diagnostic System

### SHAP & LIME Consensus Validation
* **Global & Local SHAP:** Computed via `shap.KernelExplainer` using a 100-sample K-means/random background summary across `150` test instances, generating global beeswarm plots, mean absolute feature importance bar charts, and single-instance waterfall plots.
* **LIME Tabular Explanations:** Evaluated on identical test instances using `LimeTabularExplainer` and normalized against SHAP attributions.
* **Consensus Check (Test Index `35` — Confirmed Failure):** Both **SHAP** and **LIME** independently ranked **`Rotational_Speed`** as the #1 primary driver pushing the prediction toward failure.

### Interactive XAI-Powered Diagnostic CLI (`diagnostic_system_with_xai`)
Accepts live sensor readings (`Air_Temp`, `Process_Temp`, `Rotational_Speed`, `Torque`, `Tool_Wear`, and `Type`), computes engineered features on the fly, outputs failure probability, and lists the top 5 SHAP feature contributions with actionable maintenance recommendations:

* **Healthy Operating Example** (`Air_Temp=301 K`, `Process_Temp=310 K`, `Speed=1600 rpm`, `Torque=45 Nm`, `Wear=2 min`, `Type=L`):
  * **Status:** `MACHINE HEALTHY` (`100.00%` safety margin)
  * **Top SHAP Drivers:** `Rotational_Speed` (`-0.1350`), `Torque` (`-0.0666`), `Wear_Load` (`-0.0646`)
* **Thermal Failure Example** (`Air_Temp=320 K`, `Process_Temp=310 K`, `Speed=2000 rpm`, `Torque=50 Nm`, `Wear=3 min`, `Type=L`):
  * **Status:** `FAILURE DETECTED` (`99.85%` risk level)
  * **Primary Cause:** `Temp_Diff` (`+0.5875` SHAP contribution), followed by `Air_Temp` (`+0.1433`) and `Torque` (`+0.0862`)

---

## 🛠️ Tech Stack & Installation

* **Language:** Python 3.x (Google Colab / Jupyter Notebook)
* **Libraries:** `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `imbalanced-learn`, `shap`, `lime`

```bash
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn shap lime
