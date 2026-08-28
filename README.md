<div align="center">

<img src="assets/bpm-prediction-kfold-hero.png"
     alt="Song BPM Prediction with K-Fold Cross Validation"
     width="100%"/>

<br>

# 🎵 Song BPM Prediction

## K-Fold Cross-Validated Machine Learning Regression

<p>
An end-to-end <strong>machine learning regression project</strong> for predicting
<strong>Beats Per Minute (BPM)</strong> from tabular song features using
<strong>K-Fold Cross-Validation, model comparison, feature preprocessing,
out-of-fold evaluation and reproducible inference</strong>.
</p>

<br>

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data_Processing-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Numerical-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-Tabular_Playground-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)

<br>

![Regression](https://img.shields.io/badge/Task-Regression-2563EB?style=flat-square)
![KFold](https://img.shields.io/badge/Validation-K--Fold-7C3AED?style=flat-square)
![BPM](https://img.shields.io/badge/Target-BeatsPerMinute-EC4899?style=flat-square)
![Model Comparison](https://img.shields.io/badge/ML-Model_Comparison-22C55E?style=flat-square)
![RMSE](https://img.shields.io/badge/Metric-RMSE-F59E0B?style=flat-square)

<br>

### `BPM Prediction` • `Regression` • `K-Fold CV` • `Feature Engineering` • `Model Selection`

</div>

---

> [!NOTE]
> The project artwork is designed to visualize the machine-learning workflow.
> Numerical values shown inside conceptual graphics should not be treated as final competition metrics unless reproduced by the repository's actual evaluation pipeline.

---

# ✨ Overview

This project solves a **tabular regression problem** where the objective is to predict the:

<div align="center">

## 🎧 `BeatsPerMinute`

### of a song from its input features.

</div>

The original work was developed around a **Kaggle Tabular Playground Series** style dataset.

The repository has been expanded from a notebook into a modular machine-learning project covering:

```text
Dataset
   │
   ▼
Exploratory Analysis
   │
   ▼
Data Preprocessing
   │
   ▼
Feature Preparation
   │
   ▼
Multiple Regression Models
   │
   ▼
K-Fold Cross-Validation
   │
   ▼
Out-of-Fold Predictions
   │
   ▼
Model Comparison
   │
   ▼
Best Model
   │
   ▼
Final Training
   │
   ▼
Test Prediction
   │
   ▼
Kaggle Submission
```

---

# 🎯 Problem Statement

The training dataset contains:

```text
Song Features
      +
BeatsPerMinute
```

where:

```text
BeatsPerMinute
```

is the continuous regression target.

The test dataset contains the same input features without the target.

The objective is:

```text
Input Song Features
        │
        ▼
Regression Model
        │
        ▼
Predicted BeatsPerMinute
```

---

# 🌟 Why K-Fold Cross-Validation?

A single train/validation split can produce a model score that depends heavily on which rows happen to enter the validation set.

K-Fold Cross-Validation provides a more reliable estimate.

```text
Complete Training Dataset
          │
          ▼
       K Folds
          │
 ┌────────┼────────┬────────┐
 ▼        ▼        ▼        ▼
Fold 1   Fold 2   Fold 3   Fold K
Valid    Valid    Valid    Valid
  │        │        │        │
  └────────┼────────┴────────┘
           │
           ▼
       Fold Scores
           │
           ▼
    Average CV Score
```

With 5-fold validation:

```text
Fold 1 → Train 2,3,4,5 | Validate 1
Fold 2 → Train 1,3,4,5 | Validate 2
Fold 3 → Train 1,2,4,5 | Validate 3
Fold 4 → Train 1,2,3,5 | Validate 4
Fold 5 → Train 1,2,3,4 | Validate 5
```

This provides:

- More robust evaluation
- Reduced dependency on one split
- Better model comparison
- Out-of-fold predictions
- Better generalization estimates

---

# 🚀 Project Highlights

<table>
<tr>

<td width="50%">

### 🎵 BPM Regression

Predicts a continuous `BeatsPerMinute` value from structured song features.

</td>

<td width="50%">

### 🔁 K-Fold Validation

Uses shuffled K-Fold cross-validation to evaluate every candidate model consistently.

</td>

</tr>

<tr>

<td>

### 🧠 Multiple Models

The engineering version compares:

- Random Forest
- Extra Trees
- Histogram Gradient Boosting

under the same validation framework.

</td>

<td>

### 🧹 Automated Preprocessing

Automatically handles:

- Numeric features
- Categorical features
- Missing numeric values
- Missing categorical values
- Unseen categories during inference

</td>

</tr>

<tr>

<td>

### 📊 OOF Evaluation

Generates out-of-fold predictions for more meaningful model diagnostics.

</td>

<td>

### 🏆 Automatic Model Selection

Selects the model with the lowest average K-Fold RMSE.

</td>

</tr>

<tr>

<td>

### 💾 Model Persistence

The best trained pipeline is serialized with `joblib`.

</td>

<td>

### 📤 Kaggle Submission

The prediction module generates a submission-ready CSV for the test dataset.

</td>

</tr>

</table>

---

# 🖥️ Project Overview

<div align="center">

<img src="assets/bpm-prediction-kfold-overview.png"
     alt="Song BPM Prediction Machine Learning Workflow"
     width="100%"/>

</div>

The visual summarizes the major components of the project:

```text
Project Overview
       +
Dataset
       +
Synthetic Data Context
       +
K-Fold Validation
       +
Prediction Workflow
       +
Submission
```

---

# 🧬 Dataset

According to the competition description, the training and test datasets were generated from a **deep-learning model trained on the BPM Prediction Challenge dataset**.

The generated feature distributions are intended to resemble the original dataset while not being exactly identical.

This makes the challenge suitable for experimenting with:

- Feature engineering
- Regression algorithms
- Cross-validation
- Model comparison
- Hyperparameter optimization
- Visualization
- Ensemble methods

---

# 🧪 Synthetic Data

Synthetic competition data provides a useful middle ground:

```text
Real-World Dataset
       │
       ▼
Deep Learning Generator
       │
       ▼
Synthetic Samples
       │
       ▼
Realistic Feature Distribution
       │
       ▼
Machine Learning Competition
```

The competition description also encourages exploring whether information from the original BPM dataset can improve modeling.

---

# 📦 Competition Files

## `train.csv`

Contains:

```text
Input Features
      +
BeatsPerMinute
```

`BeatsPerMinute` is the continuous ground-truth target.

---

## `test.csv`

Contains:

```text
Input Features Only
```

The model must predict:

```text
BeatsPerMinute
```

for every test row.

---

## `sample_submission.csv`

Shows the required output structure for competition submission.

Conceptually:

```text
ID / Row Identifier | BeatsPerMinute
------------------------------------
1                   | 123.45
2                   | 118.72
3                   | 132.16
...
```

---

# ⚙️ Machine Learning Pipeline

```mermaid
flowchart LR

A["🎵 Tabular Song Data"]

A --> B["📥 Load Dataset"]

B --> C["🧹 Data Validation"]

C --> D["🔬 Preprocessing"]

D --> E["🧠 Model Candidates"]

E --> RF["🌲 Random Forest"]
E --> ET["🌳 Extra Trees"]
E --> HGB["⚡ HistGradientBoosting"]

RF --> CV["🔁 K-Fold CV"]
ET --> CV
HGB --> CV

CV --> SCORE["📊 RMSE Comparison"]

SCORE --> BEST["🏆 Best Model"]

BEST --> FIT["🎯 Full-Data Training"]

FIT --> SAVE["💾 Save Pipeline"]

SAVE --> PRED["🔮 Test Prediction"]

PRED --> SUB["📤 submission.csv"]
```

---

# 🧹 Preprocessing

The project automatically separates features into:

```text
Input Dataset
     │
     ├──────────────┐
     ▼              ▼
Numeric          Categorical
Features          Features
     │              │
     ▼              ▼
Median          Most-Frequent
Imputation       Imputation
                    │
                    ▼
              Ordinal Encoding
     │              │
     └──────┬───────┘
            ▼
       ML Pipeline
```

This keeps preprocessing identical during:

```text
Training
Validation
Testing
Inference
```

---

# 🧠 Model Candidates

## 🌲 Random Forest Regressor

Random Forest combines multiple randomized decision trees.

```text
Input
 │
 ├─ Tree 1
 ├─ Tree 2
 ├─ Tree 3
 │    ...
 └─ Tree N
      │
      ▼
 Average Prediction
      │
      ▼
Predicted BPM
```

Useful characteristics include:

- Nonlinear modeling
- Robustness
- Ensemble learning
- Little preprocessing required

---

# 🌳 Extra Trees Regressor

Extra Trees introduces additional randomization during tree construction.

This can provide:

- Strong tabular baselines
- Fast ensemble predictions
- Lower variance through aggregation
- Different behavior from standard Random Forest

---

# ⚡ Histogram Gradient Boosting

Histogram Gradient Boosting builds sequential trees that improve earlier predictions.

```text
Initial Prediction
      │
      ▼
Calculate Error
      │
      ▼
Build Corrective Tree
      │
      ▼
Update Prediction
      │
      ▼
Repeat
      │
      ▼
Final BPM Estimate
```

---

# 📏 Evaluation Metric

The primary model-selection metric in the engineering pipeline is:

## RMSE — Root Mean Squared Error

Conceptually:

```text
Prediction Error
      │
      ▼
Square Errors
      │
      ▼
Average
      │
      ▼
Square Root
      │
      ▼
RMSE
```

Interpretation:

```text
Lower RMSE = Better
```

The project additionally reports:

- MAE
- R²
- Fold-to-fold RMSE variation

---

# 🔁 Cross-Validation Output

Each candidate produces results such as:

```text
Model: Random Forest

Fold 1 → RMSE
Fold 2 → RMSE
Fold 3 → RMSE
Fold 4 → RMSE
Fold 5 → RMSE
        │
        ▼
Mean RMSE
        +
RMSE Standard Deviation
```

The lowest mean RMSE becomes the selected model.

---

# 📊 Generated Outputs

Training generates:

```text
outputs/
│
├── cv_results.csv
├── model_summary.json
├── oof_predictions.csv
├── target_distribution.png
├── actual_vs_predicted.png
├── residuals.png
└── model_comparison.png
```

And saves the best model to:

```text
models/best_bpm_regressor.joblib
```

---

# 📈 Out-of-Fold Predictions

OOF predictions are generated only when each observation belongs to a validation fold.

```text
Observation
    │
    ▼
Model did NOT train on it
    │
    ▼
Validation Prediction
    │
    ▼
OOF Prediction
```

This makes the resulting diagnostic plots more meaningful than predictions obtained directly from the model's training rows.

---

# 📁 Repository Structure

```text
Song-BPM-Prediction-KFold-ML/
│
├── .github/
│   └── workflows/
│       └── bootstrap-project.yml
│
├── assets/
│   ├── bpm-prediction-kfold-hero.png
│   ├── bpm-prediction-kfold-overview.png
│   └── .gitkeep
│
├── data/
│   └── .gitkeep
│
├── models/
│   └── .gitkeep
│
├── notebooks/
│   └── beats_per_minute_kfold.ipynb
│
├── outputs/
│   └── .gitkeep
│
├── src/
│   └── song_bpm/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── models.py
│       ├── cross_validation.py
│       ├── visualize.py
│       ├── train.py
│       └── predict.py
│
├── tests/
│   ├── test_data.py
│   └── test_cross_validation.py
│
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

# 🛠️ Technology Stack

<div align="center">

| Technology | Purpose |
|---|---|
| 🐍 **Python** | Core development |
| 🤖 **Scikit-learn** | Regression & validation |
| 🐼 **Pandas** | Data processing |
| 🔢 **NumPy** | Numerical computation |
| 📈 **Matplotlib** | Visualization |
| 🔁 **K-Fold** | Cross-validation |
| 💾 **Joblib** | Pipeline persistence |
| 📓 **Jupyter** | Original experimentation |
| ☁️ **Kaggle** | Competition environment |

</div>

---

# 🚀 Getting Started

## 1️⃣ Clone

```bash
git clone https://github.com/Hamza-code-hub/Song-BPM-Prediction-KFold-ML.git

cd Song-BPM-Prediction-KFold-ML
```

If the repository still has its old name, use its current clone URL until renaming it.

---

# 2️⃣ Create Environment

### Windows

```powershell
python -m venv .venv

.venv\Scripts\Activate.ps1
```

### Linux / macOS

```bash
python3 -m venv .venv

source .venv/bin/activate
```

---

# 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt

pip install -e .
```

---

# 4️⃣ Add Dataset

Place the competition files inside:

```text
data/
```

Recommended:

```text
data/
├── train.csv
├── test.csv
└── sample_submission.csv
```

---

# 🏋️ Train & Cross-Validate

Run:

```bash
bpm-train \
  --data data/train.csv
```

or:

```bash
python -m song_bpm.train \
  --data data/train.csv
```

The default target is:

```text
BeatsPerMinute
```

---

## Change Number of Folds

For 10-fold cross-validation:

```bash
bpm-train \
  --data data/train.csv \
  --folds 10
```

---

# 🔮 Generate Test Predictions

After training:

```bash
bpm-predict \
  --test data/test.csv \
  --output outputs/submission.csv
```

or:

```bash
python -m song_bpm.predict \
  --test data/test.csv \
  --output outputs/submission.csv
```

---

# 📤 Submission

Output:

```text
outputs/submission.csv
```

The prediction script preserves the detected test-row identifier when present and adds:

```text
BeatsPerMinute
```

as the prediction column.

---

# 🧪 Tests

Run:

```bash
pytest -q
```

Current tests verify:

```text
Feature / Target Splitting
        +
ID Column Handling
        +
K-Fold Execution
        +
OOF Prediction Coverage
```

---

# 📓 Original Notebook

The original project notebook is preserved under:

```text
notebooks/beats_per_minute_kfold.ipynb
```

This keeps the original experimentation separate from the reusable implementation.

```text
Notebook
   │
   └── Exploration

src/song_bpm/
   │
   └── Reusable Engineering
```

---

# 🧪 Experiment Ideas

The project can be extended with:

### Gradient Boosting

- XGBoost
- LightGBM
- CatBoost

### Hyperparameter Search

- GridSearchCV
- RandomizedSearchCV
- Optuna

### Ensembles

```text
Random Forest
      +
Extra Trees
      +
Gradient Boosting
      │
      ▼
Weighted Ensemble
      │
      ▼
BPM Prediction
```

### Feature Engineering

Potential experiments include:

- Interaction features
- Polynomial transformations
- Feature selection
- PCA
- Distribution transforms
- Domain-informed musical features

---

# 🗺️ Roadmap

## ✅ Current Engineering Version

- [x] Dataset loading
- [x] Automatic ID detection
- [x] Numeric preprocessing
- [x] Categorical preprocessing
- [x] Missing-value handling
- [x] K-Fold Cross-Validation
- [x] Random Forest
- [x] Extra Trees
- [x] Histogram Gradient Boosting
- [x] RMSE
- [x] MAE
- [x] R²
- [x] Out-of-fold predictions
- [x] Model comparison
- [x] Automatic best-model selection
- [x] Model persistence
- [x] Submission generation
- [x] Automated tests

## 🚀 Next

- [ ] LightGBM
- [ ] XGBoost
- [ ] CatBoost
- [ ] Optuna
- [ ] Feature selection
- [ ] Blending
- [ ] Stacking
- [ ] SHAP explanations
- [ ] MLflow
- [ ] Experiment tracking
- [ ] CI training tests
- [ ] Interactive Streamlit demo

---

# ⚠️ Disclaimer

This repository is intended for:

- Machine-learning education
- Kaggle experimentation
- Data-science research
- Portfolio demonstration

The expanded modular implementation is a professional engineering version built around the regression objective and dataset description of the original notebook.

The original notebook remains preserved for comparison and reproducibility.

---

# 👨‍💻 Author

<div align="center">

### Muhammad Hamza

**AI Developer • Machine Learning • Data Science**

<br>

[![GitHub](https://img.shields.io/badge/GitHub-Hamza--code--hub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Hamza-code-hub)

</div>

---

<div align="center">

# 🎵 Song BPM Prediction

## Data → Cross-Validation → Model Selection → BPM

### Python × Scikit-learn × K-Fold ML

<br>

![Python](https://img.shields.io/badge/Python-ML-3776AB?style=flat-square&logo=python&logoColor=white)
![KFold](https://img.shields.io/badge/Validation-K--Fold-7C3AED?style=flat-square)
![Regression](https://img.shields.io/badge/Task-Regression-2563EB?style=flat-square)
![Kaggle](https://img.shields.io/badge/Platform-Kaggle-20BEFF?style=flat-square&logo=kaggle&logoColor=white)

<br>

### 🎧 Features → 🔁 Validate → 🧠 Learn → 🎵 Predict BPM

<br>

**Building robust regression models through reproducible cross-validation.**

<br>

⭐ If this project helps your learning or experimentation, consider starring the repository.

</div>
