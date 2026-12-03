# Mushroom Edibility Classifier

An end-to-end `scikit-learn` classification pipeline predicting whether a mushroom is **edible (`e`)** or **poisonous (`p`)** based on its physical attributes, achieving **95% accuracy** on an unseen test set.

---

## Project Overview

Accurately classifying mushroom edibility from limited physical measurements is a challenging, non-linear classification problem. This project builds a leak-free machine learning workflow, from exploratory data analysis and baseline benchmarking to systematic hyperparameter tuning and controlled outlier experiments.

### Dataset
Based on a modified version of the [UCI Mushroom Classification dataset on Kaggle](https://www.kaggle.com/datasets/uciml/mushroom-classification/data), containing **39,084 samples** and **7 predictive features** (after dropping the irrelevant database registry `date` column):

* **Numerical (3):** `cap-diameter`, `stem-height`, `stem-width`
* **Categorical (4):** `cap-shape`, `cap-color`, `has-ring`, `ring-type`
* **Target:** `class` - `e` (edible) or `p` (poisonous)

---

## Methodology

1. **Exploratory Data Analysis (EDA):** Inspected class balance, numerical distributions, and missing values (`ring-type`: ~4.07%, `cap-diameter`: 1 row).
2. **Leak-Free Preprocessing Pipeline:** Encapsulated imputation (`SimpleImputer`), scaling (`StandardScaler`, `RobustScaler`, `MinMaxScaler`), and categorical encoding (`OneHotEncoder` / `OrdinalEncoder`) inside a `scikit-learn` `ColumnTransformer` + `Pipeline`.
3. **Baseline Benchmarking:** Evaluated 6 classification algorithms using 5-fold `StratifiedKFold` cross-validation on an 80/20 stratified train-test split.
4. **Hyperparameter Tuning:** Tuned the top two models (**k-NN** and **Random Forest**) via `GridSearchCV`.
5. **Outlier Handling (A/B Test):** Tested whether replacing extreme numerical values outside `[Q1 - 3*IQR, Q3 + 3*IQR]` with `NaN` prior to imputation improved k-NN accuracy. Since CV accuracy dropped (`0.9554` -> `0.9528`), IQR filtering was discarded. This confirmed that extreme dimensions represent genuine species traits rather than noise.
6. **Final Evaluation:** Validated the winning model on the held-out 20% test set (7,817 samples) using a classification report and confusion matrix.

---

## Results

### Baseline Model Comparison (5-Fold CV Accuracy)

| Model | Train Mean | CV Mean | CV Std |
| :--- | :---: | :---: | :---: |
| Random Forest | 1.0000 | 0.9524 | 0.0014 |
| k-NN (`k=15`) | 0.9567 | 0.9505 | 0.0026 |
| HistGradientBoosting | 0.9380 | 0.9263 | 0.0042 |
| Decision Tree (unconstrained) | 1.0000 | 0.9241 | 0.0016 |
| Logistic Regression | 0.6867 | 0.6850 | 0.0032 |
| Decision Tree (`max_depth=6`) | 0.6885 | 0.6849 | 0.0052 |

### Hyperparameter Tuning & Test Performance

* **Tuned Random Forest (5-Fold CV):** `0.9540` (`n_estimators=150`, `max_features='sqrt'`, One-Hot encoded)
* **Tuned k-NN (5-Fold CV -- Winner):** **`0.9554`** (`n_neighbors=11`, `weights='distance'`, `MinMaxScaler`, mean imputation)
* **Final Test Accuracy (Unseen 20% Split):** **95%**
  * **Edible (`e`):** Precision `0.94` | Recall `0.95` | F1-score `0.95`
  * **Poisonous (`p`):** Precision `0.96` | Recall `0.95` | F1-score `0.96`

---

## Repository Structure

```text
mushroom-edibility-classifier/
|-- data/
|    |-- input.csv                  # Training & evaluation dataset
|-- mushroom_classification.ipynb  # The notebook containing the whole pipeline
|-- README.md                      # Project documentation
|-- requirements.txt               # Dependencies
|-- .gitignore                     # Ignored files and directories
|-- LICENSE                        # MIT License
```

---

## Quick Start

1. **Clone the repository:**
   ```bash
   git clone https://github.com/javorkristof/mushroom-edibility-classifier.git
   cd mushroom-edibility-classifier
   ```
2. **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
3. **Run the notebook:**
    ```bash
    jupyter notebook mushroom_classification.ipynb
    ```

## Tech Stack

- Language: Python 3.13

- Data & Numerics: Pandas, NumPy

- Machine Learning: Scikit-learn (Pipeline, ColumnTransformer, StratifiedKFold, GridSearchCV)

- Visualization: Matplotlib

## License

This project is licensed under the MIT License.