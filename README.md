# Physics-Informed ML Surrogate for Non-Isothermal Chemical Reactor Yield

A physics-informed machine learning pipeline developed for the **Fugacity Chemical Engineering ML Competition** (IIT Kharagpur). The objective is to predict the overall yield of a non-linear, non-isothermal continuous-flow reactor from severely limited experimental data ($n = 150$) under a single-submission constraint.

By embedding a closed-form first-order $A \to B \to C$ Arrhenius kinetic surrogate inside a strictly leak-safe cross-validation loop, this pipeline reduces CatBoost pooled Out-of-Fold (OOF) RMSE from **21.52** (raw features) to **$16.63 \pm 1.10$**.

---

## Problem Statement & Dataset

A continuous-flow reactor operates a competing series-parallel reaction network:
- **Desired reaction:** $A \to B$ (rate constant $k_1$)
- **Side reaction:** $B \to C$ (rate constant $k_2$)

Because operating conditions that accelerate $A \to B$ also accelerate over-conversion of $B \to C$, the yield surface is highly non-linear and bimodal.

- **Inputs (5 raw features):** `flow_rate_L_min`, `concentration_mol_L`, `inlet_temperature_K`, `length_m`, `jacket_temperature_K`
- **Target:** `overall_yield` (percentage yield of product B, ranging from `0.000` to `99.971`, with an exact-zero floor on 25% of training rows)
- **Dataset Size:** 150 labeled training rows, 50 unlabeled test rows
- **Evaluation Metric:** Root Mean Squared Error (RMSE)

---

## Key Results

All final comparisons use a frozen **5-seed $\times$ 10-fold pooled OOF RMSE** protocol to prevent single-split variance and equal-fold-weighting bias.

| Model / Stage | Features | Pooled OOF RMSE |
| :--- | :--- | :---: |
| Linear Regression (Baseline) | 5 Raw | 30.311* |
| Default CatBoost (Baseline) | 5 Raw | 21.519* |
| Tuned CatBoost (Raw Only) | 5 Raw | 19.96 |
| Tuned ExtraTrees | 8 Physics-Informed | $18.80 \pm 1.34$ |
| Tuned XGBoost | 8 Physics-Informed | $18.47 \pm 1.13$ |
| Tuned LightGBM | 8 Physics-Informed | $18.38 \pm 0.94$ |
| Tuned CatBoost (Full Set) | 17 Physics-Informed | $16.90 \pm 1.03$ |
| **Final CatBoost (Champion)** | **8 Physics-Informed** | **$16.630 \pm 1.100$** |
| **Final CatBoost + OOF-Validated Clipping** | **8 Physics-Informed** | **16.617** |

*\*Single 10-fold pooled OOF baseline.*

---

## Methodology

### 1. Physics-Informed Feature Engineering
Rather than relying solely on tree splits over raw operating variables, three domain-grounded features were engineered:
- **Residence Time Proxy:** $\tau = \frac{\text{length\_m}}{\text{flow\_rate\_L\_min}}$
- **Effective Thermal State:** $T_{\text{avg}} = \frac{\text{inlet\_temperature\_K} + \text{jacket\_temperature\_K}}{2}$ (selected over inlet or jacket temperature alone; won 10/10 folds in nested re-selection)
- **Kinetic Surrogate (`physics_pred`):** A 4-parameter closed-form plug-flow reactor yield equation with Arrhenius rate constants, fit via non-linear least squares (`scipy.optimize.least_squares`):

$$Y_B = 100 \cdot \frac{k_1}{k_2 - k_1}\left(e^{-k_1 \tau} - e^{-k_2 \tau}\right), \quad k_i = \exp\left(a_i + \frac{b_i}{T_{\text{avg}}}\right)$$

### 2. Leakage-Safe Validation & Negative-Control Audit
Because `physics_pred` is fit using the target variable `overall_yield`, its 4 parameters $(a_1, b_1, a_2, b_2)$ are fit **strictly inside each training fold** and frozen before transforming the validation fold.

To verify zero target leakage:
- **Shuffled-Target Negative Control:** Fitting `physics_pred` on permuted training targets while training CatBoost on real targets degraded RMSE from `17.197` to `18.977`.
- **Full Target-Shuffle Sanity Check:** Permuting all targets yielded RMSEs of `39.0-42.9` across all tree models (worse than the naive mean predictor at `38.30`).

### 3. Feature Ablation & Principled Rejections
- **Minimal 8-Feature Set:** Ablation showed that dropping 9 extra engineered ratios/interactions improved tuned CatBoost RMSE from `16.90` (17 features) to `16.63` (8 features: 5 raw + `tau` + `T_avg` + `physics_pred`).
- **Ensembling Rejected:** OOF predictions across tuned CatBoost, LightGBM, XGBoost, and ExtraTrees showed `0.97-0.98` prediction correlation and `0.90-0.94` residual correlation. Non-negative least squares (NNLS) assigned `1.0` weight to CatBoost, and every equal-weight blend degraded 5-seed OOF RMSE (`17.2-17.5` vs `16.63`).
- **Hard Temperature Threshold Rejected:** A tempting univariate cutoff (`jacket_temperature_K > 437.1 K`) was rejected after 200-resample bootstrapping revealed severe instability ($468\text{ K} \pm 43\text{ K}$) caused by confounding with `inlet_temperature_K`.

### 4. Diagnostics & Post-Processing
- **Error Analysis:** Stratified 5-seed OOF diagnostics identified high-yield shrinkage bias (`+12.66` bias for $y > 75$ vs `-7.60` for $y < 25$), a known small-data tree-ensemble limitation.
- **Distribution Shift Check:** Standardized nearest-neighbor distances confirmed the test set lies within the training support (only 2/50 test points beyond the 95th percentile of train-train distances).
- **Clipping:** Clipping slightly negative predictions to `0.000` was validated strictly on 5-seed OOF predictions (`16.6297` $\to$ `16.6171`) before applying to test predictions.

---

## Repository Structure

```text
.
├── Fugacity_Solution.ipynb   # End-to-end research journey, validation audits, and final training pipeline
├── train_dataset.csv         # 150 labeled training samples (if included)
├── test_dataset.csv          # 50 unlabeled test samples (if included)
├── submission.csv            # Final verified predictions (50 rows)
└── README.md
```

---

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install numpy pandas matplotlib scipy scikit-learn catboost lightgbm xgboost
   ```
2. **Run the notebook:**
   Place `train_dataset.csv` and `test_dataset.csv` in the working directory and run `Fugacity_Solution.ipynb` top-to-bottom. The final section trains the frozen CatBoost champion on all 150 rows and exports `submission.csv`.

---

## Tech Stack
- **Modeling:** CatBoost, LightGBM, XGBoost, Scikit-Learn
- **Scientific Computing:** SciPy (`least_squares`, `nnls`, `cdist`), NumPy, Pandas
- **Visualization:** Matplotlib