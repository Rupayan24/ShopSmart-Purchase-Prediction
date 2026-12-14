# ShopSmart E-Commerce Purchase Intention Prediction

Predicting online shopper purchasing intention (`Revenue`) from session browsing behavior using a pruned **Decision Tree Classifier** on 12,330 user sessions.

---

## Problem Statement

**ShopSmart**, an e-commerce company, receives thousands of daily visitors navigating product pages, spending varying durations across site sections, and interacting differently with content. Without a reliable way to predict which sessions are likely to convert into a purchase, marketing resources are spent inefficiently and revenue opportunities are missed.

Using **12,330 unique user sessions** collected over one year across **17 behavioral, funnel, temporal, and technical features**, this project builds a supervised classification pipeline to predict whether a session ends in a purchase (`Revenue`). Because the dataset is imbalanced (~84.5% non-purchase vs. ~15.5% purchase), model effectiveness is evaluated using the **F1 Score** against a target benchmark of **0.55**.

---

## Dataset Overview

* **File:** `shop_smart_ecommerce.csv`
* **Shape:** 12,330 rows × 18 columns (17 features + 1 binary target `Revenue`)
* **Missing Values:** None (`0` nulls across all columns)

### Feature Categories

| Category | Features | Description |
| :--- | :--- | :--- |
| **Page Engagement** *(Numerical)* | `Administrative`, `Administrative_Duration`, `Informational`, `Informational_Duration`, `ProductRelated`, `ProductRelated_Duration` | Page visit counts and total time (seconds) spent across account, informational, and product pages. |
| **Funnel Metrics** *(Numerical)* | `BounceRates`, `ExitRates`, `PageValues` | Single-page bounce percentage, page exit percentage, and average monetary page value prior to conversion. |
| **Temporal Context** *(Numerical / Categorical)* | `SpecialDay`, `Month`, `Weekend` | Proximity to special shopping days (e.g., Valentine's Day, Mother's Day), visit month, and weekend indicator. |
| **Technical & Visitor** *(Categorical)* | `OperatingSystems`, `Browser`, `Region`, `TrafficType`, `VisitorType` | Visitor platform, geographic region, traffic source, and visitor type (`Returning_Visitor`, `New_Visitor`, `Other`). |
| **Target** *(Boolean)* | `Revenue` | Whether the session ended in a purchase (`True` / `False`). |

---

## Methodology & Preprocessing

1. **Exploratory Data Analysis (EDA):** Checked schema, data types, and null counts across all 12,330 records and analyzed behavioral predictors of purchase conversion.
2. **Feature Selection:** Selected 8 high-signal behavioral, funnel, and temporal predictors while excluding high-cardinality encoded technical IDs (`OperatingSystems`, `Browser`, `Region`, `TrafficType`) and low-signal administrative/informational counts:
   * **Numerical (6):** `ProductRelated`, `ProductRelated_Duration`, `BounceRates`, `ExitRates`, `PageValues`, `SpecialDay`
   * **Categorical (2):** `Month`, `VisitorType`
3. **Encoding & Splitting:**
   * Applied `OneHotEncoder(drop="first")` to `Month` and `VisitorType`.
   * Cast `Revenue` to binary integer (`0` / `1`).
   * Omitted feature scaling/normalization as Decision Trees split on individual feature thresholds and are invariant to monotonic feature scaling.
   * Split data 70% training / 30% testing (`random_state=42`).
4. **Model Optimization & Pruning:**
   * **Baseline:** Trained an unpruned `DecisionTreeClassifier()`.
   * **Pre-Pruning:** Evaluated `max_depth` values from `2` to `10` to control tree depth and reduce overfitting.
   * **Post-Pruning:** Computed `cost_complexity_pruning_path` and tuned `ccp_alpha` to selectively prune weak leaf branches while preserving high-signal conversion paths.

---

## Results & Model Comparison

| Model Stage | Configuration | Test F1 Score | vs. 0.55 Benchmark |
| :--- | :--- | :---: | :---: |
| **Baseline Decision Tree** | Unpruned (`max_depth=None`) | `0.5602` | `+0.0102` |
| **Pre-Pruned Decision Tree** | `max_depth=7`, `random_state=42` | `0.6350` | `+0.0850` |
| **Post-Pruned Decision Tree (Final)** | `ccp_alpha=0.000260`, `random_state=42` | **`0.6546`** | **`+0.1046`** |

### Key Insights
* **Top Predictors:** `PageValues` is the dominant driver of purchase conversion, supported by funnel drop-off rates (`ExitRates`, `BounceRates`) and product-browsing time (`ProductRelated_Duration`).
* **Impact of Pruning:** The unpruned tree overfit training noise (`F1 = 0.5602`). Pre-pruning at `max_depth=7` raised test F1 to `0.6350`, while **cost-complexity post-pruning (`ccp_alpha=0.000260`)** achieved the best generalization at **0.6546 F1**—surpassing the **0.55** benchmark by **+0.1046**.

---

## Tech Stack

* **Language:** Python
* **Libraries:** Pandas, Scikit-Learn, Matplotlib, Seaborn
* **Environment:** Jupyter Notebook (`ShopSmart.ipynb`)

---

## How to Run

1. Clone the repository and place `shop_smart_ecommerce.csv` in the project root directory.
2. Install dependencies:
   ```bash
   pip install pandas scikit-learn matplotlib seaborn jupyter
