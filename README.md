# Machine Failure Prediction — Stacking Classifier

## 📌 Overview
This project implements an **end-to-end machine learning pipeline** for predicting machine failures in advance using sensor data.  
The solution uses a **Stacking Classifier** in scikit-learn combining:
- `HistGradientBoostingClassifier` (tree-based boosting, handles non-linearities well)
- `ExtraTreesClassifier` (ensemble of randomized decision trees)
- `LogisticRegression` as the meta learner for blending outputs.

The goal is to identify potential failures early and enable predictive maintenance, reducing downtime and maintenance costs.

---

## 📂 Dataset

**Filename:** `data.csv`

| Feature       | Description |
|---------------|-------------|
| **footfall**  | Number of people or objects passing by the machine |
| **tempMode**  | Machine’s temperature mode/setting |
| **AQ**        | Air quality index near the machine |
| **USS**       | Ultrasonic sensor reading (proximity) |
| **CS**        | Current sensor reading (electrical current usage) |
| **VOC**       | Volatile organic compounds level |
| **RP**        | Rotational position/RPM of machine parts |
| **IP**        | Input pressure |
| **Temperature** | Operating temperature of the machine |
| **fail**      | **Target** — 1 if failure occurred, 0 otherwise |

---

## 🛠 Tech Stack
- **Language:** Python 3.10+
- **Libraries:** `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `joblib`
- **Modeling:** Stacking Classifier (HGB + ExtraTrees → Logistic Regression)
- **Preprocessing:**
  - Numeric: Median imputation + StandardScaler
  - Categorical: Mode imputation + OneHotEncoding + QuantileTransformer

---

## 🚀 How It Works

### 1️⃣ Data Loading & Splitting
- Loads `data.csv`
- Splits into train/test sets (75% / 25%) with stratification on the target

### 2️⃣ Preprocessing
- Numeric features scaled, categorical features one-hot encoded
- All transformations handled via `Pipeline` + `ColumnTransformer`

### 3️⃣ Model
- **Base models:**
  - `HistGradientBoostingClassifier`: robust gradient boosting algorithm from scikit-learn
  - `ExtraTreesClassifier`: randomized decision trees to capture complex interactions
- **Meta model:**
  - `LogisticRegression` (balanced class weights) for blending

### 4️⃣ Training
- Trains on the processed training set
- Uses cross-validation internally in the stacking meta-learning phase

### 5️⃣ Evaluation
- Metrics: ROC-AUC, PR-AUC, Precision, Recall, F1-score
- Plots:
  - ROC Curve
  - Precision-Recall Curve
  - Confusion Matrix
- Feature Importance via **Permutation Importance**

---

## 📊 Results

**ROC-AUC:** `0.9774`  
**PR-AUC:** `0.9691`  

**Classification Report @ threshold = 0.5**
| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| **0 (No Fail)** | 0.9389 | 0.8913 | 0.9145 | 138 |
| **1 (Fail)**    | 0.8571 | 0.9184 | 0.8867 | 98 |
| **Accuracy**    | -      | -      | **0.9025** | 236 |
| **Macro Avg**   | 0.8980 | 0.9048 | 0.9006 | 236 |
| **Weighted Avg**| 0.9050 | 0.9025 | 0.9030 | 236 |

📌 **Insights:**
- The model is well-balanced between **precision** and **recall**.
- High ROC-AUC and PR-AUC indicate strong separability between failure and non-failure cases.
- Recall for failures (`1`) is high, which is critical for predictive maintenance (catching failures early).

---

## 📈 Example Plots
The following are generated during evaluation:
- **ROC Curve** (`outputs/roc.png`)
- **Precision-Recall Curve** (`outputs/pr.png`)
- **Confusion Matrix** (`outputs/confusion_matrix.png`)
- **Feature Importances** via permutation importance (`outputs/perm_importance.csv`)

---

## 📦 Installation & Usage

```bash
# 1️⃣ Create environment
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate

# 2️⃣ Install dependencies
pip install -r requirements.txt

# 3️⃣ Run training & evaluation
python main.py
