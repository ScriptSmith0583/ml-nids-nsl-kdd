# ML-Based Network Intrusion Detection System (NIDS)

An end-to-end machine learning project that classifies network connection records from **NSL-KDD** as **Normal** or **Attack**, wrapped in an interactive **Streamlit** dashboard.

![Streamlit NIDS Dashboard](dashboard_screenshot.png)

## Project Overview
- **Pipeline:** `ColumnTransformer` (`StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`) paired with a 100-tree `RandomForestClassifier` inside a single serialized `Pipeline` (`model.pkl`).
- **Dataset:** NSL-KDD (125,973 train / 22,544 test records; 40 usable features after dropping `difficulty_level` and constant `num_outbound_cmds`). Download `KDDTrain+.txt` and `KDDTest+.txt` separately from Kaggle (`hassan06/nslkdd`) or Zenodo (`17424143`).

## Model Comparison (`KDDTest+`)
| Model | Accuracy | Precision | Recall | F1-Score | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dummy (Baseline) | 0.5692 | 0.5692 | 1.0000 | 0.7255 | 1.0000 |
| Logistic Regression | 0.7423 | 0.9023 | 0.6122 | 0.7295 | 0.0858 |
| Random Forest | 0.7761 | 0.9691 | 0.6268 | 0.7613 | 0.0264 |


*Note: `KDDTest+` includes attack subtypes absent from `KDDTrain+`, so Recall and False Positive Rate (FPR) tell you more than accuracy alone.*

## Key Visuals
| Confusion Matrix | Top Feature Importances |
| :---: | :---: |
| ![Confusion Matrix](confusion_matrix.png) | ![Feature Importances](feature_importances.png) |

## Run Locally
```bash
git clone [https://github.com/](https://github.com/)[ScriptSmith0583/ml-nids-nsl-kdd.git
cd ml-nids-nsl-kdd
python -m venv ids_env
source ids_env/bin/activate      # Windows PowerShell: .\ids_env\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
Upload `sample_test.csv` in the app to inspect predictions, filter Normal vs. Attack rows, and export labeled results.

## Disclaimer
Educational project trained offline on public benchmark CSV data — not intended for live production network defense.
