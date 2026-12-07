# Ethanol Blend Detection System (`E0–E20`)

**Project Title:** *Design and Development of an Ethanol Concentration Detection Device and Study of E20 Fuel Performance*  
**Subtitle:** Machine Learning-Based Ethanol Concentration Identification in Petrol

---

## 1. Overview & Scientific Scope

This project implements a complete, reproducible Machine Learning pipeline and Streamlit web dashboard for classifying petrol-ethanol fuel blends (**`E0` through `E20`**, 21 classes) from physical sensor readings corresponding to an **ESP8266 NodeMCU** hardware prototype.

### Dataset Summary (`Expanded_Dataset`)
- **Source:** `Ethanol_Blend_Dataset_E0-E20_1000_Rows.xlsx` (sheet `Expanded_Dataset`, exported untouched to `dataset/experimental_data.csv`).
- **Dimensions:** `1,000` rows × `14` columns (`999` clean rows used for modeling after excluding flagged outlier `SIM-01`).
- **Target Variable:** `Blend_Label` (`E0` to `E20`, 47–48 rows per class).
- **Data Provenance:** `25` Physical Experimental rows (`SIM-01`–`SIM-25`, 5 repeats each at `E0, E5, E10, E15, E20`; `SIM-01` excluded via `Included_In_Statistics == 'No'`) and `975` Synthetic interpolated/resampled rows (`SYN-0001`–`SYN-0975`).
- **Input Features:**
  - `MQ3_Normalized_Response_Index` (unitless, clean range `0.063 – 0.278`)
  - `Apparent_pH_Simulated` (apparent pH, clean range `5.54 – 8.50`)
  - `Temperature_C` (`25.0 °C` constant across all 1,000 rows — zero variance)
  - `Relative_Humidity_Percentage` (`50.0 %` constant across all 1,000 rows — zero variance)
- **Leakage Prevention:** `Reference_Ethanol_Percentage`, `Preparation_Batch_ID`, `Record_ID`, `Repeat_Number`, `Data_Type`, `Included_In_Statistics`, `Notes`, `Unnamed: 12`, and `Legend` are strictly excluded from model features.

---

## 2. Model Comparison & Results (21 Classes: `E0–E20`)

Models were tuned via 5-fold Stratified Cross-Validation on the 80% training split (`n=799`) and evaluated on the held-out 20% test split (`n=200`). Feature engineering (`MQ3 × pH`, `MQ3 / pH`, `MQ3²`, `pH²`) improved training CV Macro-F1 from `0.2556` to `0.2841` and was included inside the Scikit-learn `ColumnTransformer` pipeline.

| Model | CV Macro F1 | Test Accuracy | Test Macro F1 | Test Top-3 Acc | Test Within ±2% | Test MAE (% Eth) | Test ROC-AUC (OvR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Extra Trees** *(Selected)* | **0.4213** | **0.4750** | **0.4702** | 0.6750 | **0.6350** | **3.580** | **0.8389** |
| K-Nearest Neighbors | 0.4066 | 0.4600 | 0.4543 | **0.6950** | 0.6200 | 3.730 | 0.8120 |
| Random Forest | 0.3895 | 0.4000 | 0.3976 | 0.6600 | 0.5700 | 4.290 | 0.8387 |
| Decision Tree | 0.3401 | 0.3750 | 0.3665 | 0.4250 | 0.5500 | 4.375 | 0.6714 |
| XGBoost | 0.3100 | 0.3200 | 0.3224 | 0.5500 | 0.5250 | 4.570 | 0.7824 |
| Gradient Boosting | 0.2549 | 0.2550 | 0.2529 | 0.4900 | 0.4500 | 5.440 | 0.7545 |
| Support Vector Machine | 0.2402 | 0.2100 | 0.2063 | 0.4950 | 0.4600 | 5.260 | 0.7948 |
| CatBoost | 0.1998 | 0.2050 | 0.1907 | 0.4100 | 0.4000 | 5.645 | 0.7169 |
| Logistic Regression | 0.0456 | 0.0600 | 0.0311 | 0.2000 | 0.2600 | 7.195 | 0.5913 |

*(Random-chance accuracy across 21 balanced classes is `4.76%`.)*

### Optional Regression Experiment (`Reference_Ethanol_Percentage`)
- **Random Forest Regressor** achieved the lowest test error (`RMSE = 5.685%`, `MAE = 4.717%`, `R² = 0.1182`; Linear Regression `R² = 0.0000`).
- **Caveat:** Regression estimates are exploratory interpolations over largely synthetic labels and are **not** certified fuel composition measurements.

---

## 3. Project Structure

```text
Ethanol_Detection_ML/
├── .streamlit/
│   └── config.toml                  # Streamlit light theme configuration
├── assets/
│   └── ethanol_bg.jpg               # Laboratory ethanol-petrol blend background image
├── dataset/
│   └── experimental_data.csv        # Untouched Expanded_Dataset export (1,000 rows)
├── models/
│   ├── best_model.pkl               # Complete Extra Trees + ColumnTransformer pipeline
│   ├── best_regressor.pkl           # Optional Random Forest Regressor pipeline
│   └── model_metadata.json          # Class ordering, ranges, and benchmark metadata
├── outputs/
│   ├── graphs/                      # 18 EDA, evaluation, ROC/PR, SHAP & PDP figures
│   ├── eda_summary.json
│   ├── evaluation_results.json
│   ├── feature_importance.json
│   ├── group_wise_stats.csv
│   ├── model_comparison.csv
│   └── regression_comparison.csv
├── src/
│   ├── config.py
│   ├── data_analysis.py
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── model_evaluation.py
│   ├── feature_analysis.py
│   └── hardware_interface.py        # Future ESP8266 HTTP/MQTT/Serial adapter
├── app.py                           # Multi-page Streamlit Dashboard
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 4. Local Setup & Execution

```bash
cd Ethanol_Detection_ML
pip install -r requirements.txt

# 1. Run Exploratory Data Analysis & export graphs
python -m src.data_analysis

# 2. Train, tune & compare all 9 classifiers + 5 regressors
python -m src.train_model

# 3. Generate confusion matrices, ROC/PR curves & evaluation report
python -m src.model_evaluation

# 4. Run permutation importance, SHAP & partial dependence analysis
python -m src.feature_analysis

# 5. Launch the Streamlit web application
streamlit run app.py
```

---

## 5. GitHub & Streamlit Cloud Deployment

### GitHub Repository Setup
```bash
cd Ethanol_Detection_ML
git init
git add .
git commit -m "Initial commit: Ethanol Blend Detection ML pipeline and Streamlit app"
git branch -M main
git remote add origin https://github.com/<your-username>/Ethanol_Detection_ML.git
git push -u origin main
```

### Streamlit Community Cloud Deployment
1. Push `Ethanol_Detection_ML/` (including `models/best_model.pkl`, `models/model_metadata.json`, `dataset/experimental_data.csv`, and `outputs/`) to your GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch (`main`), and set **Main file path** to `app.py` (or `Ethanol_Detection_ML/app.py` if pushing the parent folder).
4. Ensure `requirements.txt` is in the same app root directory, then click **Deploy**.

---

## 6. Future ESP8266 NodeMCU Integration

`src/hardware_interface.py` provides `SensorPacket`, `parse_esp8266_json_payload()`, and `parse_serial_line()` to map incoming ESP8266 sensor frames (`ph, mq3, humidity, temperature`) directly into the model's `UI_INPUT_FEATURES` schema via HTTP JSON, MQTT, or USB Serial. Live hardware streaming is not active in this version.
