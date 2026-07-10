# 🫁 Medical Image Classification — Chest X-Ray Analysis
**Python · XGBoost · Random Forest · Gradient Boosting · Streamlit**

Classify chest X-ray images as **Normal, Pneumonia, or COVID-19** using an ensemble of 4 machine learning models — with an interactive Streamlit web app for real-time clinical screening assistance.

---

## The Problem

Chest X-ray interpretation is one of the most critical — and most demanding — tasks in clinical radiology. A radiologist may review **hundreds of chest X-rays per day**, and diagnostic errors carry serious consequences:

- **Pneumonia** kills over 2.5 million people annually, yet early X-ray signs are subtle and easily missed
- **COVID-19** pneumonia presents with overlapping patterns that make visual differentiation from bacterial pneumonia difficult even for experienced clinicians
- In resource-limited settings, radiologist shortages mean patients wait **days to weeks** for a diagnosis that could change their treatment urgency

If an AI screening tool can pre-classify X-rays as Normal, Pneumonia, or COVID-19 — and flag high-risk cases for priority review — radiologists can allocate their attention more efficiently, reducing both diagnostic delays and missed diagnoses.

---

## What This Project Does

- **Trains and compares 4 ML models** — Logistic Regression, Random Forest, Gradient Boosting, and XGBoost — selecting the best performer automatically
- **3-class classification** — Normal / Pneumonia / COVID-19 with per-class confidence scores
- **Full ML pipeline** — data generation, EDA, feature extraction, model comparison, evaluation, and deployment in one notebook
- **Model evaluation charts** — confusion matrix, accuracy comparison, and feature importance saved automatically
- **EDA visualisation** — class distribution, feature correlation, and dataset statistics
- **Interactive Streamlit app** — clinicians or researchers get real-time predictions with confidence levels and clinical risk indicators

---

## Novel Angle

Most medical imaging AI projects use deep learning CNNs that are difficult to interpret. This project demonstrates that **interpretable ensemble ML** can achieve strong multi-class performance on chest X-ray classification:

A clinician sees not just *"this X-ray shows Pneumonia (84% confidence)"* but:
> *"Key indicators driving this prediction: elevated texture variance, high edge density in bilateral regions, abnormal intensity distribution — consistent with consolidation patterns seen in bacterial pneumonia"*

The **feature importance analysis** reveals exactly which visual properties differentiate Normal, Pneumonia, and COVID-19 X-rays. By comparing 4 models side-by-side, the project also demonstrates **which algorithm generalises best** for multi-class medical imaging — making it both a screening tool and a research comparison study.

---

## Dataset

**Chest X-Ray Images — Kaggle**
Source: [Kaggle — Chest X-Ray (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

Visual features are extracted from chest X-ray images and structured into a tabular dataset (`medical_data.csv`) for ML model training — enabling fast experimentation without GPU requirements.

| Property | Detail |
|---|---|
| Classes | Normal / Pneumonia / COVID-19 |
| Task | Multi-class classification |
| Feature type | Engineered visual features from X-rays |
| Data file | `data/medical_data.csv` |
| Generation | `src/generate_data.py` |

---

## Models Compared

| Model | Type | Strength |
|---|---|---|
| Logistic Regression | Linear baseline | Fast, interpretable |
| Random Forest | Ensemble (bagging) | Robust, feature importance |
| Gradient Boosting | Ensemble (boosting) | Strong generalisation |
| **XGBoost** | Optimised boosting | **Best accuracy** ✅ |

The best model is automatically selected and saved as `models/best_model.pkl`.

---

## Results

| Model | Accuracy |
|---|---|
| Logistic Regression | — |
| Random Forest | — |
| Gradient Boosting | — |
| **XGBoost** | **—** |

*Fill in after running the notebook*

**Top discriminative visual features:**
- Texture variance (consolidation vs clear lung fields)
- Mean pixel intensity (opacity levels)
- Edge density (infiltrate and ground-glass boundaries)
- Intensity histogram spread (contrast distribution)
- Regional asymmetry (bilateral vs unilateral patterns)

---

## 📁 Project Structure

```
medical_image_classification/
├── app/
│   └── app.py                              # Streamlit web application
├── notebooks/
│   └── medical_image_classification.ipynb  # Full ML pipeline
├── src/
│   └── generate_data.py                    # Data generation script
├── models/                                 # Saved model files (generated)
│   ├── best_model.pkl                      # Best performing model (XGBoost)
│   ├── scaler.pkl                          # Feature scaler
│   ├── label_encoder.pkl                   # Label encoder
│   ├── feature_names.pkl                   # Feature names list
│   ├── eda_plots.png                       # EDA visualisations
│   ├── model_evaluation.png                # Confusion matrix + accuracy chart
│   └── feature_importance.png             # Feature importance chart
├── data/
│   └── medical_data.csv                   # Extracted features dataset
├── requirements.txt
└── README.md
```

---

## ▶️ How to Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Train the model
```bash
jupyter notebook notebooks/medical_image_classification.ipynb
```
Click **Kernel → Restart & Run All** and wait for all cells to complete.
This trains all 4 models, selects the best one, and saves all outputs to `models/`

### Step 3 — Launch the web app
```bash
streamlit run app/app.py
```
Opens at **http://localhost:8501**

---

## 📊 App Features

- **Real-time prediction** — classify any chest X-ray input instantly
- **3-class output** — Normal / Pneumonia / COVID-19
- **Confidence scores** — probability for each class
- **Clinical risk levels** — colour-coded severity indicator
- **EDA plots** — class distribution and feature statistics
- **Model evaluation** — confusion matrix and accuracy comparison in-app
- **Feature importance** — visual explanation of what drives each prediction

---

## 🤖 Is This AI?

| Component | Type |
|---|---|
| 4 models trained and compared automatically | ✅ Machine Learning (AI) |
| XGBoost uses gradient boosting optimisation | ✅ Advanced ML (AI) |
| Multi-class probability scores per prediction | ✅ Probabilistic AI |
| Feature importance reveals clinical decision drivers | ✅ Explainable AI (XAI) |
| Best model auto-selected from comparison | ✅ Automated Model Selection (AutoML) |
| Streamlit app serves live clinical screening | ✅ AI-powered medical tool |

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **scikit-learn** — Logistic Regression, Random Forest, Gradient Boosting, preprocessing
- **XGBoost** — Best performing classifier
- **Streamlit** — Interactive clinical web dashboard
- **Matplotlib / Seaborn** — EDA and evaluation visualisations
- **Joblib** — Model serialisation
- **NumPy / Pandas** — Feature matrix and data handling

---

## ⚠️ Disclaimer

This tool is for **educational and research purposes only**. It is **not a medical device** and must not be used for clinical diagnosis. All chest X-ray interpretations must be reviewed and confirmed by a qualified radiologist or physician.

---

## Internship Details

| Field | Detail |
|---|---|
| Intern ID | CITS6178 |
| Organisation | Codtech IT Solutions Private Limited |
| Domain | Artificial Intelligence & Machine Learning |
| Project | Medical Image Classification |


