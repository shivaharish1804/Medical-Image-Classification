# Medical Image Classification

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Model](https://img.shields.io/badge/Model-XGBoost-green)
![Domain](https://img.shields.io/badge/Domain-Medical%20Imaging-red)
![Streamlit](https://img.shields.io/badge/App-Streamlit-orange)

> Classify chest X-ray images as **Normal**, **Pneumonia**, or **COVID-19** using Machine Learning with an interactive Streamlit web app.

---

## The Problem

Chest X-ray interpretation is a critical but time-consuming clinical task. Radiologists must analyze dozens of images daily, and diagnostic errors can have serious consequences. Automated classification tools can assist clinicians by:

- Providing a **second opinion** on ambiguous cases
- **Prioritizing** high-risk patients for urgent review
- Reducing **diagnostic turnaround time** in resource-limited settings

---

## Solution

A multi-class classification pipeline trained on chest X-ray image features, comparing 4 ML models and deploying the best one as an interactive web application.

---

## Project Structure

```
medical_image_classification/
├── app/
│   └── app.py                  ← Streamlit web application
├── notebooks/
│   └── medical_image_classification.ipynb  ← Full ML pipeline
├── src/
│   └── generate_data.py        ← Data generation script
├── models/                     ← Saved model files (generated)
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── label_encoder.pkl
│   ├── feature_names.pkl
│   ├── eda_plots.png
│   ├── model_evaluation.png
│   └── feature_importance.png
├── data/                       ← Dataset (generated)
│   └── medical_data.csv
├── requirements.txt
└── README.md
```

---

## Models Compared

| Model | Description |
|-------|-------------|
| Logistic Regression | Baseline linear classifier |
| Random Forest | Ensemble of decision trees |
| Gradient Boosting | Sequential boosting ensemble |
| XGBoost | Optimized gradient boosting |

---

## Key Features

- **Multi-class classification** — Normal, Pneumonia, COVID-19
- **Feature importance** analysis using Random Forest
- **Confusion matrix** visualization
- **Interactive Streamlit app** with real-time predictions
- **Confidence scores** with clinical risk levels

---

## How to Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Train the model
```bash
jupyter notebook notebooks/medical_image_classification.ipynb
```
Click **Kernel → Restart & Run All** and wait for all cells to finish.

### Step 3 — Launch the app
```bash
streamlit run app/app.py
```

Open `http://localhost:8501` in your browser.

---

## Results

| Model | Accuracy |
|-------|----------|
| Logistic Regression | — |
| Random Forest | — |
| Gradient Boosting | — |
| XGBoost | — |

> Fill in after running the notebook.

---

## Tech Stack

- **Python 3.10+**
- **scikit-learn** — ML models & preprocessing
- **XGBoost** — Best performing classifier
- **Streamlit** — Interactive web app
- **Matplotlib / Seaborn** — Visualizations
- **Joblib** — Model serialization

---

## Internship Details

- **Intern ID:** CITS6178
- **Organization:** Codtech IT Solutions Private Limited
- **Domain:** Artificial Intelligence & Machine Learning
- **Project:** Medical Image Classification
