"""
generate_data.py — Synthetic medical image data generator
Simulates chest X-ray features for Pneumonia vs Normal classification
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification


def generate_medical_data(n_samples=3000, random_state=42):
    np.random.seed(random_state)

    X, y = make_classification(
        n_samples=n_samples,
        n_features=20,
        n_informative=12,
        n_redundant=4,
        n_classes=3,
        n_clusters_per_class=1,
        weights=[0.5, 0.3, 0.2],
        random_state=random_state
    )

    feature_names = [
        "mean_intensity", "std_intensity", "contrast", "correlation",
        "energy", "homogeneity", "entropy", "kurtosis",
        "skewness", "edge_density", "texture_coarseness", "brightness",
        "sharpness", "noise_level", "lung_opacity", "infiltrate_score",
        "consolidation", "air_bronchogram", "pleural_effusion", "cardiomegaly"
    ]

    df = pd.DataFrame(X, columns=feature_names)
    label_map = {0: "Normal", 1: "Pneumonia", 2: "COVID-19"}
    df["diagnosis"] = [label_map[i] for i in y]
    df["patient_age"] = np.random.randint(18, 85, n_samples)
    df["patient_gender"] = np.random.choice(["Male", "Female"], n_samples)
    df["image_quality"] = np.random.choice(["Good", "Fair", "Poor"], n_samples, p=[0.7, 0.2, 0.1])

    return df


if __name__ == "__main__":
    df = generate_medical_data()
    print(f"Dataset shape: {df.shape}")
    print(df["diagnosis"].value_counts())
    print(df.head())
