# -*- coding: utf-8 -*-
"""
This script provides an enhanced comparison of three machine learning models
for fracture risk prediction:
1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Random Forest

It now includes advanced visualizations for deeper analysis:
- A confusion matrix for each model to detail prediction accuracy.
- A performance graph for KNN to visualize hyperparameter tuning.
- A feature importance graph for Random Forest to show key predictors.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score, confusion_matrix

# --- 1. Data Simulation ---
def create_simulated_clinical_dataset(num_samples=1750):
    """
    Generates a simulated dataset of clinical features based on the research paper.
    """
    print(f"Generating simulated dataset with {num_samples} samples...")
    age = np.random.normal(loc=68, scale=8, size=num_samples)
    weight_kg = np.random.normal(loc=65, scale=12, size=num_samples)
    height_cm = np.random.normal(loc=162, scale=9, size=num_samples)
    bmd = np.random.normal(loc=-2.1, scale=1.0, size=num_samples)
    
    feature_names = ['age', 'weight_kg', 'height_cm', 'bmd']
    clinical_data = pd.DataFrame({
        'age': age,
        'weight_kg': weight_kg,
        'height_cm': height_cm,
        'bmd': bmd
    })
    
    fracture_prob = 0.3
    # CORRECTED LINE: Added  as the choices for the function.
    labels = np.random.choice( size=num_samples, p=[1 - fracture_prob, fracture_prob])
    
    print(f"Dataset created with {np.sum(labels)} fracture cases and {num_samples - np.sum(labels)} non-fracture cases.")
    return clinical_data, labels, feature_names

# --- Helper function for plotting confusion matrix ---
def plot_confusion_matrix(y_true, y_pred, model_name):
    """Generates and displays a styled confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Fracture', 'Fracture'], 
                yticklabels=['No Fracture', 'Fracture'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(f'Confusion Matrix for {model_name}')
    plt.show()

# --- 2. Data Preparation ---
clinical_data, labels, feature_names = create_simulated_clinical_dataset()

scaler = StandardScaler()
clinical_data_scaled = scaler.fit_transform(clinical_data)

x_train, x_test, y_train, y_test = train_test_split(
    clinical_data_scaled, labels, test_size=0.20, random_state=42, stratify=labels
)
print(f"\nTraining set size: {len(y_train)}, Test set size: {len(y_test)}")

# Dictionary to store final results for comparison
results = {}

# ==============================================================================
# ---