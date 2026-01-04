# BMD Fracture Risk Prediction System

A comprehensive machine learning system for predicting hip fracture risk using Bone Mineral Density (BMD) data and medical imaging. This project implements multiple models including traditional machine learning algorithms and advanced multimodal deep learning approaches.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Models](#models)
- [Requirements](#requirements)
- [Dataset](#dataset)

## 🎯 Overview

This project aims to predict the probability of hip fractures in patients using:
- **Clinical Data**: Age, weight, height, waiting time, BMD values, sex, and medication
- **Medical Imaging**: X-ray images (in multimodal approach)
- **Multiple ML Models**: Random Forest, Logistic Regression, KNN, Neural Networks, and Multimodal Deep Learning

The system provides user-friendly web interfaces built with Gradio for easy interaction and model comparison.

## ✨ Features

- **Multiple Model Implementations**:
  - Random Forest Classifier
  - Logistic Regression
  - K-Nearest Neighbors (KNN)
  - Neural Networks (feedforward)
  - Multimodal Deep Learning (VGG16 + Clinical Data)

- **Interactive Web Interfaces**:
  - Clinical data-based prediction
  - Multimodal prediction (image + clinical data)
  - Model performance comparison dashboard

- **Comprehensive Analysis**:
  - Model evaluation metrics (Accuracy, Precision, Recall, F1-score)
  - Visual performance comparisons
  - Training notebooks for individual models

## 🚀 Installation

1. Clone or download this repository

2. Install required dependencies:
```bash
pip install pandas numpy scikit-learn tensorflow gradio matplotlib
```

Or install from requirements (if available):
```bash
pip install -r requirements.txt
```

3. Ensure the `bmd.csv` dataset is in the project directory

## 💻 Usage

### 1. Traditional ML Application (`bmd_appnorm.py`)

Predicts fracture risk using clinical data with Random Forest or Neural Network:

```bash
python bmd_appnorm.py
```

**Features:**
- Input: Age, Weight, Height, Waiting Time, BMD Value, Sex, Medication
- Models: Random Forest or Neural Network
- Output: Fracture probability percentage

### 2. Multimodal Deep Learning Application (`bmd_appDL.py`)

Advanced prediction combining X-ray images with clinical data:

```bash
python bmd_appDL.py
```

**Features:**
- Input: X-ray image + Clinical data (Age, Weight, Height, Waiting Time, BMD Value)
- Models: Random Forest (clinical only) or Multimodal DL (VGG16 + Clinical)
- Output: Fracture probability percentage

**Note**: For the multimodal model, X-ray images should be provided. The Random Forest option works with clinical data only.

### 3. Model Performance Dashboard (`perform.py`)

Compare performance of Random Forest, Logistic Regression, and KNN:

```bash
python perform.py
```

**Features:**
- Visual comparison with pie charts and bar charts
- Performance metrics table
- Interactive dashboard

### 4. Jupyter Notebooks

Explore individual model implementations:
- `BMD-KNN.ipynb`: K-Nearest Neighbors implementation
- `BMD-Logistic Regression.ipynb`: Logistic Regression implementation
- `BMD-RandomForest.ipynb`: Random Forest implementation

## 📁 Project Structure

```
Mini proj/
│
├── bmd_appDL.py              # Multimodal Deep Learning app (VGG16 + Clinical)
├── bmd_appnorm.py            # Traditional ML app (RF + Neural Network)
├── perform.py                # Model performance comparison dashboard
├── Compare.py                # Additional comparison utilities
│
├── BMD-KNN.ipynb            # KNN model notebook
├── BMD-Logistic Regression.ipynb  # Logistic Regression notebook
├── BMD-RandomForest.ipynb   # Random Forest notebook
│
├── bmd.csv                  # Main dataset
│
└── README.md                # This file
```

## 🤖 Models

### Traditional Machine Learning Models

1. **Random Forest Classifier**
   - Ensemble method with 100 trees
   - Works on clinical features
   - Fast inference, good interpretability

2. **Logistic Regression**
   - Linear classification model
   - Provides probability estimates
   - Baseline model for comparison

3. **K-Nearest Neighbors (KNN)**
   - Instance-based learning
   - Uses 25 neighbors
   - Non-parametric approach

4. **Neural Network (Feedforward)**
   - Architecture: Dense(16) → Dense(8) → Dense(1)
   - Activation: ReLU (hidden), Sigmoid (output)
   - Optimizer: Adam

### Advanced Deep Learning Model

5. **Multimodal Deep Learning Model**
   - **Image Branch**: 
     - VGG16 pre-trained on ImageNet (frozen)
     - Global Average Pooling for feature extraction
   - **Clinical Branch**: 
     - Dense layer (32 units, ReLU activation)
   - **Fusion**: 
     - Concatenation of image and clinical features
     - Dense layers (64 units → 1 output, Sigmoid)
   - **Loss**: Binary cross-entropy
   - **Optimizer**: Adam

## 📊 Dataset

The project uses `bmd.csv` containing:
- **Clinical Features**: age, weight_kg, height_cm, waiting_time, bmd, sex, medication
- **Target Variable**: fracture (binary: 'fracture' or 'no fracture')
- **Patient IDs**: Unique identifier for each patient

## 📦 Requirements

### Core Dependencies
- `pandas` - Data manipulation and analysis
- `numpy` - Numerical computing
- `scikit-learn` - Machine learning algorithms
- `tensorflow` - Deep learning framework
- `gradio` - Web interface creation
- `matplotlib` - Visualization

### Optional
- `jupyter` - For running notebooks
- `Pillow` - Image processing (for multimodal model)

## 🔧 Model Training

The multimodal deep learning model includes a training function (`train_multimodal_model`) that requires:
- A directory of X-ray images organized by class
- Corresponding clinical data
- Proper image-label alignment

**Note**: The current implementation loads pre-trained/scaled models. For full training, ensure you have a properly organized image dataset.

## 📝 Notes

- The multimodal model requires X-ray images for predictions (except when using Random Forest mode)
- All clinical features are standardized using StandardScaler
- Images are resized to 224×224 pixels for the VGG16 model
- Random state is set for reproducibility in some models

## 🤝 Contributing

Feel free to explore, modify, and extend this project for research or educational purposes.

## 📄 License

This project is provided as-is for educational and research purposes.

---

**Author**: BMD Fracture Risk Prediction Project  
**Last Updated**: 2024

