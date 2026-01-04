import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
import gradio as gr
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Load data
bmd = pd.read_csv("bmd.csv")

# Preprocessing
bmd['fracture'] = bmd['fracture'].map({'no fracture': 0, 'fracture': 1})
bmd = pd.get_dummies(bmd, columns=['sex', 'medication'], drop_first=True)
X = bmd.drop(['id', 'fracture'], axis=1)
y = bmd['fracture']

# Standardize features for neural network
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Train Neural Network
nn = Sequential([
    Dense(16, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(8, activation='relu'),
    Dense(1, activation='sigmoid')
])
nn.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
nn.fit(X_train, y_train, epochs=50, batch_size=8, verbose=0)

# Prediction function
def predict_fracture(age, weight_kg, height_cm, waiting_time, bmd_value, sex, medication, model_type):
    # Prepare input
    input_dict = {
        'age': [age],
        'weight_kg': [weight_kg],
        'height_cm': [height_cm],
        'waiting_time': [waiting_time],
        'bmd': [bmd_value],
        'sex_M': [1 if sex == 'M' else 0],
        'medication_Glucocorticoids': [1 if medication == 'Glucocorticoids' else 0],
        'medication_No medication': [1 if medication == 'No medication' else 0]
    }
    # Ensure all columns are present
    for col in X.columns:
        if col not in input_dict:
            input_dict[col] = [0]
    input_df = pd.DataFrame(input_dict)
    input_scaled = scaler.transform(input_df[X.columns])
    # Predict
    if model_type == 'Random Forest':
        pred = rf.predict_proba(input_scaled)[0][1]
    else:
        pred = nn.predict(input_scaled)[0][0]
    return f"Probability of Fracture: {pred:.2%}"

# Gradio Interface
iface = gr.Interface(
    fn=predict_fracture,
    inputs=[
        gr.Number(label="Age"),
        gr.Number(label="Weight (kg)"),
        gr.Number(label="Height (cm)"),
        gr.Number(label="Waiting Time (min)"),
        gr.Number(label="BMD Value"),
        gr.Radio(['F', 'M'], label="Sex"),
        gr.Radio(['Anticonvulsant', 'Glucocorticoids', 'No medication'], label="Medication"),
        gr.Radio(['Random Forest', 'Neural Network'], label="Model Type")
    ],
    outputs="text",
    title="BMD Fracture Prediction (BMD Dataset)",
    description="Enter patient data to predict the probability of hip fracture using either a Random Forest or a Neural Network model."
)

iface.launch()
