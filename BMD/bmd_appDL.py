import pandas as pd
import numpy as np
import gradio as gr
import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Concatenate
from tensorflow.keras.models import Model
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Load and preprocess clinical data
bmd_data = pd.read_csv('bmd.csv')
bmd_data['fracture'] = bmd_data['fracture'].map({'no fracture': 0, 'fracture': 1})
clinical_features = bmd_data[['age', 'weight_kg', 'height_cm', 'waiting_time', 'bmd']]
scaler = StandardScaler().fit(clinical_features)

# Multimodal Deep Learning Model (Image + Clinical Data)
def create_multimodal_model():
    # Image processing branch
    base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    for layer in base_model.layers:
        layer.trainable = False
    x_img = GlobalAveragePooling2D()(base_model.output)
    
    # Clinical data branch
    clinical_input = tf.keras.Input(shape=(5,))
    x_clinical = Dense(32, activation='relu')(clinical_input)
    
    # Fusion
    combined = Concatenate()([x_img, x_clinical])
    x = Dense(64, activation='relu')(combined)
    output = Dense(1, activation='sigmoid')(x)
    
    return Model(inputs=[base_model.input, clinical_input], outputs=output)

multimodal_model = create_multimodal_model()
multimodal_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Traditional ML Model (Random Forest from previous work[3])
rf_model = RandomForestClassifier(n_estimators=100)
rf_model.fit(scaler.transform(clinical_features), bmd_data['fracture'])

# Image preprocessing function
def preprocess_image(image):
    image = image.resize((224, 224))
    image_array = tf.keras.preprocessing.image.img_to_array(image)
    return np.expand_dims(image_array, axis=0)/255.

# Prediction function
def predict_fracture(xray_img, age, weight, height, waiting_time, bmd_value, model_type):
    try:
        # Prepare clinical input
        clinical_input = scaler.transform([[age, weight, height, waiting_time, bmd_value]])
        
        if model_type == "Random Forest":
            prob = rf_model.predict_proba(clinical_input)[0][1]
        elif model_type == "Multimodal DL":
            if xray_img is None:
                raise ValueError("X-ray image required for multimodal model")
            img_input = preprocess_image(xray_img)
            prob = multimodal_model.predict([img_input, clinical_input])[0][0]
        else:
            raise ValueError("Invalid model type")
            
        return f"Fracture Probability: {prob:.1%}"
    
    except Exception as e:
        return f"Error: {str(e)}"

# Gradio Interface
iface = gr.Interface(
    fn=predict_fracture,
    inputs=[
        gr.Image(type="pil", label="X-ray Image (Optional for RF)"),
        gr.Number(label="Age"),
        gr.Number(label="Weight (kg)"),
        gr.Number(label="Height (cm)"),
        gr.Number(label="Waiting Time (min)"),
        gr.Number(label="BMD Value"),
        gr.Dropdown(["Random Forest", "Multimodal DL"], label="Model Type")
    ],
    outputs="text",
    title="BMD Fracture Risk Assessment",
    description="Combined X-ray and clinical data analysis using multimodal deep learning[10]",
    examples=[
        [None, 65, 70, 170, 15, 0.85, "Random Forest"],
        ["sample_xray.jpg", 72, 68, 165, 20, 0.72, "Multimodal DL"]
    ]
)

if __name__ == "__main__":
    iface.launch()
# Sample training code (requires image dataset)
def train_multimodal_model(images_dir, clinical_data, epochs=20):
    # Load and preprocess images
    image_dataset = tf.keras.utils.image_dataset_from_directory(
        images_dir,
        image_size=(224, 224),
        batch_size=32
    ).map(lambda x, y: (x/255., y))
    
    # Combine with clinical data
    clinical_inputs = scaler.transform(clinical_data)
    dataset = tf.data.Dataset.zip((image_dataset, 
                                 tf.data.Dataset.from_tensor_slices(clinical_inputs)))
    
    # Train/validation split
    train_size = int(0.8 * len(dataset))
    train_ds = dataset.take(train_size)
    val_ds = dataset.skip(train_size)
    
    # Compile and train
    multimodal_model.compile(optimizer='adam', 
                           loss='binary_crossentropy',
                           metrics=['accuracy'])
    history = multimodal_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs
    )
    return history
