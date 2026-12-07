from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import json
import os
import uvicorn

app = FastAPI()

# Allow CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "plant_disease_model.h5")
CLASS_INDICES_PATH = os.path.join(BASE_DIR, "model", "class_indices.json")
REMEDIES_PATH = os.path.join(BASE_DIR, "remedies.json")

# Load model
model = load_model(MODEL_PATH)

# Load class indices
with open(CLASS_INDICES_PATH, "r") as f:
    class_indices = json.load(f)

# Reverse mapping: index -> class name
idx_to_class = {v: k for k, v in class_indices.items()}

# Load remedies
with open(REMEDIES_PATH, "r") as f:
    remedies_raw = json.load(f)

# Normalize remedies keys (remove spaces, unify underscores)
remedies = {}
for k, v in remedies_raw.items():
    normalized_key = k.strip().replace(" ", "_")
    remedies[normalized_key] = v

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Save uploaded file temporarily
    contents = await file.read()
    temp_path = "temp.jpg"
    with open(temp_path, "wb") as f:
        f.write(contents)

    # Preprocess image
    img = image.load_img(temp_path, target_size=(128, 128))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Predict
    predictions = model.predict(img_array)
    predicted_idx = np.argmax(predictions[0])
    predicted_class = idx_to_class[predicted_idx]

    # Normalize predicted class before lookup
    predicted_class_norm = predicted_class.strip().replace(" ", "_")

    # Remedy lookup
    remedy = remedies.get(predicted_class_norm, "No remedy found for this disease.")

    return {
        "disease": predicted_class,
        "confidence": float(np.max(predictions[0])) * 100,
        "remedy": remedy
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
