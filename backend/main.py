
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from PIL import Image, UnidentifiedImageError

import numpy as np
import json
import os
import io


app = FastAPI(
    title="AgroAI Plant Disease Detection API",
    version="2.0"
)

# =====================================================
# CORS
# =====================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =====================================================
# PATHS
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "plant_disease_model.h5"
)

CLASS_INDICES_PATH = os.path.join(
    BASE_DIR,
    "model",
    "class_indices.json"
)

REMEDIES_PATH = os.path.join(
    BASE_DIR,
    "remedies.json"
)

# =====================================================
# LOAD MODEL
# =====================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

model = load_model(
    MODEL_PATH,
    compile=False
)

# =====================================================
# LOAD CLASS MAPPING
# =====================================================

with open(
    CLASS_INDICES_PATH,
    "r",
    encoding="utf-8"
) as f:
    class_indices = json.load(f)

idx_to_class = {
    int(index): name
    for name, index in class_indices.items()
}

if len(idx_to_class) != model.output_shape[-1]:
    raise ValueError(
        "Model output count does not match class mapping."
    )

# =====================================================
# LOAD REMEDIES
# =====================================================

with open(
    REMEDIES_PATH,
    "r",
    encoding="utf-8"
) as f:
    remedies_raw = json.load(f)

remedies = {}

for key, value in remedies_raw.items():
    normalized_key = key.strip().replace(" ", "_")
    remedies[normalized_key] = value


# =====================================================
# HEALTH CHECK
# =====================================================

@app.get("/")
def home():
    return {
        "message": "AgroAI Plant Disease Detection API is running",
        "model": "MobileNetV2",
        "classes": len(class_indices)
    }


# =====================================================
# PREDICTION
# =====================================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image file."
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    try:
        img = Image.open(
            io.BytesIO(contents)
        ).convert("RGB")

        img = img.resize(
            (224, 224),
            Image.Resampling.BILINEAR
        )

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Unable to read the uploaded image."
        )

    # MobileNetV2 preprocessing.
    img_array = np.asarray(
        img,
        dtype=np.float32
    )

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    img_array = preprocess_input(
        img_array
    )

    # Model prediction.
    predictions = model.predict(
        img_array,
        verbose=0
    )[0]

    predicted_idx = int(
        np.argmax(predictions)
    )

    confidence = float(
        predictions[predicted_idx] * 100
    )

    predicted_class = idx_to_class[predicted_idx]

    normalized_class = (
        predicted_class.strip().replace(" ", "_")
    )

    remedy = remedies.get(
        normalized_class,
        "No remedy found for this disease."
    )

    # Return top three model predictions.
    top_indices = np.argsort(predictions)[::-1][:3]

    top_predictions = []

    for index in top_indices:
        top_predictions.append({
            "disease": idx_to_class[int(index)],
            "confidence": round(
                float(predictions[index]) * 100,
                2
            )
        })

    # This is a provisional review threshold,
    # not a medically validated confidence threshold.
    needs_review = confidence < 60.0

    if needs_review:
        message = (
            "The model is not sufficiently confident. "
            "Please upload a clearer leaf image or verify "
            "the result with an agricultural expert."
        )
    else:
        message = (
            "Model prediction generated. "
            "Please verify the result before treatment."
        )

    return {
        "disease": predicted_class,
        "confidence": round(confidence, 2),
        "remedy": remedy,
        "needs_review": needs_review,
        "message": message,
        "top_predictions": top_predictions
    }
