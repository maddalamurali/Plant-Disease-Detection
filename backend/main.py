"""Backend application entry point."""

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import tensorflow as tf
preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input

from PIL import Image, UnidentifiedImageError

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles


# ---------------------------------------
# PATHS
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "plant_disease_model.keras"

LABEL_PATH = BASE_DIR / "models" / "class_names.json"

FRONTEND_DIR = BASE_DIR / "frontend"


# ---------------------------------------
# LOAD MODEL
# ---------------------------------------

if not MODEL_PATH.exists() or not LABEL_PATH.exists():
    raise RuntimeError(
        "Model files missing. Run python -m backend.train_model"
    )

model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        "preprocess_input": preprocess_input
    },
    compile=False
)

with open(LABEL_PATH, "r") as file:
    class_names = json.load(file)


# ---------------------------------------
# FASTAPI
# ---------------------------------------

app = FastAPI(
    title="PlantGuard AI",
    description="Plant Disease Detection using Deep Learning",
    version="1.0.0"
)


# ---------------------------------------
# DISEASE INFORMATION
# ---------------------------------------

def get_disease_info(class_name):

    name = class_name.lower()

    if "healthy" in name:
        return {
            "status": "Healthy",
            "description": "The model classified this leaf as healthy.",
            "recommendation": (
                "Continue regular plant monitoring and "
                "maintain good growing conditions."
            )
        }

    disease = class_name.split("___")[-1].replace("_", " ")

    return {
        "status": "Potential disease detected",
        "description": (
            f"The model detected visual patterns associated "
            f"with {disease}."
        ),
        "recommendation": (
            "Inspect the plant and nearby leaves. Confirm the "
            "diagnosis with a local agricultural expert before "
            "applying any treatment."
        )
    }


# ---------------------------------------
# HEALTH CHECK
# ---------------------------------------

@app.get("/api/health")
def health_check():

    return {
        "status": "healthy",
        "application": "PlantGuard AI",
        "model": "loaded",
        "classes": len(class_names)
    }


# ---------------------------------------
# PREDICTION API
# ---------------------------------------

@app.post("/api/predict")
async def predict_disease(file: UploadFile = File(...)):

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload an image file."
        )

    try:

        image_bytes = await file.read()

        if len(image_bytes) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Image must be smaller than 10 MB."
            )

        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

        image = image.resize((224, 224))

        image_array = np.array(
            image,
            dtype=np.float32
        )

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        # Model already includes preprocessing.

        predictions = model.predict(
            image_array,
            verbose=0
        )[0]

        top_indices = np.argsort(predictions)[::-1][:3]

        best_index = int(top_indices[0])

        predicted_class = class_names[best_index]

        confidence = float(predictions[best_index]) * 100

        top_predictions = []

        for index in top_indices:

            index = int(index)

            top_predictions.append({
                "disease": class_names[index],
                "confidence": round(
                    float(predictions[index]) * 100,
                    2
                )
            })

        info = get_disease_info(predicted_class)

        return {
            "success": True,
            "prediction": predicted_class,
            "confidence": round(confidence, 2),
            "status": info["status"],
            "description": info["description"],
            "recommendation": info["recommendation"],
            "top_predictions": top_predictions
        }

    except HTTPException:
        raise

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )

    finally:
        await file.close()


# ---------------------------------------
# FRONTEND
# ---------------------------------------

app.mount(
    "/",
    StaticFiles(
        directory=str(FRONTEND_DIR),
        html=True
    ),
    name="frontend"
)
