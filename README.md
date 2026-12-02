
# PlantGuard AI 🌿

PlantGuard AI is a deep learning web application
that detects plant diseases from leaf images.

## Features

- Plant leaf image upload
- AI-based disease classification
- Confidence score
- Top 3 predictions
- Plant health information
- Prediction history
- Responsive dashboard

## Technology Stack

### Frontend
- HTML
- CSS
- JavaScript

### Backend
- Python
- FastAPI

### Deep Learning
- TensorFlow
- Keras
- MobileNetV2
- Transfer Learning

### Image Processing
- Pillow
- NumPy

## Dataset

PlantVillage dataset with 15 verified subclasses.

Dataset folder:

data/raw/PlantVillage/

## Installation

Create virtual environment:

python -m venv .venv

Activate:

.venv\Scripts\activate

Install dependencies:

pip install -r backend/requirements.txt

## Train Model

python -m backend.train_model

## Run Application

uvicorn backend.main:app --reload

Open:

http://127.0.0.1:8000

API documentation:

http://127.0.0.1:8000/docs

## Model Architecture

MobileNetV2 + Global Average Pooling
+ Dropout + Softmax Classification

## Disclaimer

Predictions are based on visual patterns
learned from the training dataset. They are
not a substitute for expert agricultural diagnosis.
