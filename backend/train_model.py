"""Model training entry point."""

import json
from pathlib import Path

import keras
import tensorflow as tf

from keras import layers, models
from keras.applications import MobileNetV2
from keras.applications.mobilenet_v2 import preprocess_input
from keras.callbacks import EarlyStopping, ModelCheckpoint


# ---------------------------------------
# CONFIGURATION
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "data" / "raw" / "PlantVillage"

MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "plant_disease_model.keras"

LABEL_PATH = MODEL_DIR / "class_names.json"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 5
SEED = 42


# ---------------------------------------
# CHECK DATASET
# ---------------------------------------

if not DATASET_DIR.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_DIR}"
    )

print("PlantGuard AI - Model Training")
print("--------------------------------")

# ---------------------------------------
# LOAD DATASET
# ---------------------------------------

train_dataset = keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

validation_dataset = keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

class_names = train_dataset.class_names

num_classes = len(class_names)

print("\nDetected classes:", num_classes)

for index, name in enumerate(class_names):
    print(f"{index}: {name}")

if num_classes < 2:
    raise ValueError("At least two class folders are required.")


# ---------------------------------------
# DATA AUGMENTATION
# ---------------------------------------

augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])


# ---------------------------------------
# DATA PIPELINE
# ---------------------------------------

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(
    buffer_size=AUTOTUNE
)

validation_dataset = validation_dataset.prefetch(
    buffer_size=AUTOTUNE
)


# ---------------------------------------
# TRANSFER LEARNING MODEL
# ---------------------------------------

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze pretrained layers

base_model.trainable = False


# ---------------------------------------
# BUILD CLASSIFICATION MODEL
# ---------------------------------------

inputs = layers.Input(shape=(224, 224, 3))

x = augmentation(inputs)

x = layers.Lambda(preprocess_input)(x)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    num_classes,
    activation="softmax"
)(x)

model = models.Model(
    inputs=inputs,
    outputs=outputs
)


# ---------------------------------------
# COMPILE MODEL
# ---------------------------------------

model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ---------------------------------------
# CALLBACKS
# ---------------------------------------

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True
    ),
    ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_accuracy",
        save_best_only=True
    )
]


# ---------------------------------------
# TRAIN MODEL
# ---------------------------------------

print("\nStarting model training...")

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS,
    callbacks=callbacks
)


# ---------------------------------------
# EVALUATE MODEL
# ---------------------------------------

loss, accuracy = model.evaluate(
    validation_dataset
)

print("\nModel Evaluation")
print("-----------------------------")
print(f"Validation Loss: {loss:.4f}")
print(f"Validation Accuracy: {accuracy * 100:.2f}%")


# ---------------------------------------
# SAVE CLASS NAMES
# ---------------------------------------

with open(LABEL_PATH, "w") as file:
    json.dump(class_names, file, indent=4)


print("\nTraining completed!")
print("Model saved:", MODEL_PATH)
print("Labels saved:", LABEL_PATH)
