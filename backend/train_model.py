
import os
import json
import shutil
from datetime import datetime

import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import (
    Input,
    GlobalAveragePooling2D,
    Dense,
    Dropout
)
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = r"E:\AgroAI"

TRAIN_DIR = os.path.join(BASE_DIR, "dataset", "train")
VAL_DIR = os.path.join(BASE_DIR, "dataset", "val")

BACKEND_DIR = r"E:\plantdisease_detection\backend"
MODEL_DIR = os.path.join(BACKEND_DIR, "model")

os.makedirs(MODEL_DIR, exist_ok=True)

FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR, "plant_disease_model.h5"
)

CLASS_JSON_PATH = os.path.join(
    MODEL_DIR, "class_indices.json"
)

BEST_MODEL_PATH = os.path.join(
    MODEL_DIR, "best_mobilenet_model.keras"
)

# =====================================================
# 2. TRAINING PARAMETERS
# =====================================================

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

INITIAL_EPOCHS = 12
FINE_TUNE_EPOCHS = 8

SEED = 42

print("\nChecking dataset paths...")

if not os.path.isdir(TRAIN_DIR):
    raise FileNotFoundError(f"Training folder not found: {TRAIN_DIR}")

if not os.path.isdir(VAL_DIR):
    raise FileNotFoundError(f"Validation folder not found: {VAL_DIR}")

print("Training folder:", TRAIN_DIR)
print("Validation folder:", VAL_DIR)

# =====================================================
# 3. DATA AUGMENTATION
# =====================================================

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=25,
    width_shift_range=0.10,
    height_shift_range=0.10,
    shear_range=0.10,
    zoom_range=0.20,
    horizontal_flip=True,
    brightness_range=[0.80, 1.20],
    fill_mode="nearest"
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True,
    seed=SEED
)

val_gen = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

# Make sure training and validation classes match.
if train_gen.class_indices != val_gen.class_indices:
    raise ValueError(
        "Training and validation class folders do not match!"
    )

class_indices = train_gen.class_indices
NUM_CLASSES = len(class_indices)

print("\nNumber of classes:", NUM_CLASSES)
print("Class mapping:", class_indices)

if NUM_CLASSES != 15:
    raise ValueError(
        f"Expected 15 classes, but found {NUM_CLASSES}."
    )

# =====================================================
# 4. HANDLE CLASS IMBALANCE
# =====================================================

class_counts = np.bincount(
    train_gen.classes,
    minlength=NUM_CLASSES
)

total_images = len(train_gen.classes)

class_weights = {}

for class_id, count in enumerate(class_counts):
    if count == 0:
        raise ValueError(
            f"Class {class_id} has no training images."
        )

    class_weights[class_id] = (
        total_images / (NUM_CLASSES * count)
    )

print("\nClass weights:")

for class_name, class_id in class_indices.items():
    print(
        f"{class_name}: "
        f"{class_counts[class_id]} images, "
        f"weight={class_weights[class_id]:.3f}"
    )

# =====================================================
# 5. BUILD MOBILENETV2 MODEL
# =====================================================

print("\nLoading MobileNetV2 pretrained weights...")

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Initially freeze pretrained layers.
base_model.trainable = False

inputs = Input(shape=(224, 224, 3))

x = base_model(inputs, training=False)

x = GlobalAveragePooling2D()(x)

x = Dropout(0.30)(x)

x = Dense(
    256,
    activation="relu"
)(x)

x = Dropout(0.30)(x)

outputs = Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)

model = Model(
    inputs=inputs,
    outputs=outputs
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================================================
# 6. CALLBACKS
# =====================================================

checkpoint = ModelCheckpoint(
    BEST_MODEL_PATH,
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.2,
    patience=2,
    min_lr=1e-7,
    verbose=1
)

callbacks = [
    checkpoint,
    early_stop,
    reduce_lr
]

# =====================================================
# 7. FIRST TRAINING STAGE
# =====================================================

print("\n========== STAGE 1: FEATURE EXTRACTION ==========\n")

history1 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=INITIAL_EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# =====================================================
# 8. FINE-TUNING
# =====================================================

print("\n========== STAGE 2: FINE TUNING ==========\n")

base_model.trainable = True

# Freeze earlier layers and fine-tune the last 30.
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep Batch Normalization layers frozen.
for layer in base_model.layers:
    if isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    ):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history2 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=FINE_TUNE_EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# =====================================================
# 9. LOAD BEST MODEL AND EVALUATE
# =====================================================

print("\nLoading best saved model...")

best_model = tf.keras.models.load_model(
    BEST_MODEL_PATH,
    compile=False
)

best_model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("\n========== FINAL EVALUATION ==========\n")

val_loss, val_accuracy = best_model.evaluate(
    val_gen,
    verbose=1
)

print(f"\nValidation Loss: {val_loss:.4f}")
print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")

# =====================================================
# 10. BACKUP EXISTING MODEL
# =====================================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

if os.path.exists(FINAL_MODEL_PATH):
    backup_path = os.path.join(
        MODEL_DIR,
        f"plant_disease_model_backup_{timestamp}.h5"
    )

    shutil.copy2(
        FINAL_MODEL_PATH,
        backup_path
    )

    print("\nPrevious model backed up:", backup_path)

if os.path.exists(CLASS_JSON_PATH):
    backup_json = os.path.join(
        MODEL_DIR,
        f"class_indices_backup_{timestamp}.json"
    )

    shutil.copy2(
        CLASS_JSON_PATH,
        backup_json
    )

    print("Previous class mapping backed up:", backup_json)

# =====================================================
# 11. SAVE FINAL MODEL
# =====================================================

print("\nSaving improved model...")

best_model.save(FINAL_MODEL_PATH)

with open(CLASS_JSON_PATH, "w", encoding="utf-8") as f:
    json.dump(
        class_indices,
        f,
        indent=4
    )

print("\n======================================")
print("MOBILENETV2 TRAINING COMPLETED")
print("======================================")

print("Model saved:", FINAL_MODEL_PATH)
print("Class mapping saved:", CLASS_JSON_PATH)

print(
    f"Validation Accuracy: {val_accuracy * 100:.2f}%"
)
