"""
Object Classification System — Transfer Learning with ResNet50
B.E. Project | Computer Engineering | MBIT, CVM University
"""

import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import argparse
import os

# ── Configuration ────────────────────────────────────────────────────
IMG_SIZE    = 224
BATCH_SIZE  = 32
EPOCHS      = 20
NUM_CLASSES = 10   # Update to match your dataset
LEARNING_RATE = 1e-4


def build_model(num_classes: int) -> Model:
    """Build ResNet50-based classifier with transfer learning."""
    base = ResNet50(weights='imagenet', include_top=False,
                    input_shape=(IMG_SIZE, IMG_SIZE, 3))

    # Freeze base layers
    for layer in base.layers[:-20]:
        layer.trainable = False

    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.4)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    output = Dense(num_classes, activation='softmax')(x)

    return Model(inputs=base.input, outputs=output)


def get_data_generators(data_dir: str):
    """Create training and validation data generators with augmentation."""
    train_gen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        validation_split=0.2
    )
    val_gen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

    train_data = train_gen.flow_from_directory(
        data_dir, target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE, subset='training')

    val_data = val_gen.flow_from_directory(
        data_dir, target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE, subset='validation')

    return train_data, val_data


def train(data_dir: str, save_path: str = "saved_model"):
    print("Building model...")
    train_data, val_data = get_data_generators(data_dir)
    num_classes = len(train_data.class_indices)

    model = build_model(num_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.TopKCategoricalAccuracy(k=5)]
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(save_path, save_best_only=True, monitor='val_accuracy'),
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3)
    ]

    print(f"\nTraining on {train_data.samples} images, {num_classes} classes...")
    history = model.fit(
        train_data, validation_data=val_data,
        epochs=EPOCHS, callbacks=callbacks
    )

    val_loss, val_acc, val_top5 = model.evaluate(val_data)
    print(f"\n✅ Final — Accuracy: {val_acc:.4f} | Top-5: {val_top5:.4f}")

    # Save class names
    import json
    with open(os.path.join(save_path, "class_names.json"), "w") as f:
        json.dump(train_data.class_indices, f)

    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   default="./dataset")
    parser.add_argument("--save_path",  default="./saved_model")
    parser.add_argument("--epochs",     type=int, default=EPOCHS)
    args = parser.parse_args()
    EPOCHS = args.epochs
    train(args.data_dir, args.save_path)
