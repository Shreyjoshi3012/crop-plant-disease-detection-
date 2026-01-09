import os
import subprocess
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib as plt



try:
    from sklearn.metrics import confusion_matrix, classification_report
except ImportError:
    print(" scikit-learn not found. Installing...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn"])
    from sklearn.metrics import confusion_matrix, classification_report




BASE_DIR = r"D:\Plant Disease Detection\TomatoOnlyDataset" 
TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR = os.path.join(BASE_DIR, "val")
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 15
MODEL_SAVE_PATH = "model/crop_disease_model_fixed.keras"

os.makedirs("model", exist_ok=True)



train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode="nearest",
)

val_datagen = ImageDataGenerator(rescale=1.0 / 255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
)

val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
)

num_classes = len(train_generator.class_indices)
print(f" Found {num_classes} classes: {list(train_generator.class_indices.keys())}")


#  Model Architecture

model = Sequential([
    Conv2D(32, (3, 3), activation="relu", input_shape=(128, 128, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.3),

    Dense(num_classes, activation="softmax"),
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

model.summary()

#  Callbacks

early_stop = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
checkpoint = ModelCheckpoint(
    filepath=MODEL_SAVE_PATH, monitor="val_accuracy", save_best_only=True, verbose=1
)


#  Model Training

print(" Starting training...\n")
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    callbacks=[early_stop, checkpoint],
    verbose=1,
)


#  Save Final Model

model.save(MODEL_SAVE_PATH)
print(f" Final model saved at: {MODEL_SAVE_PATH}")


#  Evaluate Model

val_loss, val_acc = model.evaluate(val_generator)
print(f" Validation Accuracy: {val_acc * 100:.2f}%")

#  Confusion Matrix & Classification Report

print("\n Generating classification report...")
Y_pred = model.predict(val_generator)
y_pred = np.argmax(Y_pred, axis=1)
y_true = val_generator.classes
labels = list(val_generator.class_indices.keys())

report = classification_report(y_true, y_pred, target_names=labels)
cm = confusion_matrix(y_true, y_pred)

print("\n Classification Report:")
print(report)

print("\n Confusion Matrix:")
print(cm)

# Save the report
report_path = "model/training_report.txt"
with open(report_path, "w") as f:
    f.write(f"Validation Accuracy: {val_acc * 100:.2f}%\n\n")
    f.write(report)

print(f" Report saved to {report_path}")

#  Accuracy & Loss Visualization

plt.figure(figsize=(8, 4))
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 4))
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()

print(" Training Complete! Model ready for Streamlit deployment.")
