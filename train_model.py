# train_tomato_model.py
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import os
import matplotlib.pyplot as plt

# -------------------------------
# 1️⃣ Dataset Paths
# -------------------------------
base_dir = r"D:\Plant Disease Detection\TomatoOnlyDataset"  # your path
train_dir = os.path.join(base_dir, "train")
val_dir = os.path.join(base_dir, "val")

# -------------------------------
# 2️⃣ Parameters
# -------------------------------
img_size = (128, 128)
batch_size = 32
epochs = 20

# -------------------------------
# 3️⃣ Data Augmentation
# -------------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical'
)

num_classes = len(train_generator.class_indices)
print(f"✅ Found {num_classes} classes: {list(train_generator.class_indices.keys())}")

# -------------------------------
# 4️⃣ Model Architecture (CNN)
# -------------------------------
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# -------------------------------
# 5️⃣ Callbacks (EarlyStopping + Checkpoint)
# -------------------------------
checkpoint_path = "model/best_tomato_model.keras"
os.makedirs("model", exist_ok=True)

early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
checkpoint = ModelCheckpoint(checkpoint_path, save_best_only=True)

# -------------------------------
# 6️⃣ Training
# -------------------------------
history = model.fit(
    train_generator,
    epochs=epochs,
    validation_data=val_generator,
    callbacks=[early_stop, checkpoint]
)

# -------------------------------
# 7️⃣ Save Final Model
# -------------------------------
final_model_path = "model/crop_disease_model_fixed.keras"
model.save(final_model_path)
print(f"✅ Model saved at: {final_model_path}")

# -------------------------------
# 8️⃣ Evaluate Model
# -------------------------------
val_loss, val_acc = model.evaluate(val_generator)
print(f"Validation Accuracy: {val_acc * 100:.2f}%")

# -------------------------------
# 9️⃣ Confusion Matrix + Classification Report
# -------------------------------
Y_pred = model.predict(val_generator)
y_pred = np.argmax(Y_pred, axis=1)

print("🧾 Classification Report:")
print(classification_report(val_generator.classes, y_pred, target_names=list(val_generator.class_indices.keys())))

cm = confusion_matrix(val_generator.classes, y_pred)
print("📊 Confusion Matrix:")
print(cm)

# -------------------------------
# 🔟 Visualization of Accuracy
# -------------------------------
plt.figure(figsize=(8, 4))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 4))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()

print("🎉 Training Complete! Model is ready for Streamlit deployment.")
