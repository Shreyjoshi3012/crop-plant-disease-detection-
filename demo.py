import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
import os
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog

# --- Step 1: Load trained model ---
model = load_model("model/crop_disease_model.h5")

# --- Step 2: Get class labels from train folder ---
train_dir = "dataset/train"
class_labels = sorted(os.listdir(train_dir))

# --- Step 3: Open file browser for image selection ---
root = Tk()
root.withdraw()  # hide the main window

print("📂 Please select an image file for prediction...")
img_path = filedialog.askopenfilename(
    title="Select Crop Leaf Image",
    filetypes=[("Image files", "*.jpg;*.jpeg;*.png")]
)

if not img_path:
    print("❌ No file selected. Exiting...")
    exit()

print(f"✅ Selected File: {img_path}")

# --- Step 4: Load and preprocess image ---
img = image.load_img(img_path, target_size=(128, 128))
x = image.img_to_array(img)
x = np.expand_dims(x, axis=0)
x = x / 255.0

# --- Step 5: Predict disease ---
predictions = model.predict(x)
predicted_index = np.argmax(predictions)
predicted_class = class_labels[predicted_index]
confidence = round(100 * np.max(predictions), 2)

# --- Step 6: Show results ---
print("\n🌿 Predicted Disease:", predicted_class)
print("🔹 Confidence:", confidence, "%")

# --- Step 7: Show image with prediction label ---
plt.imshow(image.load_img(img_path))
plt.title(f"Predicted: {predicted_class}\nConfidence: {confidence}%")
plt.axis("off")
plt.show()



# --- Step 8: Disease Info (Simple Knowledge Base) ---
disease_info = {
    "Tomato___Early_blight": {
        "description": "A fungal disease causing leaf spots and yellowing.",
        "remedy": "Use fungicides like Mancozeb or Chlorothalonil. Remove infected leaves."
    },
    "Tomato___Late_blight": {
        "description": "A serious disease caused by Phytophthora infestans.",
        "remedy": "Apply copper-based fungicides and avoid overhead irrigation."
    },
    "Tomato___Leaf_Mold": {
        "description": "Caused by fungus Passalora fulva, often in humid conditions.",
        "remedy": "Improve air circulation and use resistant varieties."
    },
    "Tomato___healthy": {
        "description": "The plant is healthy — no disease detected.",
        "remedy": "Continue regular watering and monitoring."
    }
}

# --- Step 9: Show disease info if available ---
info = disease_info.get(predicted_class, {
    "description": "Information not available.",
    "remedy": "Consult local agricultural experts."
})

print("\n🩺 Disease Details:")
print("📖 Description:", info["description"])
print("💊 Remedy:", info["remedy"])