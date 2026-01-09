import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from tkinter import Tk, filedialog
import matplotlib.pyplot as plt  #  Proper import for imshow

#  Model path
MODEL_PATH = 'model/crop_disease_model.h5'

#  Load model safely
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model loaded successfully!")
except Exception as e:
    print(" Error loading model:", e)
    exit()

#  Class names 
CLASS_NAMES = [    'Apple___Black_rot',
    'Apple___healthy',
    'Corn___Gray_leaf_spot',
    'Corn___Common_rust',
    'Corn___healthy',
    'Grape___Black_rot',
    'Grape___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Tomato___Bacterial_spot',
    'Tomato___Early_blight',
    'Tomato___Late_blight',
    'Tomato___Leaf_Mold',
    'Tomato___healthy'
]

#  File browser for image selection
root = Tk()
root.withdraw()
print(" Please select an image file for prediction...")
image_path = filedialog.askopenfilename(
    title="Select Crop Image",
    filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp")]
)
root.destroy()

#  Validate file
if not image_path:
    print(" No file selected. Exiting.")
    exit()
if not os.path.exists(image_path):
    print(" File not found. Please try again.")
    exit()

#  Load and preprocess the image
try:
    img = image.load_img(image_path, target_size=(128, 128))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
except Exception as e:
    print("⚠️ Error reading image. It may not be a valid image file.")
    exit()

#  Prediction
predictions = model.predict(img_array)
confidence = np.max(predictions)
predicted_class = CLASS_NAMES[np.argmax(predictions)]

#  Confidence threshold
CONFIDENCE_THRESHOLD = 0.60

#  Show the selected image with matplotlib
plt.imshow(image.load_img(image_path))
plt.axis('off')
plt.title("Selected Image")
plt.show()

#  Display results
print("\n📸 Image:", os.path.basename(image_path))
if confidence < CONFIDENCE_THRESHOLD:
    print(" This does not appear to be an agricultural or crop disease image.")
else:
    print(f"🌿 Predicted Disease: {predicted_class}")
    print(f"🔹 Confidence: {confidence * 100:.2f}%")

print("✅ Done.")

