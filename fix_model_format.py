import tensorflow as tf
import os

old_path = "model/crop_disease_model.h5"
new_path = "model/crop_disease_model_fixed.keras"

if not os.path.exists(old_path):
    print(" Old model not found! Check path:", old_path)
else:
    print(" Loading old model...")
    try:
        model = tf.keras.models.load_model(old_path, compile=False)
        print(" Model loaded successfully!")

        print(" Saving model in new .keras format...")
        model.save(new_path, save_format="keras")
        print(f" Model converted successfully: {new_path}")
    except Exception as e:
        print(" Error during conversion:", e)
