import numpy as np
import tensorflow as tf
import os

class PredictionPipeline:
    def __init__(self, filename):
        self.filename = filename

    def predict(self):
        """
        Loads the trained model, preprocesses the image, and returns prediction details.
        """
        model_path = os.path.join("artifacts", "training", "model.h5")
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Trained model not found at {model_path}. "
                "Please trigger training (e.g. by running 'dvc repro' or training pipeline) first!"
            )
            
        model = tf.keras.models.load_model(model_path)

        # Load and preprocess image
        imagename = self.filename
        test_image = tf.keras.preprocessing.image.load_img(imagename, target_size=(224, 224))
        test_image = tf.keras.preprocessing.image.img_to_array(test_image)
        test_image = np.expand_dims(test_image, axis=0)
        test_image = test_image / 255.0  # Matches training rescale configuration

        # Predict
        predictions = model.predict(test_image)
        result_idx = np.argmax(predictions, axis=1)[0]
        confidence = float(predictions[0][result_idx])

        # ImageDataGenerator flow_from_directory sorts subfolders alphabetically:
        # 0: Cyst, 1: Normal, 2: Stone, 3: Tumor
        classes = ["Cyst", "Normal", "Stone", "Tumor"]
        prediction = classes[result_idx]

        return [{"image": prediction, "confidence": confidence}]
