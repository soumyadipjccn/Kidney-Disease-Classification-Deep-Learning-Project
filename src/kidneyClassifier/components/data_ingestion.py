import os
import urllib.request as request
import zipfile
from kidneyClassifier import logger
from kidneyClassifier.utils.common import get_size
from kidneyClassifier.entity.config_entity import DataIngestionConfig
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np
import random

class DataIngestion:
    def __init__(self, config: DataIngestionConfig):
        self.config = config

    def download_file(self) -> bool:
        """
        Attempts to download the zip file from source_URL.
        Returns:
            bool: True if download succeeds or file exists, False otherwise.
        """
        if not os.path.exists(self.config.local_data_file):
            logger.info("Attempting to download dataset zip file...")
            try:
                # Ensure the destination folder exists
                os.makedirs(os.path.dirname(self.config.local_data_file), exist_ok=True)
                filename, headers = request.urlretrieve(
                    url = self.config.source_URL,
                    filename = self.config.local_data_file
                )
                logger.info(f"Dataset downloaded successfully to {filename}!")
                return True
            except Exception as e:
                logger.warning(f"Failed to download dataset from URL: {e}")
                return False
        else:
            logger.info(f"Dataset file already exists at: {self.config.local_data_file}")
            return True

    def extract_zip_file(self) -> bool:
        """
        Extracts the downloaded zip file.
        Returns:
            bool: True if extraction succeeds, False otherwise.
        """
        unzip_path = self.config.unzip_dir
        os.makedirs(unzip_path, exist_ok=True)
        try:
            with zipfile.ZipFile(self.config.local_data_file, 'r') as zip_ref:
                zip_ref.extractall(unzip_path)
            logger.info(f"Successfully extracted dataset to: {unzip_path}")
            
            # Ensure folder structure aligns with kidney-ct-scan-image
            extracted_dir = os.path.join(unzip_path, "kidney-ct-scan-image")
            if not os.path.exists(extracted_dir):
                # Search if there is another directory inside and rename it
                contents = os.listdir(unzip_path)
                for item in contents:
                    item_path = os.path.join(unzip_path, item)
                    if os.path.isdir(item_path) and item != "kidney-ct-scan-image" and not item.startswith("."):
                        os.rename(item_path, extracted_dir)
                        logger.info(f"Renamed extracted directory {item} to kidney-ct-scan-image")
                        break
            return True
        except Exception as e:
            logger.error(f"Error extracting zip file: {e}")
            return False

    def generate_synthetic_dataset(self):
        """
        Generates a synthetic kidney CT scan dataset as an intelligent local fallback.
        Creates 4 classes: Normal, Cyst, Tumor, Stone.
        """
        dataset_dir = os.path.join(self.config.unzip_dir, "kidney-ct-scan-image")
        classes = ["Normal", "Cyst", "Tumor", "Stone"]
        images_per_class = 20  # Fast but enough images to train a CNN model
        
        logger.info(f"Generating synthetic CT kidney scans inside: {dataset_dir}")
        
        for cls in classes:
            class_dir = os.path.join(dataset_dir, cls)
            os.makedirs(class_dir, exist_ok=True)
            
            for i in range(images_per_class):
                # Seed for reproducible synthetic images (class-specific seeds + index)
                safe_seed = (hash(cls) + i) % (2**32)
                random.seed(safe_seed)
                np.random.seed(safe_seed)

                # Create black scan background (224x224 grayscale simulation in RGB)
                img = Image.new("RGB", (224, 224), "black")
                draw = ImageDraw.Draw(img)
                
                # Draw the main body/abdomen outline - large soft dark gray ellipse
                draw.ellipse([20, 20, 204, 204], fill=(28, 28, 28), outline=(45, 45, 45), width=2)
                
                # Draw spine structure - distinct gray vertebral body at the bottom center
                draw.polygon([(100, 180), (124, 180), (128, 196), (96, 196)], fill=(110, 110, 110))
                draw.ellipse([103, 183, 121, 193], fill=(55, 55, 55))
                
                # Draw left and right kidneys
                # Left Kidney (healthy)
                draw.ellipse([45, 80, 92, 145], fill=(60, 60, 60), outline=(75, 75, 75), width=1)
                
                # Right Kidney (the target kidney with anomalies depending on the class)
                draw.ellipse([132, 80, 179, 145], fill=(60, 60, 60), outline=(75, 75, 75), width=1)
                
                # Apply class-specific features onto the right kidney
                if cls == "Cyst":
                    # Draw a dark fluid-filled cyst inside the kidney
                    cx, cy = random.randint(142, 168), random.randint(95, 130)
                    draw.ellipse([cx-7, cy-7, cx+7, cy+7], fill=(12, 12, 12), outline=(90, 90, 90))
                elif cls == "Tumor":
                    # Draw an irregular, high-intensity gray jagged tumor shape
                    tx, ty = random.randint(142, 168), random.randint(95, 125)
                    draw.polygon([(tx-8, ty-4), (tx+4, ty-10), (tx+10, ty+1), (tx+2, ty+8), (tx-6, ty+5)], fill=(155, 155, 155))
                elif cls == "Stone":
                    # Draw a bright, dense kidney stone (solid white circle casting ultrasound shadow)
                    sx, sy = random.randint(144, 166), random.randint(98, 128)
                    draw.ellipse([sx-3, sy-3, sx+3, sy+3], fill=(255, 255, 255))
                    # Shadow: simulating CT artifacts or shadows by darkening the area behind it
                    draw.polygon([(sx-3, sy+3), (sx+3, sy+3), (sx+8, 170), (sx-8, 170)], fill=(18, 18, 18))
                
                # Convert to numpy array and inject medical scan sensor noise (Gaussian noise)
                img_array = np.array(img)
                noise = np.random.normal(0, 10, img_array.shape).astype(np.int16)
                img_noisy = np.clip(img_array.astype(np.int16) + noise, 0, 255).astype(np.uint8)
                
                # Save final image
                final_img = Image.fromarray(img_noisy)
                final_img.save(os.path.join(class_dir, f"scan_{i}.jpg"))
                
        logger.info(f"Synthetic dataset generation complete with {images_per_class} scans per class.")
