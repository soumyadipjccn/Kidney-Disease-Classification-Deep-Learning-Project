import os
import tensorflow as tf
import mlflow
import mlflow.keras
from urllib.parse import urlparse
from kidneyClassifier.entity.config_entity import EvaluationConfig
from kidneyClassifier.utils.common import save_json
from pathlib import Path

class Evaluation:
    def __init__(self, config: EvaluationConfig):
        self.config = config

    def _valid_generator(self):
        """
        Creates validation image generators for model evaluation.
        """
        datagenerator_kwargs = dict(
            rescale = 1./255,
            validation_split=0.30  # Evaluate on a clean 30% split
        )

        dataflow_kwargs = dict(
            target_size=self.config.params_image_size[:2],
            batch_size=self.config.params_batch_size,
            interpolation="bilinear"
        )

        valid_datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
            **datagenerator_kwargs
        )

        self.valid_generator = valid_datagenerator.flow_from_directory(
            directory=self.config.training_data,
            subset="validation",
            shuffle=False,
            **dataflow_kwargs
        )

    def evaluation(self):
        """
        Loads the trained model, runs evaluation over the generator, and saves scores.
        """
        self.model = tf.keras.models.load_model(self.config.path_of_model)
        self._valid_generator()
        self.score = self.model.evaluate(self.valid_generator)
        self.save_score()

    def save_score(self):
        """
        Saves scores to scores.json.
        """
        scores = {"loss": self.score[0], "accuracy": self.score[1]}
        save_json(path=Path("scores.json"), data=scores)

    def log_into_mlflow(self):
        """
        Logs parameters, metrics, and models to MLflow tracking.
        """
        if self.config.mlflow_uri:
            mlflow.set_registry_uri(self.config.mlflow_uri)
            
        tracking_url_type_store = urlparse(mlflow.get_tracking_uri()).scheme
        
        with mlflow.start_run():
            # Log params dict
            mlflow.log_params(self.config.all_params)
            # Log metrics dict
            mlflow.log_metrics(
                {"loss": self.score[0], "accuracy": self.score[1]}
            )
            # Log the model (registers it if remote tracking server is used)
            if tracking_url_type_store != "file" and tracking_url_type_store != "":
                mlflow.keras.log_model(self.model, "model", registered_model_name="KidneyDiseaseModel")
            else:
                mlflow.keras.log_model(self.model, "model")
