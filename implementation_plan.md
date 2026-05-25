# Implementation Plan - Kidney Disease Image Classification

This document outlines the design and execution plan for the Kidney Disease Classification project. The project is designed with modular clean architecture following professional MLOps practices, supporting reproducible DVC training pipelines, MLflow experiment tracking, a local Flask web application with a premium dark-mode interface, Docker support, and a complete GitHub Actions CI/CD pipeline for AWS.

## User Review Required

> [!IMPORTANT]
> **TensorFlow vs. PyTorch**: We propose using **TensorFlow/Keras** for this project (using `tensorflow` or `tensorflow-cpu`), as it provides pre-trained models like VGG16 out of the box and is extremely standard in MLOps pipelines.
> 
> **Zero-Setup Dataset Ingestion**: To ensure the project runs immediately without requiring you to manually download gigabytes of raw data, the **Data Ingestion** component will support downloading a small sample zip file AND have a built-in *synthetic CT scan generator* as a fallback. If the download link is empty or fails, it will instantly generate clean, noisy gray circular scans categorized into four classes (`Normal`, `Cyst`, `Tumor`, `Stone`). This allows the entire pipeline (`dvc repro`) to be fully tested and run in seconds!

## Open Questions

> [!NOTE]
> 1. **Classes**: Would you prefer the standard 4-class classification (`Normal`, `Cyst`, `Tumor`, `Stone`) or simple binary classification (`Normal` vs. `Tumor`)? We will default to the 4-class classification.
> 2. **MLflow Server**: Do you have a remote MLflow tracking server, or should it log locally to `./mlflow` by default? We will configure it to log locally to `./mlflow` or use environment variables for remote tracking.

---

## Proposed Project Structure

```
Kidney-Disease-Classification-Deep-Learning-Project/
├── .github/
│   └── workflows/
│       └── main.yaml               # GitHub Actions for AWS ECR & EC2
├── config/
│   └── config.yaml                 # Paths config
├── params.yaml                     # Model hyperparameters config
├── dvc.yaml                        # DVC pipeline stages
├── requirements.txt                # Dependencies
├── setup.py                        # Python packaging setup
├── Dockerfile                      # Containerization setup
├── app.py                          # Flask prediction API & serving
├── templates/
│   └── index.html                  # Premium HTML frontend
├── static/
│   ├── css/
│   │   └── style.css               # Modern styling
│   └── js/
│       └── app.js                  # Frontend prediction logic
└── src/
    └── kidneyClassifier/
        ├── __init__.py
        ├── config/
        │   ├── __init__.py
        │   └── configuration.py    # Configuration Manager
        ├── entity/
        │   ├── __init__.py
        │   └── config_entity.py    # Config Data Classes
        ├── components/
        │   ├── __init__.py
        │   ├── data_ingestion.py   # Download or generate dataset
        │   ├── prepare_base_model.py # Set up VGG16 model
        │   ├── model_training.py   # Train model
        │   └── model_evaluation.py # Evaluate model & log to MLflow
        ├── pipeline/
        │   ├── __init__.py
        │   ├── stage_01_data_ingestion.py
        │   ├── stage_02_prepare_base_model.py
        │   ├── stage_03_model_training.py
        │   ├── stage_04_model_evaluation.py
        │   └── prediction.py       # Inference pipeline
        └── utils/
            ├── __init__.py
            └── common.py           # Shared utilities
```

---

## Proposed Changes

### 1. Configurations & Hyperparameters

#### [NEW] [config.yaml](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/config/config.yaml)
Defines file paths for artifact management so we can change folders easily.
```yaml
artifacts_root: artifacts

data_ingestion:
  root_dir: artifacts/data_ingestion
  source_URL: https://github.com/entbmt/Branching-tutorial/raw/master/kidney-ct-scan-image.zip  # A small public test zip
  local_data_file: artifacts/data_ingestion/data.zip
  unzip_dir: artifacts/data_ingestion

prepare_base_model:
  root_dir: artifacts/prepare_base_model
  base_model_path: artifacts/prepare_base_model/base_model.h5
  updated_base_model_path: artifacts/prepare_base_model/base_model_updated.h5

training:
  root_dir: artifacts/training
  trained_model_path: artifacts/training/model.h5
```

#### [NEW] [params.yaml](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/params.yaml)
Hyperparameters for DVC parameters tuning and model training.
```yaml
AUGMENTATION: True
IMAGE_SIZE: [224, 224, 3]
BATCH_SIZE: 16
EPOCHS: 1
CLASSES: 4
LEARNING_RATE: 0.01
```

---

### 2. DVC Pipeline Stages (`src/kidneyClassifier/components/`)

#### [NEW] [data_ingestion.py](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/src/kidneyClassifier/components/data_ingestion.py)
Downloads the zip dataset. If the network fails or the zip doesn't work, it falls back to producing a local synthetic dataset with `Normal`, `Cyst`, `Tumor`, and `Stone` subdirectories filled with generated scan-like images. This guarantees that the training pipeline is 100% reproducible out-of-the-box.

#### [NEW] [prepare_base_model.py](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/src/kidneyClassifier/components/prepare_base_model.py)
Loads a base model (VGG16) from Keras applications, freezes weights, appends a customized dense softmax classifier head, and saves the architecture.

#### [NEW] [model_training.py](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/src/kidneyClassifier/components/model_training.py)
Prepares data generators (with augmentation if enabled), fits the model, and saves the trained weights to `artifacts/training/model.h5`.

#### [NEW] [model_evaluation.py](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/src/kidneyClassifier/components/model_evaluation.py)
Evaluates the model on validation data.
- Saves validation scores to `scores.json` (loss and accuracy).
- Integrates with **MLflow** using `mlflow.log_params` and `mlflow.log_metrics` to record hyperparameters and evaluation scores.

---

### 3. DVC Orchestration & CLI Pipeliners

#### [NEW] [dvc.yaml](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/dvc.yaml)
Connects all components using DVC to create an end-to-end reproducible flow.
```yaml
stages:
  data_ingestion:
    cmd: python src/kidneyClassifier/pipeline/stage_01_data_ingestion.py
    deps:
      - src/kidneyClassifier/pipeline/stage_01_data_ingestion.py
      - config/config.yaml
    outs:
      - artifacts/data_ingestion/kidney-ct-scan-image

  prepare_base_model:
    cmd: python src/kidneyClassifier/pipeline/stage_02_prepare_base_model.py
    deps:
      - src/kidneyClassifier/pipeline/stage_02_prepare_base_model.py
      - config/config.yaml
    params:
      - IMAGE_SIZE
      - LEARNING_RATE
      - CLASSES
    outs:
      - artifacts/prepare_base_model

  training:
    cmd: python src/kidneyClassifier/pipeline/stage_03_model_training.py
    deps:
      - src/kidneyClassifier/pipeline/stage_03_model_training.py
      - artifacts/data_ingestion/kidney-ct-scan-image
      - artifacts/prepare_base_model
      - config/config.yaml
    params:
      - IMAGE_SIZE
      - BATCH_SIZE
      - EPOCHS
      - AUGMENTATION
    outs:
      - artifacts/training/model.h5

  evaluation:
    cmd: python src/kidneyClassifier/pipeline/stage_04_model_evaluation.py
    deps:
      - src/kidneyClassifier/pipeline/stage_04_model_evaluation.py
      - artifacts/data_ingestion/kidney-ct-scan-image
      - artifacts/training/model.h5
      - config/config.yaml
    params:
      - IMAGE_SIZE
      - BATCH_SIZE
    metrics:
      - scores.json:
          cache: false
```

---

### 4. Serving Web Application

#### [NEW] [app.py](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/app.py)
A standard, robust Flask app. Features:
- Serves predictions at `/predict` (accepts base64/file upload).
- Predicts class names (`Normal`, `Cyst`, `Tumor`, `Stone`).
- Fallback serving: If the model has not been trained, it will gently notify the user, or use a basic pre-trained model fallback if available.

#### [NEW] [templates/index.html](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/templates/index.html)
A stunning, responsive, dark-themed UI built with:
- **Aesthetic Visuals**: Deep-space gradients, glassmorphism containers, clean typography (using Google Fonts Outfit and Inter).
- **Responsive Elements**: Drag-and-drop file upload zone, instant preview of uploaded scan image, a beautifully animated prediction button, loading state spinners, and detailed interactive prediction cards with confidence scores.
- **Ease of Use**: Fully client-side JS integrations for clean interactions.

---

### 5. Deployment Configurations

#### [NEW] [Dockerfile](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/Dockerfile)
Containerizes the Flask web app for easy local execution or remote deployment.
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir -r requirements.txt
EXPOSE 8080
CMD ["python", "app.py"]
```

#### [NEW] [.github/workflows/main.yaml](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/.github/workflows/main.yaml)
Standard AWS deployment workflow using ECR (Elastic Container Registry) and EC2 (Elastic Compute Cloud).
1. Triggers on pushes to the `main` branch.
2. Builds the Docker image.
3. Logs into AWS and pushes the image to ECR.
4. SSHs into the EC2 instance, pulls the new image, kills any running container, and starts the new container on port 8080.

---

## Verification Plan

### Automated Pipeline Execution
We will verify that the DVC pipeline works end-to-end:
1. Initialize DVC: `dvc init`
2. Run data ingestion, model prep, training, and evaluation in one command:
   ```bash
   dvc repro
   ```
3. Check that `scores.json` is generated correctly.
4. Verify that MLflow logging functions without errors.

### Manual Verification
1. Run the Flask server locally:
   ```bash
   python app.py
   ```
2. Open `http://localhost:8080` in a browser.
3. Upload a sample image, click predict, and verify the prediction is correctly displayed.
4. Test container build and run:
   ```bash
   docker build -t kidney-app .
   docker run -p 8080:8080 kidney-app
   ```
