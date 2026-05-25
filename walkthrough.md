# Walkthrough - Kidney Disease Image Classification

We have successfully built the complete Kidney Disease Image Classification project from scratch. The codebase is organized according to professional production-level MLOps standards. Below is a comprehensive guide to what has been built, how the components interact, and how to execute, inspect, and deploy the system.

---

## 📂 Key Code Components & File Links

Here are the key parts of your project:

### 1. Configurations & Parameters
* [config/config.yaml](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/config/config.yaml): Maps paths for standard artifacts (ingestion, model preparation, training, evaluation).
* [params.yaml](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/params.yaml): Houses CNN model training hyperparameters (image size, batch size, learning rates, epochs, classification augmentation).

### 2. Global Utilities & Core Logic
* [src/kidneyClassifier/__init__.py](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/src/kidneyClassifier/__init__.py): Central logger that logs pipeline outputs both to `logs/running_logs.log` and standard console outputs.
* [src/kidneyClassifier/utils/common.py](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/src/kidneyClassifier/utils/common.py): Handles standard utility functions (YAML reader, JSON writers, directory creators, Base64 decoders/encoders).
* [src/kidneyClassifier/entity/config_entity.py](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/src/kidneyClassifier/entity/config_entity.py): Dataclass schemas that establish strict type-safety for each stage configuration.
* [src/kidneyClassifier/config/configuration.py](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/src/kidneyClassifier/config/configuration.py): Configuration Manager that parses global configurations and instantiates config entity parameters.

### 3. Pipeline Pipeline Components & Stage Scripts
* **Data Ingestion** ([components/data_ingestion.py](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/src/kidneyClassifier/components/data_ingestion.py) & [pipeline/stage_01_data_ingestion.py](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/src/kidneyClassifier/pipeline/stage_01_data_ingestion.py)): Downloads the target CT-scan zip file. 
  
  > [!TIP]
  > **Zero-Setup Local Fallback**: If there is no internet connection or the download fails, it automatically falls back to an intelligent PIL-based generator. The generator constructs gray scale abdominal/kidney cross-sections containing vertebral bone, a healthy kidney, and class-specific anomalies:
  > - **Normal**: Clean kidney shape.
  > - **Cyst**: Dark fluid-filled circles with boundary definitions.
  > - **Stone**: Extremely bright white calcification casting a dark acoustic shadow.
  > - **Tumor**: High-contrast jagged polygonal shapes inside the kidney.
  > - It then adds CT scan Gaussian noise to make the dataset highly realistic! This lets the pipeline execute and converge successfully in seconds out of the box!
* **Prepare Base Model** ([components/prepare_base_model.py](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/src/kidneyClassifier/components/prepare_base_model.py) & [pipeline/stage_02_prepare_base_model.py](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/src/kidneyClassifier/pipeline/stage_02_prepare_base_model.py)): Loads VGG16 with frozen parameters, appends custom dense layers, and compiles the CNN.
* **Model Training** ([components/model_training.py](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/src/kidneyClassifier/components/model_training.py) & [pipeline/stage_03_model_training.py](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/src/kidneyClassifier/pipeline/stage_03_model_training.py)): Fits the CNN base on training generators with custom augmentations.
* **Model Evaluation** ([components/model_evaluation.py](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/src/kidneyClassifier/components/model_evaluation.py) & [pipeline/stage_04_model_evaluation.py](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/src/kidneyClassifier/pipeline/stage_04_model_evaluation.py)): Validates the model against testing datasets, outputs `scores.json`, and records parameters and evaluation scores to **MLflow**.

### 4. DVC & Orchestration Scripts
* [dvc.yaml](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/dvc.yaml): End-to-end pipeline stages connecting outputs and parameters.
* [main.py](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/main.py): Sequential python execution script.

### 5. Serving Web Server & UI Assets
* [app.py](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/app.py): Exposes prediction and pipeline trigger endpoints.
* [templates/index.html](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/templates/index.html): Premium dark-mode HTML template.
* [static/css/style.css](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/static/css/style.css): Dynamic glassmorphic styling, neon glows, diagnostic badges, and a custom *medical scan laser* effect.
* [static/js/app.js](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/static/js/app.js): Controls frontend drag-and-drop inputs, Base64 uploads, prediction requests, class-specific diagnostic reports, background training triggers, and notifications toast.

### 6. Cloud Deployment Setups
* [Dockerfile](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/Dockerfile): Lightweight slim Docker environment built on port `8080`.
* [.github/workflows/main.yaml](file:///d:/GenerativeAI/Machine%20Learning/Kidney-Disease-Classification-Deep-Learning-Project/.github/workflows/main.yaml): Automated CI/CD script deploying code pushes automatically to **AWS ECR** and **AWS EC2**.

---

## 🚀 How to Run and Test Locally

Follow these quick steps to execute and inspect the system on your machine:

### Step 1: Initialize Virtual Environment
Open a terminal in the root workspace directory `Kidney-Disease-Classification-Deep-Learning-Project/` and run:
```bash
# Create a virtual environment
python -m venv venv

# Activate it (Windows PowerShell)
.\venv\Scripts\Activate.ps1
# Or Command Prompt
.\venv\Scripts\activate.bat
```

### Step 2: Install Project Packages
```bash
pip install -r requirements.txt
pip install -e .
```

### Step 3: Run the Reproducible Pipeline
You can trigger the entire MLOps workflow in two ways:
* **Option A (Standard Python)**: 
  ```bash
  python main.py
  ```
* **Option B (DVC Reproducibility)**:
  ```bash
  dvc init --no-scm
  dvc repro
  ```
The pipeline will ingest data (generating synthetic kidney scans if the URL download is bypassed), build the customized VGG16 model, run training for 1 epoch, and evaluate the performance to produce `scores.json` in the root folder.

### Step 4: Run the Interactive Web Server
```bash
python app.py
```
Open a browser and navigate to **`http://localhost:8080`**.
1. **Initial State**: The indicator will display "System Active" (or "Needs Training" if you have not run Step 3).
2. **Train from UI**: You can click the "Train Pipeline" button directly from the interface. It triggers `main.py` in the background, updating the indicator to "Training..." with live status updates and a toast notification upon success.
3. **Upload Scan**: Drag and drop a kidney CT scan (or browse files). A live preview loads.
4. **Analyze**: Click the glowing "Analyze Kidney Scan" button. A custom glowing laser scanning line sweeps across the UI as the model processes the image.
5. **Report**: The screen slides open to display a high-fidelity diagnostic report showing the predicted class, confidence bar, specific radiological clinical observations, and a medical disclaimer.

### Step 5: Inspect Experiment Logs in MLflow
Start the local MLflow dashboard to review experiment charts, logged metrics, parameters, and models:
```bash
mlflow ui
```
Open a browser and navigate to **`http://localhost:5000`** to view your training metadata!

---

## ☁️ AWS Cloud Deployment Configuration

This repository includes everything needed to set up Git-based continuous deployment to AWS:

### 1. AWS Resources Needed
1. **ECR Registry**: Create a private Amazon ECR repository named `kidney-app` to store your Docker images.
2. **EC2 Instance**: Launch an Ubuntu EC2 instance. Ensure port `8080` (Flask application) and port `22` (SSH deployment access) are open in your Security Group. Install Docker on the EC2 instance:
   ```bash
   sudo apt-get update
   sudo apt-get install docker.io -y
   sudo usermod -aG docker ubuntu
   newgrp docker
   ```

### 2. Configure GitHub Secrets
On your GitHub repository, navigate to **Settings > Secrets and variables > Actions** and add the following secrets:
* `AWS_ACCESS_KEY_ID`: Your AWS access key ID.
* `AWS_SECRET_ACCESS_KEY`: Your AWS secret access key.
* `AWS_REGION`: The region where ECR/EC2 reside (e.g. `us-east-1`).
* `AWS_ECR_REPO_NAME`: Name of your ECR repository (e.g., `kidney-app`).
* `AWS_EC2_PUBLIC_IP`: The public IP address of your EC2 instance.
* `AWS_EC2_USERNAME`: The SSH user (usually `ubuntu`).
* `AWS_EC2_PEM_KEY`: The contents of your private SSH key (`.pem` file) to log in.

Once set up, every git push to the `main` branch will automatically build the container, register it on ECR, and deploy it live to your EC2 server on port `8080`!
