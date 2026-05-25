/* ==========================================================================
   NephroAI JS Logic - Web Interface Controller & API Integration
   ========================================================================== */

document.addEventListener("DOMContentLoaded", () => {
    // UI Elements
    const dropZone = document.getElementById("drop-zone");
    const fileInput = document.getElementById("file-input");
    const uploadPrompt = document.getElementById("upload-prompt");
    const previewContainer = document.getElementById("preview-container");
    const imagePreview = document.getElementById("image-preview");
    const btnRemove = document.getElementById("btn-remove");
    const btnPredict = document.getElementById("btn-predict");
    const btnTrain = document.getElementById("btn-train");
    
    // States panels
    const emptyResults = document.getElementById("empty-results");
    const loadingState = document.getElementById("loading-state");
    const resultsState = document.getElementById("results-state");
    const loadingText = document.getElementById("loading-text");
    
    // Results details
    const predictionBadge = document.getElementById("prediction-badge");
    const confidencePercentage = document.getElementById("confidence-percentage");
    const confidenceFill = document.getElementById("confidence-fill");
    const findingsDesc = document.getElementById("findings-desc");
    
    // Status and toast
    const statusIndicator = document.getElementById("status-indicator");
    const statusText = document.getElementById("status-text");
    const toast = document.getElementById("toast");
    const toastTitle = document.getElementById("toast-title");
    const toastMessage = document.getElementById("toast-message");
    const toastIcon = document.getElementById("toast-icon");
    const btnToastClose = document.getElementById("btn-toast-close");

    let base64Image = null;

    // --- Drag and Drop File Handlers ---
    
    // Trigger file selection on click
    dropZone.addEventListener("click", (e) => {
        if (e.target !== btnRemove && !btnRemove.contains(e.target)) {
            fileInput.click();
        }
    });

    // Handle file changes
    fileInput.addEventListener("change", (e) => {
        handleFiles(e.target.files);
    });

    // Drag events
    ["dragenter", "dragover"].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.add("dragover");
        }, false);
    });

    ["dragleave", "drop"].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.remove("dragover");
        }, false);
    });

    dropZone.addEventListener("drop", (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        handleFiles(files);
    }, false);

    // Process files and update preview
    function handleFiles(files) {
        if (files.length === 0) return;
        
        const file = files[0];
        if (!file.type.startsWith("image/")) {
            showToast("Invalid File Type", "Please upload a valid image file (JPG, JPEG, or PNG).", "error");
            return;
        }

        const reader = new FileReader();
        reader.readAsDataURL(file);
        
        reader.onloadstart = () => {
            btnPredict.disabled = true;
        };

        reader.onload = () => {
            base64Image = reader.result.split(",")[1];
            imagePreview.src = reader.result;
            
            // Toggle view containers
            uploadPrompt.classList.add("hidden");
            previewContainer.classList.remove("hidden");
            btnPredict.disabled = false;
            
            // Reset results state
            showPanel("empty");
        };

        reader.onerror = () => {
            showToast("File Error", "Could not read the uploaded image scan file.", "error");
        };
    }

    // Remove selected image
    btnRemove.addEventListener("click", (e) => {
        e.stopPropagation();
        fileInput.value = "";
        base64Image = null;
        imagePreview.src = "#";
        
        previewContainer.classList.add("hidden");
        uploadPrompt.classList.remove("hidden");
        btnPredict.disabled = true;
        
        showPanel("empty");
    });

    // --- Panel State Switching ---
    
    function showPanel(state) {
        emptyResults.classList.add("hidden");
        loadingState.classList.add("hidden");
        resultsState.classList.add("hidden");

        if (state === "empty") {
            emptyResults.classList.remove("hidden");
        } else if (state === "loading") {
            loadingState.classList.remove("hidden");
        } else if (state === "results") {
            resultsState.classList.remove("hidden");
        }
    }

    // --- Classification / Predict Route ---

    btnPredict.addEventListener("click", () => {
        if (!base64Image) return;

        showPanel("loading");
        loadingText.textContent = "Passing scan through pre-trained convolutional layers...";

        fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ image: base64Image })
        })
        .then(response => {
            if (!response.ok) {
                return response.json().then(err => { throw err; });
            }
            return response.json();
        })
        .then(data => {
            if (data && data.length > 0) {
                const res = data[0];
                displayPrediction(res.image, res.confidence);
            } else {
                throw new Error("Empty predictions list from server.");
            }
        })
        .catch(err => {
            console.error(err);
            showPanel("empty");
            
            if (err.not_trained) {
                showToast("Model Untrained", err.message || "The model needs to be trained before predicting.", "warning");
                updateSystemStatus("untrained");
            } else {
                showToast("Analysis Failed", err.error || "An unexpected error occurred during prediction.", "error");
            }
        });
    });

    // Update results panel with predictions
    function displayPrediction(label, confidence) {
        showPanel("results");
        
        // Clean previous classes
        predictionBadge.className = "badge";
        
        const pct = (confidence * 100).toFixed(1);
        confidencePercentage.textContent = `${pct}%`;
        
        // Animated filling effect
        confidenceFill.style.width = "0%";
        setTimeout(() => {
            confidenceFill.style.width = `${pct}%`;
        }, 100);

        // Apply class-specific styling and details
        let details = "";
        let lowerLabel = label.toLowerCase();
        predictionBadge.classList.add(lowerLabel);
        predictionBadge.textContent = label.toUpperCase();

        if (lowerLabel === "normal") {
            details = "No abnormalities detected. The kidney scan reflects a smooth and healthy contour. Tissue density and morphology are within expected normal physiological limits.";
            confidenceFill.style.background = "linear-gradient(90deg, #10b981 0%, #059669 100%)";
        } else if (lowerLabel === "cyst") {
            details = "Observation suggests a well-defined cortical fluid-filled cyst. Simple renal cysts are common, benign, and typically asymptomatic. Further diagnostic ultrasound or clinical correlation is recommended.";
            confidenceFill.style.background = "linear-gradient(90deg, #f59e0b 0%, #d97706 100%)";
        } else if (lowerLabel === "stone") {
            details = "High-density calcified shadow detected in the renal pelvis/collecting system, consistent with a kidney stone (renal calculus). Ultrasound shadowing simulated. Hydronephrosis should be assessed.";
            confidenceFill.style.background = "linear-gradient(90deg, #f97316 0%, #ea580c 100%)";
        } else if (lowerLabel === "tumor") {
            details = "High-intensity, irregular jagged mass lesion detected, strongly indicative of a solid tumor or renal cell carcinoma (RCC). Immediate consultation with a radiologist or urologist is highly recommended.";
            confidenceFill.style.background = "linear-gradient(90deg, #f43f5e 0%, #e11d48 100%)";
        }

        findingsDesc.textContent = details;
        showToast("Analysis Completed", `Kidney scan diagnosed as ${label} with ${pct}% confidence.`, "success");
    }

    // --- Pipeline Training Route ---

    btnTrain.addEventListener("click", () => {
        btnTrain.disabled = true;
        btnTrain.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> <span>Training...</span>';
        
        updateSystemStatus("training");
        showToast("Training Triggered", "The end-to-end MLOps pipeline (data ingestion, VGG16 model setup, training, and metrics logging) is now running on the local server. This may take 1-3 minutes.", "warning");

        fetch("/train", {
            method: "POST"
        })
        .then(response => {
            if (!response.ok) {
                return response.json().then(err => { throw err; });
            }
            return response.json();
        })
        .then(data => {
            showToast("Training Completed!", data.message || "Model trained successfully and saved.", "success");
            updateSystemStatus("active");
            
            // Re-enable predict button if image exists
            if (base64Image) {
                btnPredict.disabled = false;
            }
        })
        .catch(err => {
            console.error(err);
            showToast("Training Failed", err.error || "Could not successfully complete the training pipeline.", "error");
            updateSystemStatus("active");
        })
        .finally(() => {
            btnTrain.disabled = false;
            btnTrain.innerHTML = '<i class="fa-solid fa-gears"></i> <span>Train Pipeline</span>';
        });
    });

    // --- System Status Indicators ---

    function updateSystemStatus(status) {
        statusIndicator.className = "status-badge";
        
        if (status === "active") {
            statusIndicator.classList.add("status-ready");
            statusText.textContent = "System Active";
        } else if (status === "training") {
            statusIndicator.classList.add("status-warning");
            statusText.textContent = "Training Pipeline...";
        } else if (status === "untrained") {
            statusIndicator.classList.add("status-warning");
            statusText.textContent = "Needs Training";
        }
    }

    // --- Custom Notifications (Toast) System ---

    function showToast(title, message, type = "success") {
        toastTitle.textContent = title;
        toastMessage.textContent = message;
        
        // Remove existing icon and type classes
        toastIcon.className = "toast-icon";
        
        if (type === "success") {
            toastIcon.innerHTML = '<i class="fa-solid fa-circle-check" style="color: #10b981;"></i>';
            toast.style.borderColor = "rgba(16, 185, 129, 0.2)";
        } else if (type === "warning") {
            toastIcon.innerHTML = '<i class="fa-solid fa-triangle-exclamation" style="color: #f59e0b;"></i>';
            toast.style.borderColor = "rgba(245, 158, 11, 0.2)";
        } else if (type === "error") {
            toastIcon.innerHTML = '<i class="fa-solid fa-circle-exclamation" style="color: #f43f5e;"></i>';
            toast.style.borderColor = "rgba(244, 63, 94, 0.2)";
        }

        toast.classList.remove("hidden");

        // Auto-dismiss after 6 seconds
        clearTimeout(window.toastTimer);
        window.toastTimer = setTimeout(() => {
            toast.classList.add("hidden");
        }, 6000);
    }

    btnToastClose.addEventListener("click", () => {
        toast.classList.add("hidden");
    });
});
