from flask import Flask, request, jsonify, render_template
import os
import sys
from flask_cors import CORS, cross_origin
from kidneyClassifier.utils.common import decodeImage
from kidneyClassifier.pipeline.prediction import PredictionPipeline

app = Flask(__name__)
CORS(app)

class ClientApp:
    def __init__(self):
        self.filename = "inputImage.jpg"
        self.classifier = None

@app.route("/", methods=['GET'])
@cross_origin()
def home():
    """
    Renders the beautiful index front-end page.
    """
    return render_template('index.html')

@app.route("/train", methods=['GET', 'POST'])
@cross_origin()
def trainRoute():
    """
    Triggers the end-to-end model training pipeline.
    """
    try:
        print("Triggering the model training pipeline...")
        # Run main.py using the exact same python executable to ensure venv compatibility
        exit_code = os.system(f"{sys.executable} main.py")
        if exit_code == 0:
            return jsonify({
                "message": "Training pipeline completed successfully! Model is now trained and evaluated.",
                "status": "success"
            })
        else:
            return jsonify({
                "error": "Training pipeline execution failed. Check console/running_logs.log for details.",
                "status": "failure"
            }), 500
    except Exception as e:
        return jsonify({"error": str(e), "status": "error"}), 500

@app.route("/predict", methods=['POST'])
@cross_origin()
def predictRoute():
    """
    Accepts base64 encoded scan images, decodes them, passes them to our CNN model, and returns predictions.
    """
    try:
        image = request.json['image']
        clApp.filename = "inputImage.jpg"
        decodeImage(image, clApp.filename)
        
        clApp.classifier = PredictionPipeline(clApp.filename)
        result = clApp.classifier.predict()
        return jsonify(result)
    except FileNotFoundError as e:
        return jsonify({
            "error": "Model weight file not found.",
            "not_trained": True,
            "message": "The VGG16 model has not been trained yet. Please click the 'Train Model' button to train it on the CT-scan dataset."
        }), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    clApp = ClientApp()
    # Serve on port 8080 (matching deployment configs)
    app.run(host='0.0.0.0', port=8080)
