import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import os
from flask import Flask, request, jsonify, render_template_string
import io
import base64
from werkzeug.utils import secure_filename
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PneumoniaPredictor:
    def __init__(self, model_path=None):
        """
        Initialize the pneumonia predictor

        Args:
            model_path (str): Path to the trained model file. If None, looks for 'best_pneumonia_model.pth'
        """
        if model_path is None:
            model_path = os.path.join(os.path.dirname(__file__), "best_pneumonia_model.pth")

        # Check if model file exists, and if not, look in common deployment locations
        if not os.path.exists(model_path):
            # Try looking in a models directory (common in deployment)
            model_path = os.path.join(os.path.dirname(__file__), "models", "best_pneumonia_model.pth")

        if not os.path.exists(model_path):
            # Try looking in the root directory
            model_path = "/app/models/best_pneumonia_model.pth"

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}. "
                                  f"Tried paths: {os.path.join(os.path.dirname(__file__), 'best_pneumonia_model.pth')}, "
                                  f"{os.path.join(os.path.dirname(__file__), 'models', 'best_pneumonia_model.pth')}, "
                                  f"/app/models/best_pneumonia_model.pth")

        # Set device - for Render deployment, we'll use CPU
        self.device = torch.device("cpu")  # Changed from auto-detection to CPU for Render compatibility
        logger.info(f"Using device: {self.device}")

        # Define the model architecture (same as in training)
        self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 2)  # 2 classes: Normal and Pneumonia
        )

        # Load the trained weights
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        # Define the transformation for inference
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Class names (these should match your training data)
        self.class_names = ['Normal', 'Pneumonia']  # Adjust if your classes are named differently

        logger.info("Model loaded successfully!")

    def predict_from_image(self, image):
        """
        Predict pneumonia from a PIL Image object

        Args:
            image (PIL.Image): Input chest X-ray image

        Returns:
            tuple: (predicted_class, confidence_score)
        """
        # Preprocess the image
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # Perform prediction
        with torch.no_grad():
            output = self.model(image_tensor)
            probabilities = torch.nn.functional.softmax(output, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

            predicted_class = self.class_names[predicted.item()]
            confidence_score = confidence.item()

        return predicted_class, confidence_score


# Initialize Flask app
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Initialize predictor globally
predictor = None

def initialize_predictor():
    global predictor
    try:
        predictor = PneumoniaPredictor()
        logger.info("Predictor initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize predictor: {str(e)}")
        logger.warning("Running in demo mode without model - predictions will not work until model is available")
        predictor = None

# Initialize predictor when the module is loaded
initialize_predictor()


def allowed_file(filename):
    """Check if uploaded file is allowed"""
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def home():
    """Home page with upload form"""
    html_template = '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Pneumonia Detection Service</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; }
            .container { max-width: 600px; margin: 0 auto; }
            .upload-form { border: 2px dashed #ccc; padding: 20px; text-align: center; }
            .result { margin-top: 20px; padding: 15px; border-radius: 5px; }
            .success { background-color: #d4edda; border: 1px solid #c3e6cb; }
            .error { background-color: #f8d7da; border: 1px solid #f5c6cb; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Pneumonia Detection Service</h1>
            <p>Upload a chest X-ray image to detect pneumonia</p>
            
            <form method="POST" action="/predict" enctype="multipart/form-data" class="upload-form">
                <input type="file" name="image" accept="image/*" required>
                <br><br>
                <button type="submit">Analyze Image</button>
            </form>
            
            <div style="margin-top: 30px;">
                <h3>API Usage:</h3>
                <p>You can also use this service programmatically:</p>
                <pre>curl -X POST -F "image=@xray.jpg" http://localhost:5000/predict</pre>
            </div>
        </div>
    </body>
    </html>
    '''
    return render_template_string(html_template)


@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint for pneumonia prediction"""
    global predictor

    if predictor is None:
        return jsonify({
            'error': 'Model not loaded properly',
            'message': 'The pneumonia detection model is not available. This may be due to missing model file in deployment.'
        }), 503  # Service unavailable
    
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    file = request.files['image']
    
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Please upload an image file (png, jpg, jpeg, gif)'}), 400
    
    try:
        # Secure the filename
        filename = secure_filename(file.filename)
        
        # Open and validate the image
        image = Image.open(file.stream).convert('RGB')
        
        # Make prediction
        predicted_class, confidence = predictor.predict_from_image(image)
        
        # Format confidence as percentage
        confidence_percent = round(confidence * 100, 2)
        
        return jsonify({
            'prediction': predicted_class,
            'confidence': confidence,
            'confidence_percent': confidence_percent,
            'filename': filename
        })
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return jsonify({
            'error': 'Prediction failed',
            'message': str(e)
        }), 500


@app.route('/health')
def health_check():
    """Health check endpoint"""
    status_code = 200 if predictor is not None else 503
    return jsonify({
        'status': 'healthy' if predictor is not None else 'degraded',
        'model_loaded': predictor is not None,
        'message': 'Service operational' if predictor is not None else 'Model not loaded - service in degraded mode'
    }), status_code


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """Alternative API endpoint for programmatic access"""
    return predict()


if __name__ == '__main__':
    # Run the app
    port = int(os.environ.get('PORT', 5000))  # Render sets PORT environment variable
    app.run(host='0.0.0.0', port=port, debug=False)