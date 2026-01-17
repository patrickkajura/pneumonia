# Pneumonia Detection Web Service

This is a web service for detecting pneumonia from chest X-ray images using a PyTorch deep learning model.

## Features

- RESTful API for pneumonia detection
- Web interface for uploading and analyzing images
- Support for common image formats (PNG, JPG, JPEG, GIF)
- Health check endpoint
- Error handling and validation

## Deployment on Render

### Prerequisites

- A trained model file named `best_pneumonia_model.pth` must be available in the root directory
- The model file should contain the state dictionary for a ResNet18 model with the appropriate architecture

### Deployment Steps

1. Connect your GitHub repository to Render
2. Render will automatically detect the `render.yaml` file and deploy the service
3. The service will be accessible at the URL provided by Render

### Environment Configuration

- Port: Render automatically sets the `$PORT` environment variable
- Model file: Place `best_pneumonia_model.pth` in the root directory of your repository
- An `app.py` entry point file is provided to ensure proper deployment on Render

### Important Note About Model File

Since the model file is typically large (>100MB), it's not recommended to store it in the Git repository. Instead:
1. Upload the model file to your Render service using the file manager
2. Or use Render's persistent disk feature to store the model file
3. The application will look for the model file in multiple locations:
   - Current directory: `best_pneumonia_model.pth`
   - Models subdirectory: `models/best_pneumonia_model.pth`
   - Persistent storage: `/app/models/best_pneumonia_model.pth`

## API Endpoints

- `GET /` - Home page with upload form
- `POST /predict` - Upload an image and get pneumonia prediction
- `GET /health` - Health check endpoint
- `POST /api/predict` - Alternative API endpoint for programmatic access

## API Usage

### Using cURL:
```bash
curl -X POST -F "image=@chest_xray.jpg" https://your-render-service-url.onrender.com/predict
```

### Response Format:
```json
{
  "prediction": "Pneumonia",
  "confidence": 0.8765,
  "confidence_percent": 87.65,
  "filename": "chest_xray.jpg"
}
```

## Local Development

To run locally for testing:

```bash
pip install -r requirements.txt
python web_service.py
```

The service will be available at `http://localhost:5000`

## Requirements

- Python 3.7+
- PyTorch
- Torchvision
- Pillow
- Flask
- Gunicorn (for production)

## Model Architecture

The service expects a ResNet18 model with:
- Custom classifier with dropout and linear layer for 2 classes (Normal, Pneumonia)
- State dictionary saved in the format: `{'model_state_dict': model.state_dict()}`