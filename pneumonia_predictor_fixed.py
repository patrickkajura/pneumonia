import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import os


class PneumoniaPredictor:
    def __init__(self, model_path=None):
        """
        Initialize the pneumonia predictor

        Args:
            model_path (str): Path to the trained model file. If None, looks for 'best_pneumonia_model.pth'
        """
        if model_path is None:
            model_path = os.path.join(os.path.dirname(__file__), "best_pneumonia_model.pth")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")

        # Set device - for Render deployment, we'll use CPU
        self.device = torch.device("cpu")  # Changed from auto-detection to CPU for Render compatibility
        print(f"Using device: {self.device}")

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

        print("Model loaded successfully!")

    def predict(self, image_path):
        """
        Predict pneumonia from a chest X-ray image

        Args:
            image_path (str): Path to the chest X-ray image

        Returns:
            tuple: (predicted_class, confidence_score)
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found at {image_path}")

        # Load and preprocess the image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # Perform prediction
        with torch.no_grad():
            output = self.model(image_tensor)
            probabilities = torch.nn.functional.softmax(output, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

            predicted_class = self.class_names[predicted.item()]
            confidence_score = confidence.item()

        return predicted_class, confidence_score

    def predict_batch(self, image_paths):
        """
        Predict pneumonia for multiple images

        Args:
            image_paths (list): List of paths to chest X-ray images

        Returns:
            list: List of tuples (image_path, predicted_class, confidence_score)
        """
        results = []
        for img_path in image_paths:
            try:
                pred_class, confidence = self.predict(img_path)
                results.append((img_path, pred_class, confidence))
            except Exception as e:
                print(f"Error processing {img_path}: {str(e)}")
                results.append((img_path, "ERROR", 0.0))

        return results


def main():
    """Example usage of the pneumonia predictor"""
    # Initialize the predictor
    try:
        predictor = PneumoniaPredictor()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Make sure the model file 'best_pneumonia_model.pth' exists in the directory.")
        return

    print("\nPneumonia Prediction System Ready!")
    print("Enter 'quit' to exit the program.\n")

    while True:
        image_path = input("Enter the path to a chest X-ray image: ").strip()

        if image_path.lower() == 'quit':
            break

        # Handle potential issues with the path (spaces, quotes, etc.)
        # Remove surrounding quotes if present
        image_path = image_path.strip().strip('"\'')
        
        try:
            predicted_class, confidence = predictor.predict(image_path)
            print(f"\nPrediction: {predicted_class}")
            print(f"Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
            print("-" * 50)
        except Exception as e:
            print(f"Error: {str(e)}")
            print("-" * 50)


if __name__ == "__main__":
    main()