import requests
import json

# Test the web service prediction functionality
def test_prediction():
    url = "http://localhost:5000/predict"
    
    # Start the web service in the background first
    import subprocess
    import time
    import os
    
    # Start the web service
    process = subprocess.Popen(['python', 'web_service_test.py'])
    
    # Wait a bit for the server to start
    time.sleep(5)
    
    try:
        # Prepare the test image
        with open('test_xray.jpg', 'rb') as f:
            files = {'image': ('test_xray.jpg', f, 'image/jpeg')}
            response = requests.post(url, files=files)
        
        print(f"Prediction response: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        
    except Exception as e:
        print(f"Error during prediction test: {e}")
    finally:
        # Kill the subprocess
        process.terminate()
        process.wait()

def test_health():
    url = "http://localhost:5000/health"
    
    try:
        response = requests.get(url)
        print(f"Health check response: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
    except Exception as e:
        print(f"Error connecting to web service: {e}")

if __name__ == "__main__":
    print("Testing health endpoint...")
    test_health()
    
    print("\nTesting prediction endpoint...")
    test_prediction()