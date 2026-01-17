import requests
import json

# Test the web service
def test_web_service():
    url = "http://localhost:5000/health"
    
    try:
        response = requests.get(url)
        print(f"Health check response: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
    except Exception as e:
        print(f"Error connecting to web service: {e}")

if __name__ == "__main__":
    test_web_service()