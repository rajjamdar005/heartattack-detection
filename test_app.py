#!/usr/bin/env python3
"""
Quick test script for the Heart Disease Prediction App
"""

import requests
import json
import time

def test_flask_app():
    """Test the Flask application endpoints."""
    base_url = "http://localhost:5000"
    
    print("Testing Flask Heart Disease Prediction App")
    print("=" * 50)
    
    # Test data for prediction
    test_data = {
        'age': '63',
        'sex': '1',  # Male
        'cp': '3',   # Asymptomatic
        'trestbps': '145',
        'chol': '233',
        'fbs': '1',  # True
        'restecg': '0',
        'thalach': '150',
        'exang': '0',  # False
        'oldpeak': '2.3',
        'slope': '0',
        'ca': '0',
        'thal': '1'
    }
    
    try:
        # Test home page
        print("1. Testing home page...")
        response = requests.get(base_url, timeout=5)
        if response.status_code == 200:
            print("   ✅ Home page accessible")
        else:
            print(f"   ❌ Home page failed: {response.status_code}")
            return
        
        # Test prediction endpoint
        print("2. Testing prediction endpoint...")
        response = requests.post(f"{base_url}/predict", data=test_data, timeout=10)
        
        if response.status_code == 200:
            result = response.json()
            if result.get('success'):
                print("   ✅ Prediction successful!")
                print(f"   📊 Result: {result['prediction']}")
                print(f"   📈 Confidence: {result['confidence']}")
                print(f"   🎯 Risk Level: {result['risk_level']}")
            else:
                print(f"   ❌ Prediction failed: {result.get('error', 'Unknown error')}")
        else:
            print(f"   ❌ Prediction endpoint failed: {response.status_code}")
            
    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to Flask app.")
        print("   Please make sure the Flask app is running on localhost:5000")
        print("   Run: python app.py")
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")

if __name__ == "__main__":
    print("Note: This test requires the Flask app to be running.")
    print("Start the app with: python app.py")
    print("Then run this test in another terminal.")
    print("\nTesting in 3 seconds...")
    time.sleep(3)
    test_flask_app()
