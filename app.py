from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import os

app = Flask(__name__)

# Global variables to store model and scaler
model = None
scaler = None

def load_model_and_scaler():
    """Load the trained model and scaler from pickle files."""
    global model, scaler
    
    try:
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        print("Model and scaler loaded successfully!")
        return True
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please run 'python model.py' first to train and save the model.")
        return False
    except Exception as e:
        print(f"Unexpected error loading model: {e}")
        return False

@app.route('/')
def home():
    """Render the home page with the input form."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests."""
    try:
        # Check if model and scaler are loaded
        if model is None or scaler is None:
            return jsonify({
                'error': 'Model not loaded. Please ensure model.pkl and scaler.pkl exist.',
                'success': False
            })
        
        # Get form data
        features = []
        feature_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 
                        'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
        
        # Extract and validate input features
        for feature_name in feature_names:
            value = request.form.get(feature_name)
            if value is None or value == '':
                return jsonify({
                    'error': f'Missing value for {feature_name}',
                    'success': False
                })
            
            try:
                # Convert to appropriate data type
                if feature_name == 'oldpeak':
                    features.append(float(value))
                else:
                    features.append(int(value))
            except ValueError:
                return jsonify({
                    'error': f'Invalid value for {feature_name}: {value}',
                    'success': False
                })
        
        # Convert to numpy array and reshape for prediction
        features_array = np.array(features).reshape(1, -1)
        
        # Scale the features
        features_scaled = scaler.transform(features_array)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        prediction_proba = model.predict_proba(features_scaled)[0]
        
        # Prepare result
        if prediction == 1:
            result = "High Risk of Heart Disease"
            risk_level = "high"
            confidence = prediction_proba[1] * 100
        else:
            result = "No Heart Disease Detected"
            risk_level = "low"
            confidence = prediction_proba[0] * 100
        
        return jsonify({
            'prediction': result,
            'risk_level': risk_level,
            'confidence': f"{confidence:.1f}%",
            'success': True
        })
    
    except Exception as e:
        return jsonify({
            'error': f'Prediction error: {str(e)}',
            'success': False
        })

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return render_template('index.html'), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    return jsonify({
        'error': 'Internal server error occurred.',
        'success': False
    }), 500

if __name__ == '__main__':
    # Load model and scaler on startup
    if load_model_and_scaler():
        print("Starting Heart Disease Prediction App...")
        print("Access the app at: http://localhost:5000")
        app.run(debug=True, host='localhost', port=5000)
    else:
        print("Failed to load model. Please run 'python model.py' first.")
