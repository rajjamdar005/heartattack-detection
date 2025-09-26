# WARP.md

This file provides guidance to WARP (warp.dev) when working with code in this repository.

## Project Overview

This is a Flask-based web application that uses machine learning (Logistic Regression) to predict heart disease risk. The app processes 13 medical parameters from the UCI Cleveland Heart Disease dataset and provides binary classification with confidence scores through a responsive web interface.

## Essential Commands

### Development Workflow
```powershell
# Install dependencies
pip install -r requirements.txt

# Train the ML model (required before first run)
python model.py

# Start the Flask application
python app.py

# Run tests (requires app to be running in another terminal)
python test_app.py
```

### Testing Individual Components
```powershell
# Test model training only
python -c "from model import train_model; train_model()"

# Test Flask app without browser (using curl on Windows)
curl -X POST http://localhost:5000/predict -d "age=63&sex=1&cp=3&trestbps=145&chol=233&fbs=1&restecg=0&thalach=150&exang=0&oldpeak=2.3&slope=0&ca=0&thal=1"
```

## Architecture Overview

### Core Components
- **`app.py`**: Flask web server with two main endpoints (`/` for UI, `/predict` for ML inference)
- **`model.py`**: ML pipeline that generates synthetic training data and trains/saves the Logistic Regression model
- **`templates/index.html`**: Single-page responsive web interface with Bootstrap styling and JavaScript for AJAX predictions

### Data Flow
1. **Training Phase**: `model.py` creates synthetic heart disease data → trains Logistic Regression → saves `model.pkl` and `scaler.pkl`
2. **Prediction Phase**: Web form → Flask `/predict` endpoint → feature scaling → model inference → JSON response with risk assessment

### Key Architecture Patterns
- **Model Persistence**: ML model and StandardScaler are pickled and loaded at Flask startup
- **Feature Pipeline**: All inputs are validated, converted to numeric types, scaled using StandardScaler, then fed to the model
- **Error Handling**: Comprehensive validation at form level, Flask endpoint level, and JavaScript frontend level
- **Synthetic Data Generation**: Uses controlled randomization with medical parameter ranges plus risk scoring logic

### File Dependencies
- `model.pkl` and `scaler.pkl` must exist before running Flask app (created by `model.py`)
- Flask app gracefully handles missing model files with clear error messages
- Frontend depends on Bootstrap CDN for styling and icons

### Medical Feature Schema
The application expects exactly 13 features in this order:
`age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal`

All features are integers except `oldpeak` (float). The model expects scaled inputs via StandardScaler.

## Important Implementation Details

### Model Training Logic
- Generates 1000 synthetic samples with realistic medical parameter ranges
- Uses risk scoring formula combining multiple clinical factors
- Achieves ~84% accuracy on synthetic test data
- StandardScaler normalization is critical for model performance

### Flask App Behavior
- Loads model/scaler globally at startup (not per request)
- Returns structured JSON responses with prediction, confidence, and risk level
- Input validation prevents injection attacks and ensures data type consistency
- AJAX frontend prevents page reloads during predictions

### Testing Strategy
- `test_app.py` requires the Flask app to be running separately
- Tests both home page accessibility and prediction endpoint functionality
- Uses realistic medical test data for prediction validation

## Development Notes

### When Adding New Features
- Medical features require updating both the form in `index.html` and the feature extraction in `app.py`
- Model changes require retraining via `model.py` and restarting Flask
- The feature order in `feature_names` array must match the training data schema

### Common Issues
- **Missing Model Files**: Run `python model.py` if getting model loading errors
- **Port Conflicts**: Flask defaults to port 5000; modify `app.py` if needed
- **Dependency Issues**: All dependencies are pinned in `requirements.txt` for reproducibility

### Frontend Considerations
- Bootstrap classes and JavaScript are embedded in `index.html`
- Form validation happens both client-side (HTML5) and server-side (Flask)
- Results display uses color coding (green for low risk, red for high risk)
