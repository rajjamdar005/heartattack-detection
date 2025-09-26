# Heart Disease Prediction App

A Flask-based web application that uses machine learning to predict heart disease risk based on patient medical data.

## Features

- **AI-Powered Predictions**: Uses a trained Logistic Regression model from scikit-learn
- **Interactive Web Interface**: Clean Bootstrap-styled form with real-time predictions
- **Comprehensive Input Validation**: All 13 UCI Cleveland Heart Disease dataset features
- **Professional UI**: Responsive design with visual feedback and confidence scores

## Project Structure

```
heart-disease-prediction/
├── app.py                 # Flask web application
├── model.py              # Machine learning model training script
├── requirements.txt      # Python dependencies
├── model.pkl            # Trained Logistic Regression model
├── scaler.pkl           # Feature scaler for data preprocessing
├── test_app.py          # Application testing script
├── templates/
│   └── index.html       # Web interface template
└── README.md           # This file
```

## Installation

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the model** (if model.pkl and scaler.pkl don't exist):
   ```bash
   python model.py
   ```

3. **Run the Flask application**:
   ```bash
   python app.py
   ```

4. **Access the application**:
   Open your browser and go to: `http://localhost:5000`

## Usage

### Input Features

The application requires the following 13 medical parameters:

1. **Age** (years): Patient's age
2. **Sex**: Female (0) or Male (1)
3. **Chest Pain Type**: 
   - Typical Angina (0)
   - Atypical Angina (1)
   - Non-Anginal Pain (2)
   - Asymptomatic (3)
4. **Resting Blood Pressure** (mm Hg): Systolic pressure at rest
5. **Cholesterol** (mg/dl): Serum cholesterol level
6. **Fasting Blood Sugar**: > 120 mg/dl (No=0, Yes=1)
7. **Resting ECG Results**:
   - Normal (0)
   - ST-T Wave Abnormality (1)
   - Left Ventricular Hypertrophy (2)
8. **Maximum Heart Rate Achieved**: During exercise test
9. **Exercise Induced Angina**: No (0) or Yes (1)
10. **ST Depression (Oldpeak)**: Induced by exercise relative to rest
11. **Slope of Peak Exercise ST Segment**:
    - Upsloping (0)
    - Flat (1)
    - Downsloping (2)
12. **Number of Major Vessels** (0-3): Colored by fluoroscopy
13. **Thalassemia**:
    - Normal (0)
    - Fixed Defect (1)
    - Reversible Defect (2)
    - Other (3)

### Predictions

The application provides:
- **Binary Classification**: "High Risk of Heart Disease" or "No Heart Disease Detected"
- **Confidence Score**: Percentage indicating model certainty
- **Visual Feedback**: Color-coded results with appropriate icons

## Model Information

- **Algorithm**: Logistic Regression (scikit-learn)
- **Dataset**: Synthetic data based on UCI Cleveland Heart Disease dataset patterns
- **Features**: 13 medical parameters
- **Preprocessing**: StandardScaler for feature normalization
- **Accuracy**: ~84% on test data

## API Endpoints

### GET `/`
Returns the main web interface with the input form.

### POST `/predict`
Accepts form data with patient features and returns JSON prediction:

```json
{
  "success": true,
  "prediction": "High Risk of Heart Disease",
  "risk_level": "high",
  "confidence": "87.3%"
}
```

## Testing

Run the test script to verify the application:

```bash
# Start the Flask app in one terminal
python app.py

# Run tests in another terminal
python test_app.py
```

## Development

### Adding New Features
- Modify `app.py` for backend changes
- Update `templates/index.html` for frontend changes
- Retrain model with `model.py` if changing ML parameters

### Model Retraining
To retrain the model with new data or parameters:
1. Modify `model.py`
2. Run `python model.py`
3. Restart the Flask application

## Important Notes

⚠️ **Disclaimer**: This application is for educational and demonstration purposes only. It should not be used for actual medical diagnosis. Always consult healthcare professionals for medical advice.

## Dependencies

- Flask 2.3.3
- scikit-learn 1.3.0
- pandas 2.1.1
- numpy 1.24.3

## License

This project is for educational purposes and is provided as-is.

## Contact

For questions or issues, please refer to the project documentation.
