import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import pickle

def create_synthetic_heart_disease_data():
    """
    Create synthetic heart disease dataset with UCI Cleveland features.
    Features: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal
    """
    np.random.seed(42)
    n_samples = 1000
    
    # Generate synthetic data based on typical ranges for heart disease dataset
    data = {
        'age': np.random.randint(29, 78, n_samples),
        'sex': np.random.randint(0, 2, n_samples),  # 0=female, 1=male
        'cp': np.random.randint(0, 4, n_samples),   # chest pain type
        'trestbps': np.random.randint(94, 200, n_samples),  # resting blood pressure
        'chol': np.random.randint(126, 565, n_samples),     # cholesterol
        'fbs': np.random.randint(0, 2, n_samples),  # fasting blood sugar > 120 mg/dl
        'restecg': np.random.randint(0, 3, n_samples),      # resting ECG results
        'thalach': np.random.randint(71, 203, n_samples),   # max heart rate achieved
        'exang': np.random.randint(0, 2, n_samples), # exercise induced angina
        'oldpeak': np.random.uniform(0, 6.2, n_samples),    # ST depression
        'slope': np.random.randint(0, 3, n_samples), # slope of peak exercise ST segment
        'ca': np.random.randint(0, 4, n_samples),    # number of major vessels colored by fluoroscopy
        'thal': np.random.randint(0, 4, n_samples)   # thalassemia
    }
    
    df = pd.DataFrame(data)
    
    # Create target variable with some logic (simplified)
    # Higher risk factors increase probability of heart disease
    risk_score = (
        (df['age'] > 55) * 0.3 +
        (df['sex'] == 1) * 0.2 +
        (df['cp'] > 0) * 0.4 +
        (df['trestbps'] > 140) * 0.3 +
        (df['chol'] > 240) * 0.2 +
        (df['fbs'] == 1) * 0.1 +
        (df['thalach'] < 150) * 0.3 +
        (df['exang'] == 1) * 0.4 +
        (df['oldpeak'] > 1) * 0.3 +
        np.random.random(n_samples) * 0.5  # Add some randomness
    )
    
    # Convert to binary target (1 = heart disease, 0 = no heart disease)
    df['target'] = (risk_score > 1.5).astype(int)
    
    return df

def train_model():
    """Train Logistic Regression model and save it along with the scaler."""
    print("Creating synthetic heart disease dataset...")
    df = create_synthetic_heart_disease_data()
    
    # Separate features and target
    X = df.drop('target', axis=1)
    y = df['target']
    
    print(f"Dataset created with {len(df)} samples")
    print(f"Features: {list(X.columns)}")
    print(f"Target distribution: {y.value_counts().to_dict()}")
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale the features
    print("\nScaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Logistic Regression model
    print("Training Logistic Regression model...")
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate the model
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save the model and scaler
    print("\nSaving model and scaler...")
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    print("Model and scaler saved successfully!")
    print("Files created: model.pkl, scaler.pkl")
    
    return model, scaler

if __name__ == "__main__":
    train_model()
