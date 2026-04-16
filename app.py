from flask import Flask, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Debug info
print("Working dir:", os.getcwd())
print("Files:", os.listdir())

# Load model
MODEL_PATH = "fraud_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("❌ fraud_model.pkl not found. Train model first.")

model = joblib.load(MODEL_PATH)

print("✅ Model Loaded Successfully")
print("Model:", type(model))


@app.route('/')
def home():
    return "💳 Fraud Detection API Running"


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # Expected features
        feature_names = [
            "Time","V1","V2","V3","V4","V5","V6","V7","V8","V9","V10",
            "V11","V12","V13","V14","V15","V16","V17","V18","V19",
            "V20","V21","V22","V23","V24","V25","V26","V27","V28","Amount"
        ]

        # Validate input
        for f in feature_names:
            if f not in data:
                return jsonify({"error": f"Missing field: {f}"}), 400

        # Convert input
        x = np.array([[data[f] for f in feature_names]])

        # Prediction
        prediction = model.predict(x)[0]
        probability = model.predict_proba(x)[0][1]

        return jsonify({
            "fraud": int(prediction),
            "probability": float(probability)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True)