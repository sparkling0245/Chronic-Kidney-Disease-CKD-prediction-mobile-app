from flask import Flask, request, jsonify
import joblib
import numpy as np

# Load model and scaler
model = joblib.load("model_rf.pkl")
scaler = joblib.load("scaler.pkl")

# Create Flask app
app = Flask(__name__)

# Define expected features (without gender)
EXPECTED_FEATURES = ['age', 'blood_pressure', 'specific_gravity', 'albumin',
                     'bgr', 'blood_urea', 'serum_creatinine', 'hemoglobin']

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # Check all required fields
        if not all(feature in data for feature in EXPECTED_FEATURES):
            return jsonify({"error": "Missing required input fields"}), 400

        # Prepare input
        input_data = [
            float(data["age"]),
            float(data["blood_pressure"]),
            float(data["specific_gravity"]),
            float(data["albumin"]),
            float(data["bgr"]),
            float(data["blood_urea"]),
            float(data["serum_creatinine"]),
            float(data["hemoglobin"])
        ]

        # Scale and predict
        input_scaled = scaler.transform([input_data])
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]

        # Explanation logic (optional)
        primary_causes = []
        if float(data["blood_urea"]) > 50:
            primary_causes.append("High Blood Urea")
        if float(data["hemoglobin"]) < 10:
            primary_causes.append("Low Hemoglobin")

        recommendations = ["Consult a nephrologist", "Maintain a kidney-friendly diet"]

        return jsonify({
            "hasCKD": bool(prediction),
            "risk": "high" if probability > 0.75 else "moderate" if probability > 0.5 else "low",
            "probability": round(probability, 2),
            "primary_causes": primary_causes,
            "recommendations": recommendations,
            "feature_importance": {
                "blood_urea": float(data["blood_urea"]),
                "hemoglobin": float(data["hemoglobin"]),
                "serum_creatinine": float(data["serum_creatinine"])
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
