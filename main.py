
from flask import Flask, request, jsonify
from xgboost import XGBClassifier
import pandas as pd
from pathlib import Path
# To load it later in a different script/session:
from xgboost import XGBClassifier
loaded_model = XGBClassifier()
loaded_model.load_model("bank_credit_model.json")

app = Flask(__name__)

# Load trained XGBoost model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "bank_credit_model.json"

model = XGBClassifier()
model.load_model(str(MODEL_PATH))

print("XGBoost model loaded successfully!")

# Get feature names
features = model.get_booster().feature_names
PREDICTION_LABELS = {
    0: "Good",
    1: "Poor",
    2: "Standard",
}


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Bank Credit Score Prediction API",
        "status": "Running"
    })


@app.route("/features", methods=["GET"])
def get_features():
    return jsonify({
        "features": features,
        "number_of_features": model.n_features_in_
    })


@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        if not isinstance(data, dict):
            return jsonify({
                "error": "Invalid JSON input"
            }), 400

        customer = data.get("features", data)

        if features is None:
            return jsonify({
                "error": "Model feature names are unavailable"
            }), 400

        missing = [
            col for col in features
            if col not in customer
        ]

        if missing:
            return jsonify({
                "error": "Missing features",
                "missing_features": missing
            }), 400

        input_data = pd.DataFrame(
            [[customer[col] for col in features]],
            columns=features
        )

        prediction_code = int(model.predict(input_data)[0])
        if prediction_code not in PREDICTION_LABELS:
            return jsonify({
                "success": False,
                "error": f"Unknown prediction class: {prediction_code}"
            }), 500

        return jsonify({
            "success": True,
            "prediction": str(prediction_code),
            "prediction_label": PREDICTION_LABELS[prediction_code],
            "message": "Credit score predicted successfully"
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
