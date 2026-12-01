
import joblib
import joblib
import traceback
import joblib

# Save the complete trained model or pipeline
joblib.dump(model, "bank_credit_model.pkl")
model = joblib.load("bank_credit_model.pkl")


try:
    model = joblib.load("bank_credit_model.pkl")

    print("Model loaded successfully!")
    print("Model type:", type(model))

except Exception:
    traceback.print_exc()

try:
    model = joblib.load("bank_credit_model.pkl")

    print("Model loaded successfully!")
    print("Model type:", type(model))

    print("Features:",
          getattr(model, "feature_names_in_", None))

except Exception as e:
    print("Model loading failed!")
    print("Error:", e)
