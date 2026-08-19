from flask import Flask, request, jsonify
import pickle
import json
import pandas as pd

app = Flask(__name__)

# Load model and fairness report once at startup
with open('model_mitigated.pkl', 'rb') as f:
    model = pickle.load(f)

with open('fairness_report.json', 'r') as f:
    fairness_report = json.load(f)

MODEL_VERSION = fairness_report['model_version']

# Feature order the model expects (must match training — 'relationship' excluded)
EXPECTED_FEATURES = fairness_report['features_used']

# Mappings used during training (LabelEncoder was alphabetical on the cleaned dataset)
# These are simplified manual mappings for common categories seen in Adult dataset
SEX_MAP = {"Male": 1, "Female": 0}

@app.route('/', methods=['GET'])
def home():
    return jsonify({
        "message": "Bias-Audited Income Prediction API",
        "model_version": MODEL_VERSION,
        "routes": ["/predict (POST)", "/fairness-report (GET)"]
    })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # Basic input validation
        required_fields = ["age", "workclass", "fnlwgt", "education", "education-num",
                            "marital-status", "occupation", "race", "sex",
                            "capital-gain", "capital-loss", "hours-per-week", "native-country"]

        missing = [f for f in required_fields if f not in data]
        if missing:
            return jsonify({"error": f"Missing required fields: {missing}"}), 400

        if not isinstance(data.get("age"), (int, float)) or data["age"] < 0 or data["age"] > 120:
            return jsonify({"error": "Invalid 'age': must be a number between 0 and 120"}), 400

        if data.get("sex") not in ["Male", "Female"]:
            return jsonify({"error": "Invalid 'sex': must be 'Male' or 'Female'"}), 400

        # NOTE: for simplicity in this demo, categorical fields (workclass, education, etc.)
        # are expected as pre-encoded integers EXCEPT 'sex', which we map here.
        input_row = data.copy()
        input_row["sex"] = SEX_MAP[data["sex"]]

        input_df = pd.DataFrame([input_row])[EXPECTED_FEATURES]

        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]

        result_label = ">50K" if prediction == 1 else "<=50K"

        return jsonify({
            "prediction": result_label,
            "probability_gt_50k": round(float(probability), 4),
            "model_version": MODEL_VERSION,
            "note": "This prediction comes from a model with a documented fairness gap for the Female subgroup. See /fairness-report."
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/fairness-report', methods=['GET'])
def fairness_report_route():
    return jsonify(fairness_report)

if __name__ == '__main__':
    app.run(debug=True, port=5000)

    # Print encoding mappings for reference (used when testing the API)
print("\n=== Encoding Mappings (for API testing) ===")
df_original = pd.read_csv(url, names=columns, na_values=" ?", skipinitialspace=True).dropna()
for col in ['workclass', 'education', 'marital-status', 'occupation', 'native-country']:
    le_temp = LabelEncoder()
    le_temp.fit(df_original[col])
    mapping = dict(zip(le_temp.classes_, le_temp.transform(le_temp.classes_)))
    print(f"\n{col}:")
    print(mapping)