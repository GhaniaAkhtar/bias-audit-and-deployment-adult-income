# Bias Audit & Fair Deployment — Adult Income Classifier

**AI Track — Combined Difficulty Task** (merges Session 7: Responsible AI / Bias & Evaluation, and Session 8: Deploying ML Models)

A classifier is only as trustworthy as the audit trail it carries into production. This project trains an income classifier on a dataset with a protected attribute, proves *where* it is unfair, applies a targeted mitigation, and deploys it as an API that exposes its own fairness findings — not just its predictions.

---

## 📊 Overview

| | |
|---|---|
| **Dataset** | [UCI Adult Income](https://archive.ics.uci.edu/dataset/2/adult) (32,561 rows) |
| **Task** | Binary classification — predict income `>50K` vs `<=50K` |
| **Sensitive attribute** | `sex` (Male / Female) |
| **Model** | Logistic Regression |
| **Deployment** | Flask REST API (containerized with Docker) |

---

## 🔍 Part A — Bias & Evaluation

### Baseline results
| Metric | Overall |
|---|---|
| Accuracy | 80.5% |
| Precision | 68.4% |
| Recall | 35.7% |
| F1 Score | 46.9% |

### Subgroup breakdown (Sex)
| Metric | Male | Female |
|---|---|---|
| Recall | 0.3825 | **0.2204** |
| F1 Score | 0.4941 | **0.3186** |

### Fairness metrics
| Metric | Value | Threshold |
|---|---|---|
| Demographic Parity Difference | 0.1229 | ~0 is fair |
| **Disparate Impact Ratio** | **0.2617** | ≥ 0.8 (fails 80% rule) |
| Equalized Odds Difference (Recall gap) | 0.1621 | ~0 is fair |

### Diagnosis (evidence-backed)
1. **Label bias** — the *true* `>50K` rate in training data is 10.8% for Female vs 30.6% for Male, a historical/societal pattern baked into the labels themselves.
2. **Proxy feature** — `relationship` (Husband/Wife/etc.) is almost perfectly split by sex (13,192 Male records marked "Husband" vs 1 Female), letting the model recover gender indirectly even with `sex` present as a feature.

### Mitigation: removing the `relationship` proxy feature
| Metric | Before | After | Change |
|---|---|---|---|
| Accuracy | 0.8055 | 0.7987 | −0.68% |
| Disparate Impact Ratio | 0.2617 | 0.4578 | +75% |
| Equalized Odds Difference | 0.1621 | 0.0251 | −85% |

**Result:** a large fairness gain for a small accuracy cost. The gap is narrowed, though not fully closed — the deployed model still carries a known, documented limitation.

---

## 🚀 Part B — Deployment

Flask API wrapping the *mitigated* model (the specific audited model, not a fresh unaudited one).

### Routes
| Route | Method | Description |
|---|---|---|
| `/` | GET | Health check + route list |
| `/predict` | POST | Returns prediction, probability, and model version |
| `/fairness-report` | GET | Returns the full Part A fairness audit as JSON |

### Example request
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
        "age": 42, "workclass": 4, "fnlwgt": 200000, "education": 9,
        "education-num": 13, "marital-status": 2, "occupation": 4,
        "race": 4, "sex": "Male", "capital-gain": 5000,
        "capital-loss": 0, "hours-per-week": 50, "native-country": 39
      }'
```

### Run locally
```bash
pip install -r requirements.txt
python app.py
```

### Run with Docker
```bash
docker build -t bias-audit-api .
docker run -p 5000:5000 bias-audit-api
```

---

## 📁 Files

| File | Purpose |
|---|---|
| `bias_audit_adult_income.py` | Full Part A pipeline: training, subgroup metrics, fairness metrics, diagnosis, mitigation |
| `app.py` | Flask API (Part B) |
| `Dockerfile` / `requirements.txt` | Containerization |
| `model_mitigated.pkl` | Serialized mitigated model |
| `fairness_report.json` | Saved fairness audit served by `/fairness-report` |
| `Part_C_Reflection.docx` | Written reflection on why fairness endpoints matter |

---

## 💭 Why this is harder than either session alone

Session 7 alone only asks for a static bias analysis. Session 8 alone only asks for a model behind an endpoint. This project requires the deployed API to carry the audit forward: `/fairness-report` serves the exact findings from Part A about the exact model running behind `/predict` — deployment accountable to the audit, not separate from it.
