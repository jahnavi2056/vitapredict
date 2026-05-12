import os, pickle
import numpy as np
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.http import require_POST

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
ML_DIR   = os.path.join(BASE_DIR, "ml")

def _load(name):
    with open(os.path.join(ML_DIR, name), "rb") as f:
        return pickle.load(f)

model       = _load("model.pkl")
encoders    = _load("encoders.pkl")
label_enc   = _load("label_enc.pkl")
feature_cols= _load("feature_cols.pkl")

CAT_COLS = ["gender","smoking_status","alcohol_consumption","exercise_level",
            "diet_type","sun_exposure","income_level","latitude_region"]

DISEASE_INFO = {
    "Healthy": {
        "icon": "✦",
        "color": "#34d399",
        "desc": "Your nutritional profile looks healthy. Maintain your current diet and lifestyle.",
        "tips": ["Keep up regular physical activity", "Maintain balanced vitamin intake", "Continue routine health checkups"]
    },
    "Anemia": {
        "icon": "⬡",
        "color": "#f87171",
        "desc": "Indicators suggest possible anemia — often linked to low B12, folate, or iron levels.",
        "tips": ["Increase iron-rich foods (legumes, leafy greens, fortified cereals)", "Boost Vitamin B12 intake (eggs, dairy, or supplements for vegetarians)", "Consider folate supplementation", "Consult a hematologist for a full blood panel"]
    },
    "Rickets_Osteomalacia": {
        "icon": "◈",
        "color": "#fbbf24",
        "desc": "Indicators suggest possible Rickets or Osteomalacia — linked to Vitamin D and calcium deficiency.",
        "tips": ["Increase sun exposure (15–30 min daily)", "Eat Vitamin D-rich foods (fatty fish, fortified dairy)", "Ensure adequate calcium intake (dairy, tofu, almonds)", "Consider Vitamin D3 + K2 supplementation"]
    },
}

VITAMINS = [
    ("vitamin_a_percent_rda",  "Vitamin A %RDA",   100),
    ("vitamin_c_percent_rda",  "Vitamin C %RDA",   100),
    ("vitamin_d_percent_rda",  "Vitamin D %RDA",   80),
    ("vitamin_e_percent_rda",  "Vitamin E %RDA",   100),
    ("vitamin_b12_percent_rda","Vitamin B12 %RDA", 100),
    ("folate_percent_rda",     "Folate %RDA",      100),
    ("calcium_percent_rda",    "Calcium %RDA",     100),
    ("iron_percent_rda",       "Iron %RDA",        100),
]

def predict_view(request):
    return render(request, "predictor/index.html", {"vitamins": VITAMINS})


@require_POST
def predict_api(request):
    try:
        data = {}
        for key in request.POST:
            if key == "csrfmiddlewaretoken":
                continue
            data[key] = request.POST[key]

        row = {}
        for col in feature_cols:
            val = data.get(col, 0)
            if col in CAT_COLS:
                le = encoders[col]
                try:
                    val = le.transform([str(val)])[0]
                except ValueError:
                    val = 0
            else:
                try:
                    val = float(val)
                except (ValueError, TypeError):
                    val = 0.0
            row[col] = val

        X = np.array([row[c] for c in feature_cols]).reshape(1, -1)
        pred_idx   = model.predict(X)[0]
        pred_proba = model.predict_proba(X)[0]
        pred_label = label_enc.inverse_transform([pred_idx])[0]

        classes = label_enc.classes_
        proba_dict = {cls: round(float(p)*100, 1) for cls, p in zip(classes, pred_proba)}
        confidence = round(float(pred_proba[pred_idx]) * 100, 1)

        info = DISEASE_INFO.get(pred_label, DISEASE_INFO["Healthy"])

        return JsonResponse({
            "status": "ok",
            "diagnosis": pred_label,
            "confidence": confidence,
            "probabilities": proba_dict,
            "color": info["color"],
            "icon": info["icon"],
            "desc": info["desc"],
            "tips": info["tips"],
        })
    except Exception as e:
        return JsonResponse({"status": "error", "message": str(e)}, status=400)
