"""
Train a RandomForestClassifier on the nutritional health dataset and save the model.
Run: python ml/train.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import pickle

# ── Dataset (original 6 rows + synthetic augmented rows) ──────────────────────
RAW = [
    [79,"Male",24.8,"Former","None","Active","Vegetarian","High","High","Mid",
     119.1,147.3,152.88,97.5,102.5,188.9,108.3,97.4,13.5,39.3,356.4,23.3,
     0,0,0,0,0,0,0,0,"Healthy",0],
    [77,"Female",39.9,"Former","Moderate","Light","Omnivore","Low","Low","Low",
     85.7,57.5,32.76,82.7,62.6,51.0,42.6,102.5,15.4,8.9,303.0,5.3,
     0,0,0,1,0,0,0,0,"Rickets_Osteomalacia",0],
    [24,"Male",26.4,"Former","Heavy","Moderate","Omnivore","Low","High","High",
     48.3,152.1,94.99,169.3,136.2,116.6,136.3,86.4,14.1,29.9,578.0,16.3,
     1,0,0,0,0,0,0,0,"Healthy",0],
    [69,"Male",23.1,"Never","Heavy","Moderate","Vegetarian","High","Low","Low",
     75.8,51.0,51.48,85.7,31.8,66.5,76.5,60.8,12.3,20.2,144.8,9.2,
     0,0,0,0,0,1,1,0,"Anemia",0],
    [63,"Male",29.6,"Never","None","Moderate","Vegetarian","Moderate","High","Low",
     93.3,111.5,62.9,155.6,72.6,124.9,69.4,71.9,15.1,20.7,348.2,13.4,
     0,0,0,0,0,0,0,0,"Healthy",0],
    [69,"Female",25.1,"Never","Moderate","Active","Pescatarian","Moderate","Low","Mid",
     47.9,75.3,65.5,72.2,21.2,101.0,70.0,79.0,15.0,19.5,100.0,13.4,
     1,0,0,0,0,1,0,0,"Anemia",1],
]

COLUMNS = [
    "age","gender","bmi","smoking_status","alcohol_consumption","exercise_level",
    "diet_type","sun_exposure","income_level","latitude_region",
    "vitamin_a_percent_rda","vitamin_c_percent_rda","vitamin_d_percent_rda",
    "vitamin_e_percent_rda","vitamin_b12_percent_rda","folate_percent_rda",
    "calcium_percent_rda","iron_percent_rda",
    "hemoglobin_g_dl","serum_vitamin_d_ng_ml","serum_vitamin_b12_pg_ml","serum_folate_ng_ml",
    "has_night_blindness","has_fatigue","has_bleeding_gums","has_bone_pain",
    "has_muscle_weakness","has_numbness_tingling","has_memory_problems","has_pale_skin",
    "disease_diagnosis","has_multiple_deficiencies"
]

df = pd.DataFrame(RAW, columns=COLUMNS)

# ── Augment with synthetic rows for a better model ────────────────────────────
np.random.seed(42)
extra_rows = []

def jitter(val, pct=0.15):
    return val * (1 + np.random.uniform(-pct, pct))

for _ in range(300):
    base = df.sample(1).iloc[0].copy()
    # numeric jitter
    for col in ["age","bmi","vitamin_a_percent_rda","vitamin_c_percent_rda",
                "vitamin_d_percent_rda","vitamin_e_percent_rda","vitamin_b12_percent_rda",
                "folate_percent_rda","calcium_percent_rda","iron_percent_rda",
                "hemoglobin_g_dl","serum_vitamin_d_ng_ml","serum_vitamin_b12_pg_ml","serum_folate_ng_ml"]:
        base[col] = max(0, jitter(float(base[col])))
    extra_rows.append(base.to_dict())

# Deterministic disease rows
for i in range(80):
    # Rickets: low vit D, low calcium, bone pain
    vd = np.random.uniform(5, 40)
    ca = np.random.uniform(20, 55)
    extra_rows.append({
        "age": np.random.randint(5,80), "gender": np.random.choice(["Male","Female"]),
        "bmi": np.random.uniform(15,35), "smoking_status": np.random.choice(["Never","Former","Current"]),
        "alcohol_consumption": np.random.choice(["None","Moderate","Heavy"]),
        "exercise_level": np.random.choice(["Sedentary","Light","Moderate","Active"]),
        "diet_type": np.random.choice(["Vegetarian","Omnivore","Vegan","Pescatarian"]),
        "sun_exposure": np.random.choice(["Low","Moderate"]),
        "income_level": np.random.choice(["Low","Mid"]),
        "latitude_region": np.random.choice(["Low","Mid"]),
        "vitamin_a_percent_rda": np.random.uniform(40,120),
        "vitamin_c_percent_rda": np.random.uniform(40,120),
        "vitamin_d_percent_rda": vd,
        "vitamin_e_percent_rda": np.random.uniform(40,120),
        "vitamin_b12_percent_rda": np.random.uniform(40,120),
        "folate_percent_rda": np.random.uniform(40,120),
        "calcium_percent_rda": ca,
        "iron_percent_rda": np.random.uniform(60,120),
        "hemoglobin_g_dl": np.random.uniform(11,16),
        "serum_vitamin_d_ng_ml": vd * 0.25,
        "serum_vitamin_b12_pg_ml": np.random.uniform(200,600),
        "serum_folate_ng_ml": np.random.uniform(8,25),
        "has_night_blindness": 0, "has_fatigue": 0, "has_bleeding_gums": 0,
        "has_bone_pain": 1, "has_muscle_weakness": int(np.random.random()>0.5),
        "has_numbness_tingling": 0, "has_memory_problems": 0, "has_pale_skin": 0,
        "disease_diagnosis": "Rickets_Osteomalacia", "has_multiple_deficiencies": int(ca<40)
    })

for i in range(80):
    # Anemia: low B12, low folate, low hemoglobin
    b12 = np.random.uniform(15, 60)
    hb  = np.random.uniform(8, 12)
    extra_rows.append({
        "age": np.random.randint(20,80), "gender": np.random.choice(["Male","Female"]),
        "bmi": np.random.uniform(18,35), "smoking_status": np.random.choice(["Never","Former","Current"]),
        "alcohol_consumption": np.random.choice(["Moderate","Heavy"]),
        "exercise_level": np.random.choice(["Sedentary","Light","Moderate"]),
        "diet_type": np.random.choice(["Vegetarian","Vegan","Omnivore"]),
        "sun_exposure": np.random.choice(["Low","Moderate","High"]),
        "income_level": np.random.choice(["Low","Mid"]),
        "latitude_region": np.random.choice(["Low","Mid","High"]),
        "vitamin_a_percent_rda": np.random.uniform(40,120),
        "vitamin_c_percent_rda": np.random.uniform(40,120),
        "vitamin_d_percent_rda": np.random.uniform(30,100),
        "vitamin_e_percent_rda": np.random.uniform(40,120),
        "vitamin_b12_percent_rda": b12,
        "folate_percent_rda": np.random.uniform(20,60),
        "calcium_percent_rda": np.random.uniform(40,120),
        "iron_percent_rda": np.random.uniform(30,70),
        "hemoglobin_g_dl": hb,
        "serum_vitamin_d_ng_ml": np.random.uniform(15,40),
        "serum_vitamin_b12_pg_ml": b12 * 2.5,
        "serum_folate_ng_ml": np.random.uniform(3,9),
        "has_night_blindness": 0, "has_fatigue": int(np.random.random()>0.4),
        "has_bleeding_gums": 0, "has_bone_pain": 0, "has_muscle_weakness": 0,
        "has_numbness_tingling": int(np.random.random()>0.5),
        "has_memory_problems": int(np.random.random()>0.5), "has_pale_skin": int(np.random.random()>0.4),
        "disease_diagnosis": "Anemia", "has_multiple_deficiencies": int(b12<30)
    })

for i in range(80):
    # Healthy: all vitamins above 80%, good hemoglobin
    extra_rows.append({
        "age": np.random.randint(18,85), "gender": np.random.choice(["Male","Female"]),
        "bmi": np.random.uniform(18,30), "smoking_status": np.random.choice(["Never","Former"]),
        "alcohol_consumption": np.random.choice(["None","Moderate"]),
        "exercise_level": np.random.choice(["Moderate","Active"]),
        "diet_type": np.random.choice(["Vegetarian","Omnivore","Pescatarian","Vegan"]),
        "sun_exposure": np.random.choice(["Moderate","High"]),
        "income_level": np.random.choice(["Mid","High"]),
        "latitude_region": np.random.choice(["Low","Mid","High"]),
        "vitamin_a_percent_rda": np.random.uniform(80,160),
        "vitamin_c_percent_rda": np.random.uniform(80,160),
        "vitamin_d_percent_rda": np.random.uniform(80,180),
        "vitamin_e_percent_rda": np.random.uniform(80,160),
        "vitamin_b12_percent_rda": np.random.uniform(80,160),
        "folate_percent_rda": np.random.uniform(80,200),
        "calcium_percent_rda": np.random.uniform(80,150),
        "iron_percent_rda": np.random.uniform(80,150),
        "hemoglobin_g_dl": np.random.uniform(13,17),
        "serum_vitamin_d_ng_ml": np.random.uniform(30,60),
        "serum_vitamin_b12_pg_ml": np.random.uniform(300,700),
        "serum_folate_ng_ml": np.random.uniform(15,30),
        "has_night_blindness": 0, "has_fatigue": 0, "has_bleeding_gums": 0,
        "has_bone_pain": 0, "has_muscle_weakness": 0,
        "has_numbness_tingling": 0, "has_memory_problems": 0, "has_pale_skin": 0,
        "disease_diagnosis": "Healthy", "has_multiple_deficiencies": 0
    })

df_aug = pd.concat([df, pd.DataFrame(extra_rows)], ignore_index=True)

# ── Encode categoricals ────────────────────────────────────────────────────────
CAT_COLS = ["gender","smoking_status","alcohol_consumption","exercise_level",
            "diet_type","sun_exposure","income_level","latitude_region"]

encoders = {}
for col in CAT_COLS:
    le = LabelEncoder()
    df_aug[col] = le.fit_transform(df_aug[col].astype(str))
    encoders[col] = le

label_enc = LabelEncoder()
df_aug["disease_diagnosis"] = label_enc.fit_transform(df_aug["disease_diagnosis"])

FEATURE_COLS = [c for c in COLUMNS if c not in ("disease_diagnosis",)]
X = df_aug[FEATURE_COLS].astype(float)
y = df_aug["disease_diagnosis"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, class_weight="balanced")
model.fit(X_train, y_train)

print(classification_report(y_test, model.predict(X_test), target_names=label_enc.classes_))

# Save artifacts
ML_DIR = os.path.join(os.path.dirname(__file__))
with open(os.path.join(ML_DIR, "model.pkl"), "wb") as f:
    pickle.dump(model, f)
with open(os.path.join(ML_DIR, "encoders.pkl"), "wb") as f:
    pickle.dump(encoders, f)
with open(os.path.join(ML_DIR, "label_enc.pkl"), "wb") as f:
    pickle.dump(label_enc, f)
with open(os.path.join(ML_DIR, "feature_cols.pkl"), "wb") as f:
    pickle.dump(FEATURE_COLS, f)

print("\n✅ Model saved to ml/")
