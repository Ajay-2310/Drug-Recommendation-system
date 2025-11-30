

####  RECOMMENDATION FUNCTION ####



from flask import Flask, render_template, request
import pandas as pd
import joblib
import numpy as np
import re

app = Flask(__name__)

# ---------------------------
# Load model and dataset
# ---------------------------
clf = joblib.load("drug_model.pkl")
df = pd.read_csv("drugs_side_effects_dataset.csv")

# ---------------------------
# Preprocessing (create derived columns)
# ---------------------------
# Pregnancy safety
df['pregnancy_category'] = df['pregnancy_category'].fillna('N')
df['pregnancy_safe'] = df['pregnancy_category'].apply(
    lambda x: 1 if str(x).strip().upper() in ['A', 'B', 'N'] else 0
)

# Alcohol interaction
df['alcohol_flag'] = df['alcohol'].apply(lambda x: 1 if isinstance(x, str) and 'X' in x else 0)

# Side effects count
def count_side_effects(text):
    if not isinstance(text, str) or text.strip() == "":
        return 0
    parts = re.split(r'[;,]| and |\n', text)
    parts = [p.strip() for p in parts if p and p.strip() != ""]
    return len(parts)

df['side_effects'] = df['side_effects'].fillna('')
df['side_effects_count'] = df['side_effects'].apply(count_side_effects)

# Other numeric columns
df['activity_num'] = pd.to_numeric(df['activity'], errors='coerce').fillna(0)
df['rating_num'] = pd.to_numeric(df['rating'], errors='coerce').fillna(0)
df['no_of_reviews'] = pd.to_numeric(df['no_of_reviews'], errors='coerce').fillna(0)
df['drug_classes_len'] = df['drug_classes'].fillna('').apply(lambda x: len(str(x)))

# ---------------------------
# Features for model
# ---------------------------
features = ['side_effects_count', 'no_of_reviews', 'pregnancy_safe', 'alcohol_flag', 'drug_classes_len']

# ---------------------------
# Recommend drugs function
# ---------------------------
def recommend_drugs(medical_condition, pregnant=False, avoid_alcohol_interaction=False, top_n=5):
    cond = str(medical_condition).strip().lower()
    mask_condition = df['medical_condition'].fillna('').str.lower().str.contains(cond, na=False)
    candidates = df[mask_condition].copy()

    if candidates.shape[0] == 0:
        mask_alt = df['medical_condition_description'].fillna('').str.lower().str.contains(cond, na=False)
        candidates = df[mask_alt].copy()
    if candidates.shape[0] == 0:
        return pd.DataFrame([])

    if pregnant:
        candidates = candidates[candidates['pregnancy_safe'] == 1]
    if avoid_alcohol_interaction:
        candidates = candidates[candidates['alcohol_flag'] == 0]
    if candidates.shape[0] == 0:
        return pd.DataFrame([])

    X_cand = candidates[features]
    probs = clf.predict_proba(X_cand)[:, 1]
    candidates = candidates.assign(recommend_prob=probs)

    # Normalize for combined score
    eps = 1e-9
    r_norm = (candidates['rating_num'] - candidates['rating_num'].min()) / (
        candidates['rating_num'].max() - candidates['rating_num'].min() + eps
    )
    a_norm = (candidates['activity_num'] - candidates['activity_num'].min()) / (
        candidates['activity_num'].max() - candidates['activity_num'].min() + eps
    )
    se_norm = 1 - (candidates['side_effects_count'] - candidates['side_effects_count'].min()) / (
        candidates['side_effects_count'].max() - candidates['side_effects_count'].min() + eps
    )

    combined_score = 0.45 * candidates['recommend_prob'] + 0.25 * r_norm + 0.20 * a_norm + 0.10 * se_norm
    candidates = candidates.assign(combined_score=combined_score)

    cols = [
        'drug_name', 'generic_name', 'drug_classes', 'activity_num', 'rating_num',
        'no_of_reviews', 'pregnancy_category', 'csa', 'alcohol', 'side_effects',
        'recommend_prob', 'combined_score', 'drug_link'
    ]

    return candidates.sort_values(['combined_score'], ascending=False)[cols].head(top_n).reset_index(drop=True)

# ---------------------------
# Flask route
# ---------------------------
@app.route("/", methods=["GET", "POST"])
def home():
    recommendations = None
    if request.method == "POST":
        condition = request.form.get("condition")
        pregnant = request.form.get("pregnant") == "on"
        avoid_alcohol = request.form.get("avoid_alcohol") == "on"
        top_n = int(request.form.get("top_n", 5))

        recommendations = recommend_drugs(condition, pregnant, avoid_alcohol, top_n)

    return render_template("index.html", recommendations=recommendations)

# ---------------------------
# Run the app
# ---------------------------
if __name__ == "__main__":
    app.run(debug=True)
