import os
import joblib
import numpy as np
import pandas as pd

from flask import Flask, render_template, request
from sklearn.metrics.pairwise import cosine_similarity

from llm_explainer import generate_llm_explanation

app = Flask(__name__)

# Paths relative to /app folder
MODEL_DIR = r"..\models"
DATA_PATH = r"..\data\processed\filtered_disease_dataset.csv"

print("Loading model artifacts...")

# Load ML artifacts
model = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
feature_columns = joblib.load(os.path.join(MODEL_DIR, "feature_columns.pkl"))

# Load RAG artifacts
rag_vectorizer = joblib.load(os.path.join(MODEL_DIR, "rag_vectorizer.pkl"))
rag_documents = joblib.load(os.path.join(MODEL_DIR, "rag_documents.pkl"))
rag_matrix = joblib.load(os.path.join(MODEL_DIR, "rag_matrix.pkl"))

# Load filtered dataset
df = pd.read_csv(DATA_PATH)
disease_col = df.columns[0]
symptom_cols = feature_columns
num_diseases = df[disease_col].nunique()
num_features = len(symptom_cols)


def get_top_predictions(model, input_df, label_encoder, top_k=3):
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(input_df)[0]
        top_indices = np.argsort(probs)[::-1][:top_k]

        results = []
        for idx in top_indices:
            disease = label_encoder.inverse_transform([idx])[0]
            confidence = round(float(probs[idx]) * 100, 2)
            results.append({
                "disease": disease,
                "confidence": confidence
            })
        return results

    pred_encoded = model.predict(input_df)[0]
    disease = label_encoder.inverse_transform([pred_encoded])[0]
    return [{
        "disease": disease,
        "confidence": None
    }]


def retrieve_explanation(predicted_disease):
    query_vec = rag_vectorizer.transform([predicted_disease])
    similarities = cosine_similarity(query_vec, rag_matrix).flatten()
    best_idx = int(np.argmax(similarities))
    return rag_documents[best_idx]["text"]


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    confidence = None
    explanation = None
    llm_explanation = None
    llm_enabled = False
    llm_error = None

    selected_symptoms = []
    top_predictions = []
    error_message = None

    if request.method == "POST":
        selected_symptoms = request.form.getlist("symptoms")

        if len(selected_symptoms) < 3:
            error_message = "Please select at least 3 symptoms for a more reliable prediction."
        else:
            input_vector = [1 if symptom in selected_symptoms else 0 for symptom in symptom_cols]
            input_df = pd.DataFrame([input_vector], columns=symptom_cols)

            # ML prediction
            top_predictions = get_top_predictions(model, input_df, label_encoder, top_k=3)
            prediction = top_predictions[0]["disease"]
            confidence = top_predictions[0]["confidence"]

            # RAG explanation
            explanation = retrieve_explanation(prediction)

            # LLM explanation
            llm_explanation, llm_enabled, llm_error = generate_llm_explanation(
                selected_symptoms=selected_symptoms,
                prediction=prediction,
                confidence=confidence if confidence is not None else "Not available",
                rag_text=explanation
            )

    return render_template(
        "index.html",
        symptoms=symptom_cols,
        prediction=prediction,
        confidence=confidence,
        explanation=explanation,
        llm_explanation=llm_explanation,
        llm_enabled=llm_enabled,
        llm_error=llm_error,
        selected_symptoms=selected_symptoms,
        top_predictions=top_predictions,
        error_message=error_message,
        num_diseases=num_diseases,
        num_features=num_features
    )


if __name__ == "__main__":
    app.run(debug=True)