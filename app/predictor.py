from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np

from rag_engine import RAGEngine

BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"


class DiseasePredictor:
    def __init__(self):
        self.model = joblib.load(MODELS_DIR / "best_model.joblib")
        self.label_encoder = joblib.load(MODELS_DIR / "label_encoder.joblib")
        self.feature_columns = joblib.load(MODELS_DIR / "feature_columns.joblib")
        self.rag = RAGEngine()

    def _vectorize(self, symptoms: List[str]):
        row = {col: 0 for col in self.feature_columns}
        normalized = {s.strip().lower().replace(" ", "_") for s in symptoms if s.strip()}
        for sym in normalized:
            if sym in row:
                row[sym] = 1
        return row

    def predict(self, symptoms: List[str]) -> Dict:
        x = self._vectorize(symptoms)
        X = [list(x.values())]

        pred_idx = int(self.model.predict(X)[0])
        pred_label = self.label_encoder.inverse_transform([pred_idx])[0]

        probas = None
        top_predictions = []
        confidence = None

        if hasattr(self.model, "predict_proba"):
            probas = self.model.predict_proba(X)[0]
            top_idx = np.argsort(probas)[::-1][:3]
            top_predictions = [
                {
                    "disease": self.label_encoder.inverse_transform([int(i)])[0],
                    "probability": round(float(probas[i]), 4),
                }
                for i in top_idx
            ]
            confidence = round(float(np.max(probas)), 4)

        evidence = self.rag.retrieve(pred_label, symptoms, top_k=3)
        retrieval_score = round(float(evidence[0]["score"]), 4) if evidence else None

        explanation = self.build_explanation(pred_label, symptoms, confidence, evidence)

        return {
            "prediction": pred_label,
            "confidence": confidence,
            "retrieval_score": retrieval_score,
            "top_predictions": top_predictions,
            "evidence": evidence,
            "explanation": explanation,
            "encoded_input": x,
        }

    @staticmethod
    def build_explanation(prediction, symptoms, confidence, evidence):
        symptom_text = ", ".join(symptoms)
        base = (
            f"The model predicts {prediction} based on the symptom pattern: {symptom_text}. "
        )
        if confidence is not None:
            base += f"The calibrated model confidence for the top class is {confidence:.2%}. "

        if evidence:
            top_para = evidence[0]["paragraph"]
            base += (
                "The RAG module then retrieved the most relevant medical paragraph for the predicted disease. "
                f"Retrieved evidence says: {top_para} "
            )

        base += (
            "This makes the system explainable because it does not only output a disease name. "
            "It also shows the supporting medical description that matches the symptom pattern."
        )
        return base
