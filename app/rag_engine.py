from pathlib import Path

import joblib
import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"


class RAGEngine:
    def __init__(self):
        self.index = joblib.load(MODELS_DIR / "rag_index.joblib")
        self.df = self.index["df"]
        self.embeddings = self.index["embeddings"]
        self.encoder_name = self.index["encoder_name"]
        self.encoder = SentenceTransformer(self.encoder_name)

    def retrieve(self, predicted_disease: str, symptoms: list[str], top_k: int = 3):
        query = f"Disease: {predicted_disease}. Symptoms: {', '.join(symptoms)}"
        q = self.encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        scores = np.dot(self.embeddings, q)
        top_idx = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_idx:
            row = self.df.iloc[idx]
            results.append({
                "disease": row["disease"],
                "paragraph": row["paragraph"],
                "score": float(scores[idx]),
            })
        return results
