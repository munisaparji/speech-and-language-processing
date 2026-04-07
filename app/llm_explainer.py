import os
import requests

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")


def generate_llm_explanation(selected_symptoms, prediction, confidence, rag_text):
    if not OPENROUTER_API_KEY:
        return None, False, "OPENROUTER_API_KEY not set"

    url = "https://openrouter.ai/api/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }

    symptom_text = ", ".join(
        s.replace("_", " ") for s in selected_symptoms
    ) if selected_symptoms else "Not provided"

    prompt = f"""
You are explaining the output of a disease prediction system.

Selected symptoms: {symptom_text}
Predicted disease: {prediction}
Confidence: {confidence}
Context: {rag_text}

Explain clearly:
- why this disease was predicted
- how symptoms relate
- keep it simple
- mention it's NOT a medical diagnosis
- keep it short
"""

    data = {
        "model": "openrouter/free",  # 🔥 FREE AUTO MODEL
        "messages": [
            {"role": "user", "content": prompt}
        ]
    }

    try:
        response = requests.post(url, headers=headers, json=data, timeout=30)
        response.raise_for_status()

        result = response.json()
        text = result["choices"][0]["message"]["content"]

        return text, True, None

    except Exception as e:
        return None, False, str(e)