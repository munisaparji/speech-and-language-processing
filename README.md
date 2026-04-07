# Explainable Disease Prediction System with Multi-Model ML + RAG

This project is a Windows-friendly prototype that predicts diseases from symptoms, compares multiple machine learning models, and explains the prediction using a paragraph-based Retrieval-Augmented Generation (RAG) pipeline.

## What is inside
- **Multi-model training**: Logistic Regression, Linear SVM, Random Forest, Gradient Boosting, Extra Trees, Naive Bayes
- **Optional deep models**: LSTM and GRU on symptom text sequences
- **Strong preprocessing**: symptom cleaning, deduplication, missing value handling, label encoding, train/validation/test split, calibration
- **Confidence-aware output**: top-3 predictions with calibrated confidence
- **RAG explanation**: paragraph knowledge base + sentence embeddings + retrieval + explanation builder
- **Flask website**: enter symptoms, view prediction, confidence, retrieved evidence, and explanation

## Dataset selected
The base ML dataset used by the project is:
**Final_Augmented_dataset_Diseases_and_Symptoms**
Kaggle: https://www.kaggle.com/datasets/dhivyeshrk/diseases-and-symptoms-dataset

Why this dataset:
1. It already maps symptom combinations to a disease label
2. It is structured enough for classical ML
3. It can also be converted into paragraph text for RAG retrieval support
4. It aligns with your project proposal PDF

## Folder structure
```text
disease_prototype/
├── app/
│   ├── app.py
│   ├── predictor.py
│   ├── rag_engine.py
│   ├── templates/
│   │   └── index.html
│   └── static/
│       └── style.css
├── scripts/
│   ├── prepare_dataset.py
│   ├── train_models.py
│   ├── train_deep_models.py
│   ├── build_rag_index.py
│   └── evaluate_models.py
├── data/
│   ├── disease_knowledge_paragraphs.csv
│   └── sample_symptom_input.txt
├── docs/
│   └── project_explanation.docx
├── requirements.txt
└── run_windows.bat
```

## Quick start on Windows

### 1) Create environment
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Download dataset
Use one of these:
- Download manually from Kaggle and place the CSV inside `data/raw/`
- Or use Kaggle API inside the provided script

Expected final training CSV path:
```text
data/raw/Final_Augmented_dataset_Diseases_and_Symptoms.csv
```

### 3) Prepare dataset
```bat
python scripts\prepare_dataset.py
```

### 4) Train classical ML models
```bat
python scripts\train_models.py
```

### 5) Optional deep models
```bat
python scripts\train_deep_models.py
```

### 6) Build RAG index
```bat
python scripts\build_rag_index.py
```

### 7) Run website
```bat
python app\app.py
```

Open:
```text
http://127.0.0.1:5000
```

## Where RAG is implemented
- `data/disease_knowledge_paragraphs.csv`: paragraph-level disease knowledge base
- `scripts/build_rag_index.py`: builds sentence-embedding index over paragraphs
- `app/rag_engine.py`: retrieves relevant paragraphs for the predicted disease and symptoms
- `app/predictor.py`: combines ML result + retrieved evidence into final explanation

## Why confidence is stronger here
This project does **not fake confidence**. It improves trust by:
- comparing multiple models
- calibrating probabilities
- reporting top-3 classes
- showing retrieved evidence paragraphs
- surfacing model confidence + retrieval match score

## Notes on LSTM and GRU
Because the main dataset is tabular symptom presence/absence data, classical ML is the natural baseline and usually performs best.  
LSTM and GRU are included as optional sequence models by converting selected symptoms into symptom text sequences. They are useful for experimentation and viva discussion, but the final deployed model can still be a calibrated classical model if it performs better.
