from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
import tensorflow as tf
import numpy as np
import pickle
import json
import re
import unicodedata
import emoji
import html
from ftfy import fix_text
from tensorflow.keras.preprocessing.sequence import pad_sequences
import os

# Custom layer
from custom_layers import SelfAttention


# -----------------------
# Paths
# -----------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "models", "my_model.keras")
TOKENIZER_PATH = os.path.join(BASE_DIR, "models", "tokenizer.pickle")
METADATA_PATH = os.path.join(BASE_DIR, "models", "metadata.json")


# -----------------------
# FastAPI app
# -----------------------
app = FastAPI(title="NSFW vs SFW Text Classifier")

model = None
tokenizer = None
MAX_LEN = None
CLASS_LABELS = None


# -----------------------
# Load artifacts
# -----------------------
@app.on_event("startup")
def load_artifacts():
    global model, tokenizer, MAX_LEN, CLASS_LABELS

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={"SelfAttention": SelfAttention}
    )

    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    with open(METADATA_PATH, "r") as f:
        metadata = json.load(f)

    MAX_LEN = metadata["max_len"]
    CLASS_LABELS = metadata["class_labels"]

    print("✅ Model & tokenizer loaded")


# -----------------------
# Preprocessing
# -----------------------
def preprocess_text(text):
    text = str(text)
    text = fix_text(text)
    text = unicodedata.normalize("NFKC", text)
    text = html.unescape(text)
    text = text.lower()

    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'@\w+', '', text)

    text = emoji.demojize(text)
    text = re.sub(r':[a-z0-9_]+:', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# -----------------------
# Prediction logic
# -----------------------
def predict_text(text):
    clean = preprocess_text(text)

    seq = tokenizer.texts_to_sequences([clean])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post")

    preds = model.predict(padded, verbose=0)[0]

    label_scores = {
        CLASS_LABELS[str(i)]: float(preds[i])
        for i in range(len(preds))
    }

    nsfw_labels = {"hate", "offensive"}

    nsfw_score = sum(v for k, v in label_scores.items() if k in nsfw_labels)
    sfw_score = sum(v for k, v in label_scores.items() if k not in nsfw_labels)

    final_label = "NSFW" if nsfw_score >= sfw_score else "SFW"

    return {
        "input": text,
        "clean_text": clean,
        "label": final_label,
        "binary_scores": {
            "NSFW": round(nsfw_score, 4),
            "SFW": round(sfw_score, 4),
        },
        "original_scores": {
            k: round(v, 4) for k, v in label_scores.items()
        }
    }


# -----------------------
# API endpoint
# -----------------------
@app.post("/predict")
def predict(text: str):
    return predict_text(text)


# -----------------------
# Home UI (Blue & White)
# -----------------------
@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html>
    <head>
        <title>NSFW vs SFW</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                background: linear-gradient(135deg, #e3f2fd, #bbdefb);
                height: 100vh;
                margin: 0;
                display: flex;
                justify-content: center;
                align-items: center;
            }
            .card {
                background: white;
                padding: 32px;
                width: 520px;
                border-radius: 18px;
                box-shadow: 0 10px 30px rgba(0,0,0,0.15);
            }
            textarea {
                width: 100%;
                height: 130px;
                padding: 12px;
                font-size: 15px;
                border-radius: 10px;
                border: 1px solid #ccc;
                resize: none;
            }
            button {
                width: 100%;
                margin-top: 16px;
                padding: 14px;
                border-radius: 12px;
                border: none;
                font-size: 16px;
                color: white;
                background: linear-gradient(135deg, #2196f3, #1565c0);
                cursor: pointer;
            }
            button:hover {
                background: linear-gradient(135deg, #1e88e5, #0d47a1);
            }
        </style>
    </head>
    <body>
        <div class="card">
            <h2>🔵 NSFW vs SFW Text Classifier</h2>
            <p>Analyze text content for safety and moderation.</p>
            <form method="post" action="/dashboard">
                <textarea name="text" placeholder="Enter text here..." required></textarea>
                <button type="submit">Analyze</button>
            </form>
        </div>
    </body>
    </html>
    """


# -----------------------
# Result UI (Blue & White)
# -----------------------
@app.post("/dashboard", response_class=HTMLResponse)
def dashboard(text: str = Form(...)):
    result = predict_text(text)

    nsfw = result["binary_scores"]["NSFW"] * 100
    sfw = result["binary_scores"]["SFW"] * 100

    badge_color = "#1565c0" if result["label"] == "NSFW" else "#2e7d32"

    return f"""
    <html>
    <head>
        <title>Result</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                background: linear-gradient(135deg, #e3f2fd, #bbdefb);
                margin: 0;
                padding: 40px;
            }}
            .card {{
                background: white;
                padding: 32px;
                max-width: 650px;
                margin: auto;
                border-radius: 18px;
                box-shadow: 0 10px 30px rgba(0,0,0,0.15);
            }}
            .badge {{
                background: {badge_color};
                padding: 10px 22px;
                border-radius: 30px;
                font-size: 20px;
                font-weight: bold;
                color: white;
                display: inline-block;
            }}
            .bar {{
                background: #e0e0e0;
                height: 18px;
                border-radius: 10px;
                margin-bottom: 12px;
            }}
            .fill-nsfw {{
                width: {nsfw}%;
                height: 100%;
                background: linear-gradient(90deg, #42a5f5, #1565c0);
                border-radius: 10px;
            }}
            .fill-sfw {{
                width: {sfw}%;
                height: 100%;
                background: linear-gradient(90deg, #66bb6a, #2e7d32);
                border-radius: 10px;
            }}
            pre {{
                background: #f5f5f5;
                padding: 12px;
                border-radius: 10px;
            }}
            a {{
                color: #1565c0;
                text-decoration: none;
                font-weight: bold;
            }}
        </style>
    </head>
    <body>
        <div class="card">
            <h2>📊 Prediction Result</h2>

            <p><b>Input:</b> {result['input']}</p>
            <p><b>Cleaned:</b> {result['clean_text']}</p>

            <div class="badge">{result['label']}</div>



            <a href="/">🔁 Try another</a>
        </div>
    </body>
    </html>
    """
