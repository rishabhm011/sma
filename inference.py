"""
inference.py — Loads all 3 trained models and runs unified prediction.
Called by app.py. Models are loaded once at startup (lazy singleton).
"""

import torch
import json
import os
import numpy as np
from transformers import (BartTokenizer, BartForSequenceClassification,
                          BertTokenizer, BertForSequenceClassification)

DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Sentiment label map ───────────────────────────────────────────────────────
SENTIMENT_DISPLAY = {
    -1: {"label": "Negative",      "emoji": "negative", "color": "#E24B4A"},
     0: {"label": "Neutral",       "emoji": "neutral",  "color": "#888780"},
     1: {"label": "Positive",      "emoji": "positive", "color": "#1D9E75"},
     4: {"label": "Very Positive", "emoji": "vpositive","color": "#0F6E56"},
}

_models = {}   # singleton cache

def _load_models():
    if _models: return

    sentiment_path = os.path.join(BASE_DIR, "models", "bart_sentiment")
    toxic_path     = os.path.join(BASE_DIR, "models", "bert_toxic")
    fakenews_path  = os.path.join(BASE_DIR, "models", "bart_fakenews")

    for path, name in [(sentiment_path, "sentiment"),
                       (toxic_path,     "toxic"),
                       (fakenews_path,  "fakenews")]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Model not found at '{path}'. "
                f"Please run training/train_{name}.py first."
            )

    # Sentiment — BART
    print(f"[inference] Loading BART-sentiment from {sentiment_path} ...")
    _models["sentiment_tok"] = BartTokenizer.from_pretrained(sentiment_path)
    _models["sentiment_mdl"] = BartForSequenceClassification.from_pretrained(sentiment_path).to(DEVICE).eval()
    with open(os.path.join(sentiment_path, "label_map.json")) as f:
        _models["sentiment_lmap"] = json.load(f)

    # Toxic — BERT
    print(f"[inference] Loading BERT-toxic from {toxic_path} ...")
    _models["toxic_tok"] = BertTokenizer.from_pretrained(toxic_path)
    _models["toxic_mdl"] = BertForSequenceClassification.from_pretrained(toxic_path).to(DEVICE).eval()

    # FakeNews — BART
    print(f"[inference] Loading BART-fakenews from {fakenews_path} ...")
    _models["fakenews_tok"] = BartTokenizer.from_pretrained(fakenews_path)
    _models["fakenews_mdl"] = BartForSequenceClassification.from_pretrained(fakenews_path).to(DEVICE).eval()

    print(f"[inference] All models loaded on {DEVICE}.")


@torch.no_grad()
def _predict(tokenizer, model, text, max_length=64):
    inputs = tokenizer(text, return_tensors="pt", truncation=True,
                       padding=True, max_length=max_length).to(DEVICE)
    logits = model(**inputs).logits
    probs  = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    pred   = int(np.argmax(probs))
    return pred, probs


def analyze(text: str) -> dict:
    """
    Run all three models on the input text.
    Returns a dict with keys: sentiment, toxic, fakenews, summary
    """
    _load_models()
    text = text.strip()
    if not text:
        raise ValueError("Input text is empty.")

    # ── 1. Sentiment ──────────────────────────────────────────────────────────
    s_pred, s_probs = _predict(_models["sentiment_tok"], _models["sentiment_mdl"], text)
    lmap = _models["sentiment_lmap"]["label_map"]
    reverse_lmap = {v: int(k) for k, v in lmap.items()}   # {0:-1, 1:0, 2:1, 3:4}
    original_label = reverse_lmap[s_pred]
    s_info  = SENTIMENT_DISPLAY.get(original_label, {"label": str(original_label),
                                                      "color": "#888780"})
    s_class_labels = []
    for i, prob in enumerate(s_probs):
        orig = reverse_lmap[i]
        s_class_labels.append({
            "label": SENTIMENT_DISPLAY.get(orig, {}).get("label", str(orig)),
            "prob":  round(float(prob) * 100, 1)
        })

    # ── 2. Toxicity ───────────────────────────────────────────────────────────
    t_pred, t_probs = _predict(_models["toxic_tok"], _models["toxic_mdl"], text)
    t_result = {
        "label":      "Toxic"     if t_pred == 1 else "Non-Toxic",
        "is_toxic":   t_pred == 1,
        "confidence": round(float(t_probs[t_pred]) * 100, 1),
        "toxic_prob": round(float(t_probs[1]) * 100, 1),
        "safe_prob":  round(float(t_probs[0]) * 100, 1),
        "color":      "#E24B4A"   if t_pred == 1 else "#1D9E75",
    }

    # ── 3. Fake News ──────────────────────────────────────────────────────────
    f_pred, f_probs = _predict(_models["fakenews_tok"], _models["fakenews_mdl"], text)
    f_result = {
        "label":      "Fake News" if f_pred == 1 else "Real News",
        "is_fake":    f_pred == 1,
        "confidence": round(float(f_probs[f_pred]) * 100, 1),
        "fake_prob":  round(float(f_probs[1]) * 100, 1),
        "real_prob":  round(float(f_probs[0]) * 100, 1),
        "color":      "#E24B4A"   if f_pred == 1 else "#1D9E75",
    }

    # ── Summary risk score (0–100) ────────────────────────────────────────────
    # Weighted: toxicity 40%, fakeness 40%, negativity 20%
    neg_score   = round(float(s_probs[reverse_lmap.get(-1, 0)]) * 100, 1) if -1 in reverse_lmap.values() else 0
    risk_score  = round(0.4 * t_result["toxic_prob"] +
                        0.4 * f_result["fake_prob"]  +
                        0.2 * neg_score, 1)
    risk_label  = ("High Risk" if risk_score >= 60 else
                   "Medium Risk" if risk_score >= 30 else "Low Risk")
    risk_color  = ("#E24B4A" if risk_score >= 60 else
                   "#EF9F27" if risk_score >= 30 else "#1D9E75")

    return {
        "sentiment": {
            "label":      s_info["label"],
            "confidence": round(float(s_probs[s_pred]) * 100, 1),
            "color":      s_info["color"],
            "breakdown":  s_class_labels,
        },
        "toxic":    t_result,
        "fakenews": f_result,
        "summary": {
            "risk_score": risk_score,
            "risk_label": risk_label,
            "risk_color": risk_color,
            "word_count": len(text.split()),
            "char_count": len(text),
        }
    }