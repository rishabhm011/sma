# SMA — Sentiment · Toxicity · Fake News Analyzer

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

Three transformer models integrated into one web application.

| Model | Task | Architecture | Dataset |
|-------|------|-------------|---------|
| BART-base | Sentiment (4-class) | Encoder-Decoder | sentiment_final.csv (1.89M) |
| BERT-base | Toxicity (binary) | Encoder | toxic_final.csv (507K) |
| BART-base | Fake News (binary) | Encoder-Decoder | fake_news_final.csv (139K) |

---

## Project Structure

```
sma/
├── training/
│   ├── train_bart_sentiment.py
│   ├── train_bert_toxic.py
│   └── train_fake_model.py
├── models/                  ← Auto-created by training scripts
│   ├── bart_sentiment/
│   ├── bert_toxic/
│   └── bart_fakenews/
├── data/                    ← Put your CSV files here
│   ├── sentiment_final.csv
│   ├── toxic_final.csv
│   └── fake_news_final.csv
├── results/                 ← Auto-created, stores metrics + plots
├── templates/
│   └── index.html
├── inference.py             ← Loads all 3 models, runs predictions
├── app.py                   ← Flask web server
├── auto_watcher.py
├── run_all_training.bat
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Place datasets
Copy all three CSV files into the `data/` folder:
```
data/sentiment_final.csv
data/toxic_final.csv
data/fake_news_final.csv
```

### 3. Train all three models
Run each training script. Each saves its model to `models/` (or `models_large/`).
```bash
# ~45-55 min on RTX 3050 6GB
python training/train_bart_sentiment.py

# ~30-35 min on RTX 3050 6GB
python training/train_bert_toxic.py

# ~20-25 min on RTX 3050 6GB
python training/train_fake_model.py
```

### 4. Launch the web app
```bash
python app.py
```
Open http://localhost:5000 in your browser.

---

## How It Works

### Training
- Each script loads its dataset, takes a stratified 100K sample (except fake_news which is only 139K so uses all rows), fine-tunes the transformer model for 1 epoch, saves the model weights + tokenizer + label map.
- All scripts use: FP16, TF32, gradient checkpointing, fused AdamW, eval_batch=4 to prevent VRAM spikes.

### Inference
`inference.py` loads all 3 models at startup (lazy, only once). For each `/analyze` request:
1. BART → 4-class sentiment probability distribution
2. BERT → binary toxic/non-toxic probabilities
3. BART → binary real/fake probabilities
4. Computes a unified risk score: `0.4 × toxic% + 0.4 × fake% + 0.2 × negative%`

### Web App
- Single-page Flask app, no JavaScript frameworks
- Ctrl+Enter to analyze
- Built-in example texts (4 presets)
- Analysis history (last 8 queries, click to reload)
- Dark mode UI

---

## Expected Results (approximate)

| Model | Accuracy | F1 |
|-------|----------|----|
| BART Sentiment | ~78-82% | ~77-81% |
| BERT Toxic | ~92-94% | ~91-93% |
| BART Fake News | ~93-96% | ~93-95% |

Results saved as CSV + confusion matrix PNG in `results/`.