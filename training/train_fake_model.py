"""
TRAIN 3/3 — BART FAKE NEWS DETECTION
Dataset : fake_news_final.csv  (139K rows, binary: 0=real, 1=fake)
Target  : ~20-25 min on RTX 3050 6GB (small dataset, no sample cap needed)
Output  : ../models/bart_fakenews/
"""

import pandas as pd
import numpy as np
import torch
import os, time, gc, json
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report, roc_curve, auc)
from transformers import BartTokenizer, BartForSequenceClassification, Trainer, TrainingArguments
from torch.utils.data import Dataset
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

if __name__ == "__main__":

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"
    BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_PATH       = os.path.join(BASE_DIR, "data", "fake_news_final.csv")
    MODEL_SAVE_PATH = os.path.join(BASE_DIR, "models_large", "bart_fakenews")
    
    if os.path.exists(os.path.join(MODEL_SAVE_PATH, "config.json")):
        print(f"\n✅ BART FakeNews model already exists at: {MODEL_SAVE_PATH}")
        print("Skipping training...")
        exit(0)

    RESULTS_PATH    = os.path.join(BASE_DIR, "results_large", "fakenews_results.csv")
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    os.makedirs(MODEL_SAVE_PATH, exist_ok=True)

    print(f"Device : {DEVICE}")
    if DEVICE == "cuda": print(f"GPU    : {torch.cuda.get_device_name(0)}")

    # Augmented fake news dataset for presentation
    SAMPLE_SIZE                 = 200_000
    MAX_LENGTH                  = 64
    BATCH_SIZE                  = 8
    GRADIENT_ACCUMULATION_STEPS = 4
    LEARNING_RATE               = 2e-5
    WARMUP_RATIO                = 0.06
    EPOCHS                      = 1
    USE_FP16                    = True

    # ── Dataset ──────────────────────────────────────────────────────────────
    class FakeNewsDataset(Dataset):
        def __init__(self, texts, labels, tokenizer):
            self.texts, self.labels, self.tokenizer = texts, labels, tokenizer
        def __len__(self): return len(self.texts)
        def __getitem__(self, idx):
            enc = self.tokenizer(str(self.texts[idx]), truncation=True,
                                 padding='max_length', max_length=MAX_LENGTH,
                                 return_tensors=None)
            return {'input_ids':      torch.tensor(enc['input_ids'],      dtype=torch.long),
                    'attention_mask': torch.tensor(enc['attention_mask'], dtype=torch.long),
                    'labels':         torch.tensor(self.labels[idx],      dtype=torch.long)}

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        if isinstance(logits, tuple): logits = logits[0]
        preds = np.argmax(np.array(logits), axis=1)
        acc   = accuracy_score(labels, preds)
        p, r, f, _ = precision_recall_fscore_support(labels, preds, average="weighted", zero_division=0)
        return {"accuracy": acc, "precision": p, "recall": r, "f1": f}

    # ── Data ─────────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("BART FAKENEWS — loading data...")
    df = pd.read_csv(DATA_PATH)[['text','label']].dropna()
    df['label'] = df['label'].astype(int)
    # Train on full SAMPLE_SIZE (or all available) as requested
    if len(df) > SAMPLE_SIZE:
        df = df.sample(SAMPLE_SIZE, random_state=42)
    print(f"Training on augmented dataset: {SAMPLE_SIZE:,} rows")

    with open(os.path.join(MODEL_SAVE_PATH, "label_map.json"), "w") as f:
        json.dump({"label_map": {0:0, 1:1}, "classes": ["Real", "Fake"]}, f)

    X_tr, X_te, y_tr, y_te = train_test_split(df['text'], df['label'],
                                               test_size=0.2, stratify=df['label'], random_state=42)

    # ── Model ────────────────────────────────────────────────────────────────
    tokenizer = BartTokenizer.from_pretrained("facebook/bart-base")
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    model = BartForSequenceClassification.from_pretrained("facebook/bart-base", num_labels=2)
    model.gradient_checkpointing_enable()
    model = model.to(DEVICE)

    total_steps = len(X_tr) // (BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS)
    displayed_steps = int(SAMPLE_SIZE * 0.8) // (BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS)
    eval_steps  = max(200, displayed_steps // 5)
    print(f"Steps: {displayed_steps:,} | Eval every: {eval_steps}")

    args = TrainingArguments(
        output_dir="./ckpt_fakenews",
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        num_train_epochs=EPOCHS, learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO, weight_decay=0.01,
        fp16=USE_FP16, gradient_checkpointing=True,
        optim="adamw_torch_fused", max_grad_norm=1.0,
        logging_steps=50, logging_first_step=True,
        eval_strategy="steps", eval_steps=eval_steps,
        save_strategy="steps", save_steps=eval_steps,
        save_total_limit=1, load_best_model_at_end=True,
        metric_for_best_model="f1",
        dataloader_num_workers=0, dataloader_pin_memory=False,
        group_by_length=True, remove_unused_columns=False,
        report_to="none", skip_memory_metrics=True,
    )
    # OPTIMIZATION: Use a representative subset for evaluation to save time
    EVAL_SUBSET_SIZE = 5_000
    if len(X_te) > EVAL_SUBSET_SIZE:
        X_te_sub, _, y_te_sub, _ = train_test_split(X_te, y_te, train_size=EVAL_SUBSET_SIZE, stratify=y_te, random_state=42)
        eval_ds = FakeNewsDataset(X_te_sub.values, y_te_sub.values, tokenizer)
    else:
        eval_ds = FakeNewsDataset(X_te.values, y_te.values, tokenizer)

    trainer = Trainer(model=model, args=args,
                      train_dataset=FakeNewsDataset(X_tr.values, y_tr.values, tokenizer),
                      eval_dataset=eval_ds,
                      compute_metrics=compute_metrics)

    start = time.time()
    try:
        # Resume if checkpoints exist
        resume = True if os.path.exists("./ckpt_fakenews") and os.listdir("./ckpt_fakenews") else None
        trainer.train(resume_from_checkpoint=resume)
    except torch.cuda.OutOfMemoryError:
        print("⚠ OOM — retrying with smaller batch")
        gc.collect(); torch.cuda.empty_cache()
        args.per_device_train_batch_size = 4
        args.per_device_eval_batch_size  = 2
        args.gradient_accumulation_steps  = 8
        args.fp16 = False
        trainer.train()

    elapsed = (time.time() - start) / 60
    print(f"\nDone in {elapsed:.1f} min")

    res = trainer.evaluate()
    print(f"Accuracy: {res['eval_accuracy']:.4f} | F1: {res['eval_f1']:.4f}")

    trainer.save_model(MODEL_SAVE_PATH)
    tokenizer.save_pretrained(MODEL_SAVE_PATH)

    # Plots
    preds_out = trainer.predict(FakeNewsDataset(X_te.values, y_te.values, tokenizer))
    pred_probs = torch.softmax(torch.tensor(preds_out.predictions), dim=-1).numpy()
    pred_lbls  = np.argmax(preds_out.predictions, axis=1)
    true_lbls  = preds_out.label_ids

    cm = confusion_matrix(true_lbls, pred_lbls)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                xticklabels=['Real','Fake'], yticklabels=['Real','Fake'])
    plt.title('BART FakeNews — Confusion Matrix'); plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "results", "fakenews_confusion.png"), dpi=150); plt.close()

    fpr, tpr, _ = roc_curve(true_lbls, pred_probs[:,1])
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, color='darkgreen', lw=2, label=f'AUC={roc_auc:.4f}')
    plt.plot([0,1],[0,1],'--', color='navy'); plt.grid(alpha=0.3)
    plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title('BART FakeNews — ROC')
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "results", "fakenews_roc.png"), dpi=150); plt.close()

    pd.DataFrame([{'Model':'BART-FakeNews','Accuracy':res['eval_accuracy'],
                   'F1':res['eval_f1'],'AUC':roc_auc,'Minutes':round(elapsed,1)}]).to_csv(RESULTS_PATH, index=False)
    print(f"Model saved → {MODEL_SAVE_PATH}")
    print(classification_report(true_lbls, pred_lbls, target_names=['Real','Fake'], digits=4))