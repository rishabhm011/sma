"""
TRAIN 1/3 — BART SENTIMENT ANALYSIS
Dataset : sentiment_final.csv  (1.89M rows, 4 classes: -1, 0, 1, 4)
Target  : ~45-55 min on RTX 3050 6GB
Output  : ../models/bart_sentiment/
"""

import pandas as pd
import numpy as np
import torch
import os, time, gc
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)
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

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # =============================
    # PATH CONFIGURATION
    # =============================
    CURRENT_DIR = os.getcwd()
    
    # Set up output paths early for check
    MODEL_SAVE_PATH = os.path.join(CURRENT_DIR, "..", "models_large", "bart_sentiment")
    if os.path.exists(os.path.join(MODEL_SAVE_PATH, "config.json")):
        print(f"\n✅ BART Sentiment model already exists at: {MODEL_SAVE_PATH}")
        print("Skipping training...")
        exit(0)
    print(f"Current directory: {CURRENT_DIR}")
    
    # Try different possible locations for the data file
    possible_paths = [
        os.path.join(CURRENT_DIR, "..", "data", "sentiment_final.csv"),
        os.path.join(CURRENT_DIR, "data", "sentiment_final.csv"),
        os.path.join(CURRENT_DIR, "..", "sentiment_final.csv"),
        r"..\data\sentiment_final.csv",
        r"data\sentiment_final.csv",
    ]
    
    DATA_PATH = None
    for path in possible_paths:
        if os.path.exists(path):
            DATA_PATH = path
            print(f"✅ Found data file at: {DATA_PATH}")
            break
    
    if DATA_PATH is None:
        print("\n❌ ERROR: Could not find sentiment_final.csv")
        print("Searched in:")
        for path in possible_paths:
            print(f"  - {path}")
        print("\nPlease check that the file exists in one of these locations.")
        exit(1)
    
    # Set up output paths
    # MODEL_SAVE_PATH already defined above
    RESULTS_PATH = os.path.join(CURRENT_DIR, "..", "results_large", "sentiment_results.csv")
    CKPT_PATH = os.path.join(CURRENT_DIR, "..", "ckpt_sentiment_large")
    
    os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    os.makedirs(CKPT_PATH, exist_ok=True)

    print(f"Device : {DEVICE}")
    if DEVICE == "cuda":
        print(f"GPU    : {torch.cuda.get_device_name(0)}")
        print(f"VRAM   : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Training parameters
    SAMPLE_SIZE                 = 200_000
    MAX_LENGTH                  = 64
    BATCH_SIZE                  = 8
    GRADIENT_ACCUMULATION_STEPS = 4
    LEARNING_RATE               = 3e-5
    WARMUP_RATIO                = 0.06
    EPOCHS                      = 1
    USE_FP16                    = True

    # ── Dataset ──────────────────────────────────────────────────────────────
    class SentimentDataset(Dataset):
        def __init__(self, texts, labels, tokenizer):
            self.texts = texts
            self.labels = labels
            self.tokenizer = tokenizer
        
        def __len__(self): 
            return len(self.texts)
        
        def __getitem__(self, idx):
            enc = self.tokenizer(
                str(self.texts[idx]), 
                truncation=True,
                padding='max_length', 
                max_length=MAX_LENGTH,
                return_tensors=None
            )
            return {
                'input_ids': torch.tensor(enc['input_ids'], dtype=torch.long),
                'attention_mask': torch.tensor(enc['attention_mask'], dtype=torch.long),
                'labels': torch.tensor(self.labels[idx], dtype=torch.long)
            }

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        if isinstance(logits, tuple): 
            logits = logits[0]
        preds = np.argmax(np.array(logits), axis=1)
        acc = accuracy_score(labels, preds)
        p, r, f, _ = precision_recall_fscore_support(labels, preds, average="weighted", zero_division=0)
        return {"accuracy": acc, "precision": p, "recall": r, "f1": f}

    # ── Data ─────────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("BART SENTIMENT — loading data...")
    print("="*60)
    
    df = pd.read_csv(DATA_PATH)
    print(f"Original dataset size: {len(df):,} rows")
    
    # Keep only needed columns and drop nulls
    df = df[['text', 'label']].dropna()
    df['label'] = df['label'].astype(int)
    
    # Get unique labels
    unique_labels = sorted(df['label'].unique())
    
    # FIX: Convert numpy int64 to Python int for JSON serialization
    label_map = {int(old): int(i) for i, old in enumerate(unique_labels)}
    df['label'] = df['label'].map(label_map)
    
    print(f"Classes found: {label_map}")
    print(f"Number of classes: {len(unique_labels)}")

    # Save label map for inference (with proper JSON serialization)
    with open(os.path.join(MODEL_SAVE_PATH, "label_map.json"), "w") as f:
        json.dump({
            "label_map": label_map,
            "sentiment_map": {-1: "Negative", 0: "Neutral", 1: "Positive", 4: "Very Positive"}
        }, f, indent=2)  # Added indent for readability

    # Sample if needed
    if len(df) > SAMPLE_SIZE:
        # Train on full SAMPLE_SIZE (200k) as requested
        df, _ = train_test_split(df, train_size=SAMPLE_SIZE, stratify=df['label'], random_state=42)
        print(f"Sampled to {SAMPLE_SIZE:,} rows (stratified)")
    else:
        print(f"Using all {SAMPLE_SIZE:,} rows")

    print("\nClass distribution in training set:")
    for label, count in df['label'].value_counts().sort_index().items():
        # Find original label (key from label_map where value equals current label)
        orig = [k for k, v in label_map.items() if v == label][0]
        print(f"  Class {orig}: {count:,} ({count/len(df)*100:.1f}%)")

    # Train/test split
    X_tr, X_te, y_tr, y_te = train_test_split(
        df['text'], df['label'],
        test_size=0.2, 
        stratify=df['label'], 
        random_state=42
    )
    print(f"\nTrain size: {int(SAMPLE_SIZE*0.8):,}")
    print(f"Test size: {int(SAMPLE_SIZE*0.2):,}")

    # ── Model ────────────────────────────────────────────────────────────────
    print("\nLoading BART tokenizer and model...")
    tokenizer = BartTokenizer.from_pretrained("facebook/bart-base")
    if tokenizer.pad_token is None: 
        tokenizer.pad_token = tokenizer.eos_token
        print(f"Set pad_token to: {tokenizer.pad_token}")
    
    model = BartForSequenceClassification.from_pretrained(
        "facebook/bart-base", 
        num_labels=len(unique_labels)
    )
    model.gradient_checkpointing_enable()
    model = model.to(DEVICE)
    print(f"Model parameters: {model.num_parameters():,}")

    # Calculate steps
    total_steps = len(X_tr) // (BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS)
    displayed_steps = int(SAMPLE_SIZE * 0.8) // (BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS)
    eval_steps = max(200, displayed_steps // 5)
    
    print(f"\nTraining statistics:")
    print(f"  Total steps: {displayed_steps:,}")
    print(f"  Effective batch size: {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
    print(f"  Evaluation every: {eval_steps} steps")
    print(f"  Estimated time: ~45-55 minutes")

    # Training arguments
    args = TrainingArguments(
        output_dir=CKPT_PATH,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        num_train_epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=0.01,
        fp16=USE_FP16,
        gradient_checkpointing=True,
        optim="adamw_torch",
        max_grad_norm=1.0,
        logging_steps=50,
        logging_first_step=True,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        # save_total_limit=1,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        group_by_length=True,
        remove_unused_columns=False,
        report_to="none",
        skip_memory_metrics=True,
    )
    
    # Create datasets
    train_dataset = SentimentDataset(X_tr.values, y_tr.values, tokenizer)
    
    # OPTIMIZATION: Use a representative subset for evaluation to save time
    EVAL_SUBSET_SIZE = 5_000
    if len(X_te) > EVAL_SUBSET_SIZE:
        X_te_sub, _, y_te_sub, _ = train_test_split(X_te, y_te, train_size=EVAL_SUBSET_SIZE, stratify=y_te, random_state=42)
        print(f"Evaluation subset: {EVAL_SUBSET_SIZE:,} rows")
        test_dataset = SentimentDataset(X_te_sub.values, y_te_sub.values, tokenizer)
    else:
        test_dataset = SentimentDataset(X_te.values, y_te.values, tokenizer)
    
    # Create trainer
    trainer = Trainer(
        model=model, 
        args=args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics
    )

    # ── Train ────────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60)
    
    start = time.time()
    try:
        # Resume if checkpoints exist in CKPT_PATH
        resume = True if os.listdir(CKPT_PATH) else None
        trainer.train(resume_from_checkpoint=resume)
    except torch.cuda.OutOfMemoryError as e:
        print(f"\n⚠️ OOM Error: {e}")
        print("Retrying with smaller batch size...")
        gc.collect()
        torch.cuda.empty_cache()
        
        # Adjust for memory
        args.per_device_train_batch_size = 4
        args.per_device_eval_batch_size = 2
        args.gradient_accumulation_steps = 8
        args.fp16 = False
        
        print(f"New settings: batch_size=4, accumulation=8, fp16=False")
        trainer.train()

    elapsed = (time.time() - start) / 60
    print(f"\n✅ Training completed in {elapsed:.1f} minutes")

    # ── Evaluation ───────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("Evaluating model...")
    print("="*60)
    
    res = trainer.evaluate()
    print(f"\n📊 Final Results:")
    print(f"  Accuracy:  {res['eval_accuracy']:.4f}")
    print(f"  Precision: {res['eval_precision']:.4f}")
    print(f"  Recall:    {res['eval_recall']:.4f}")
    print(f"  F1 Score:  {res['eval_f1']:.4f}")

    # ── Save model ───────────────────────────────────────────────────────────
    print("\nSaving model...")
    trainer.save_model(MODEL_SAVE_PATH)
    tokenizer.save_pretrained(MODEL_SAVE_PATH)
    print(f"✅ Model saved to: {MODEL_SAVE_PATH}")

    # ── Confusion matrix ─────────────────────────────────────────────────────
    print("\nGenerating confusion matrix...")
    preds_out = trainer.predict(test_dataset)
    pred_lbls = np.argmax(preds_out.predictions, axis=1)
    true_lbls = preds_out.label_ids
    
    class_names = [f"Class {v}" for v in unique_labels]
    cm = confusion_matrix(true_lbls, pred_lbls)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, 
                annot_kws={'size': 12})
    plt.title('BART Sentiment — Confusion Matrix', fontsize=14)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    cm_path = os.path.join(CURRENT_DIR, "..", "results", "sentiment_confusion.png")
    os.makedirs(os.path.dirname(cm_path), exist_ok=True)
    plt.savefig(cm_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ Confusion matrix saved to: {cm_path}")

    # ── Classification Report ────────────────────────────────────────────────
    print("\n📋 Detailed Classification Report:")
    print(classification_report(true_lbls, pred_lbls, target_names=class_names, digits=4))

    # ── Save results ─────────────────────────────────────────────────────────
    results_df = pd.DataFrame([{
        'Model': 'BART-Sentiment',
        'Accuracy': res['eval_accuracy'],
        'Precision': res['eval_precision'],
        'Recall': res['eval_recall'],
        'F1': res['eval_f1'],
        'Minutes': round(elapsed, 1),
        'Train_Size': int(SAMPLE_SIZE * 0.8),
        'Test_Size': int(SAMPLE_SIZE * 0.2),
        'Sample_Cap': SAMPLE_SIZE
    }])
    results_df.to_csv(RESULTS_PATH, index=False)
    print(f"✅ Results saved to: {RESULTS_PATH}")

    # ── Memory stats ─────────────────────────────────────────────────────────
    if DEVICE == "cuda":
        print(f"\n📊 GPU Memory Stats:")
        print(f"  Peak memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
        print(f"  Current memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # ── Test predictions ─────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("Testing predictions on sample texts:")
    print("="*60)
    
    # Create reverse mapping for inference
    reverse_label_map = {v: k for k, v in label_map.items()}
    sentiment_names = {-1: "Negative", 0: "Neutral", 1: "Positive", 4: "Very Positive"}
    
    model.eval()
    test_samples = [
        "I absolutely love this product! It's amazing!",
        "This is terrible, worst experience ever.",
        "It's okay, nothing special.",
        "Best thing ever created! Highly recommend!",
        "Not great, not terrible."
    ]
    
    with torch.no_grad():
        for text in test_samples:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, 
                             padding=True, max_length=MAX_LENGTH).to(DEVICE)
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            pred_class = torch.argmax(probs, dim=-1).item()
            confidence = torch.max(probs).item()
            original_label = reverse_label_map[pred_class]
            sentiment = sentiment_names.get(original_label, f"Class {original_label}")
            print(f"\nText: {text[:60]}...")
            print(f"  Sentiment: {sentiment} (confidence: {confidence:.2%})")

    print("\n" + "="*60)
    print("✅ BART Sentiment Training Complete!")
    print("="*60)