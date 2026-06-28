@echo off
SET LOG_FILE=training_logs.txt
SET PYTHONIOENCODING=utf-8
SET HF_HUB_OFFLINE=1
SET TRANSFORMERS_OFFLINE=1

echo [Training Manager] Starting heavy-duty 200k model training cluster (OFFLINE MODE ENABLED)... >> %LOG_FILE%
echo [Training Manager] Date: %DATE% %TIME% >> %LOG_FILE%

echo [1/3] Starting BART Sentiment (200k)... >> %LOG_FILE%
python training\train_bart_sentiment.py >> %LOG_FILE% 2>&1

echo [2/3] Starting BERT Toxic (200k)... >> %LOG_FILE%
python training\train_bert_toxic.py >> %LOG_FILE% 2>&1

echo [3/3] Starting BART Fake News (200k)... >> %LOG_FILE%
python training\train_fake_model.py >> %LOG_FILE% 2>&1

echo [Training Manager] All 200k models have completed training! >> %LOG_FILE%
echo [Training Manager] Auto-Watcher should now take over. >> %LOG_FILE%
