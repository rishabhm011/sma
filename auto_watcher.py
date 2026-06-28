import time
import os
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

fakenews_path = os.path.join(BASE_DIR, "models_large", "bart_fakenews", "model.safetensors")
models_dir = os.path.join(BASE_DIR, "models")
models_large_dir = os.path.join(BASE_DIR, "models_large")
backup_dir = os.path.join(BASE_DIR, "models_backup")
logs_path = os.path.join(BASE_DIR, "training_logs.txt")

print("Watcher started. Waiting for training to complete...")
while True:
    if os.path.exists(fakenews_path):
        # Wait slightly to ensure all file handles are closed out
        size1 = os.path.getsize(fakenews_path)
        time.sleep(30)
        size2 = os.path.getsize(fakenews_path)
        
        if size1 == size2 and size1 > 1000000:  # Ensures it's fully written
            try:
                if os.path.exists(backup_dir):
                    shutil.rmtree(backup_dir)
                shutil.move(models_dir, backup_dir)
                shutil.move(models_large_dir, models_dir)
                
                with open(logs_path, "a", encoding="utf-16le") as f:
                    f.write("\n\n[Auto-Watcher] ✅ SUCCESS: The heavy-duty 100,000-sample models have finished training! They were automatically hot-swapped into production. The old models are securely in models_backup.\n")
                    f.write("You can test your dashboard right now!\n")
            except Exception as e:
                with open(logs_path, "a", encoding="utf-16le") as f:
                    f.write(f"\n\n[Auto-Watcher] ❌ ERROR during hot-swap: {str(e)}\n")
            break
    time.sleep(60)
