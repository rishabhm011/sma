"""
app.py — Flask web application for the unified NLP analysis dashboard.
Run: python app.py
Then open: http://localhost:5000
"""

from flask import Flask, request, jsonify, render_template
from inference import analyze
import traceback

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze_text():
    try:
        data = request.get_json()
        text = (data or {}).get("text", "").strip()
        if not text:
            return jsonify({"error": "No text provided."}), 400
        if len(text) > 5000:
            return jsonify({"error": "Text too long (max 5000 chars)."}), 400
        result = analyze(text)
        return jsonify(result)
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503
    except Exception:
        return jsonify({"error": "Analysis failed.", "detail": traceback.format_exc()}), 500

@app.route("/health")
def health():
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    print("\n" + "="*55)
    print("  SMA — Content Analysis Dashboard")
    print("  http://localhost:5000")
    print("="*55 + "\n")
    app.run(debug=False, host="0.0.0.0", port=5000)