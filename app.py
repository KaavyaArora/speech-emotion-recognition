import os
import sys
import json
import tempfile
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, "/app")
os.environ["HF_HOME"]            = "/app/hf_cache"
os.environ["TRANSFORMERS_CACHE"] = "/app/hf_cache"

from feature_extractor import Wav2VecFineTuner
from data_loader import (
    EMOTION_CLASSES, IDX_TO_LABEL,
    EMOTION_SCORE, load_audio, chunk_audio
)

app  = Flask(__name__, static_folder="frontend", static_url_path="")
CORS(app)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL  = None

EMOTION_COLORS = {
    "neutral":  "#94a3b8",
    "happy":    "#fbbf24",
    "sad":      "#60a5fa",
    "angry":    "#f87171",
    "fearful":  "#c084fc",
}


def load_model():
    global MODEL
    candidates = [
        "/app/checkpoints/best_model_finetune.pt",
    ]
    for ckpt in candidates:
        if os.path.exists(ckpt):
            print(f"[Model] Loading from {ckpt}")
            payload = torch.load(ckpt, map_location=DEVICE)
            model   = Wav2VecFineTuner(num_classes=len(EMOTION_CLASSES))
            model.load_state_dict(payload["state_dict"])
            model.to(DEVICE).eval()
            f1 = payload.get("meta", {}).get("val_f1", "N/A")
            print(f"[Model] Loaded | F1={f1} | Device={DEVICE}")
            return model
    raise FileNotFoundError("No checkpoint found in /app/checkpoints/")


def apply_bias_correction(probs_arr, emotion_classes):
    correction = {
        "neutral":  1.3,
        "happy":    0.6,
        "sad":      1.3,
        "angry":    0.8,
        "fearful":  1.4,
    }
    corrected = probs_arr.copy()
    for i, emotion in enumerate(emotion_classes):
        corrected[:, i] *= correction.get(emotion, 1.0)
    corrected = corrected / corrected.sum(axis=1, keepdims=True)
    return corrected


@app.route("/")
def index():
    return send_from_directory("frontend", "index.html")


@app.route("/health")
def health():
    return jsonify({
        "status":       "ok",
        "model_loaded": MODEL is not None,
        "device":       str(DEVICE),
        "emotions":     EMOTION_CLASSES,
    })


@app.route("/predict", methods=["POST"])
def predict():
    if MODEL is None:
        return jsonify({"error": "Model not loaded"}), 500
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    audio_file = request.files["audio"]
    suffix     = os.path.splitext(audio_file.filename)[1] or ".wav"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        audio_file.save(tmp.name)
        tmp_path = tmp.name

    try:
        result = run_inference(tmp_path)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        os.unlink(tmp_path)


def run_inference(audio_path, window_sec=2.5, stride_sec=0.5):
    waveform = load_audio(audio_path)
    chunks   = chunk_audio(waveform, window_sec=window_sec, stride_sec=stride_sec)

    if not chunks:
        raise ValueError("Audio too short — minimum 2.5 seconds required")

    audio_arrays = [c["audio"] for c in chunks]
    all_probs    = []
    batch_size   = 4   

    with torch.no_grad():
        for i in range(0, len(audio_arrays), batch_size):
            batch   = audio_arrays[i:i+batch_size]
            max_len = max(len(a) for a in batch)
            padded  = torch.zeros(len(batch), max_len)
            for j, a in enumerate(batch):
                padded[j, :len(a)] = torch.tensor(a)
            padded = padded.to(DEVICE)
            probs  = F.softmax(MODEL(padded), dim=-1).cpu().numpy()
            all_probs.extend(probs)

    probs_arr = np.array(all_probs)
    probs_arr = apply_bias_correction(probs_arr, EMOTION_CLASSES)

    dom_idx   = probs_arr.argmax(axis=1)
    dom_names = [IDX_TO_LABEL[i] for i in dom_idx]

    valences     = np.array([EMOTION_SCORE.get(e, 0.0) for e in EMOTION_CLASSES])
    raw_score    = probs_arr @ valences
    smooth_score = gaussian_filter1d(raw_score.astype(float), sigma=1.5)

    timestamps = [(c["start"], c["end"]) for c in chunks]
    midpoints  = [(s + e) / 2 for s, e in timestamps]

    emotion_curves = {}
    for i, emotion in enumerate(EMOTION_CLASSES):
        smoothed = gaussian_filter1d(probs_arr[:, i].astype(float), sigma=1.5)
        emotion_curves[emotion] = smoothed.tolist()

    avg_probs       = probs_arr.mean(axis=0)
    overall_emotion = IDX_TO_LABEL[int(avg_probs.argmax())]
    overall_score   = float(smooth_score.mean())
    duration        = waveform.shape[0] / 16000

    return {
        "timestamps":        midpoints,
        "raw_score":         raw_score.tolist(),
        "smooth_score":      smooth_score.tolist(),
        "dominant_emotions": dom_names,
        "emotion_curves":    emotion_curves,
        "overall_emotion":   overall_emotion,
        "overall_score":     overall_score,
        "duration":          duration,
        "num_chunks":        len(chunks),
        "emotion_classes":   EMOTION_CLASSES,
        "avg_probs":         avg_probs.tolist(),
    }


if __name__ == "__main__":
    print("[Server] Loading model...")
    MODEL = load_model()
    print("[Server] Starting on port 7860...")
    app.run(host="0.0.0.0", port=7860, debug=False)