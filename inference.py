import numpy as np
import torch
import torch.nn.functional as F

from data_loader import load_audio, chunk_audio, IDX_TO_LABEL, EMOTION_SCORE, EMOTION_CLASSES
from feature_extractor import Wav2VecFeatureExtractor
from model import build_model
from train import load_checkpoint


class EmotionInferenceEngine:
    def __init__(self, model, extractor, device, num_classes, window_sec=2.5, stride_sec=0.5):
        self.model = model.eval()
        self.extractor = extractor
        self.device = device
        self.num_classes = num_classes
        self.window_sec = window_sec
        self.stride_sec = stride_sec

    @classmethod
    def from_checkpoint(cls, checkpoint_path, window_sec=2.5, stride_sec=0.5, device=None):
        device_t = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        payload  = torch.load(checkpoint_path, map_location="cpu")
        meta = payload.get("meta", {})
        arch = meta.get("arch", "bilstm")
        num_classes = meta.get("num_classes", len(EMOTION_CLASSES))
        pooling = meta.get("pooling", "none")
        model = build_model(arch, num_classes)
        load_checkpoint(model, checkpoint_path)
        model.to(device_t).eval()
        extractor = Wav2VecFeatureExtractor(pooling=pooling, device=str(device_t))
        print(f"[Engine] arch={arch} | classes={num_classes} | pooling={pooling}")
        return cls(model, extractor, device_t, num_classes, window_sec, stride_sec)

    @torch.no_grad()
    def predict(self, audio_path):
        print(f"[Inference] {audio_path}")
        waveform = load_audio(audio_path)
        chunks   = chunk_audio(waveform, window_sec=self.window_sec, stride_sec=self.stride_sec)
        print(f"  {len(chunks)} chunks")
        all_probs = []
        for c in chunks:
            emb    = self.extractor.extract(c["audio"]).unsqueeze(0).to(self.device)
            probs  = F.softmax(self.model(emb), dim=-1).squeeze(0).cpu().numpy()
            all_probs.append(probs)
        probs_arr = np.array(all_probs)
        dom_idx   = probs_arr.argmax(axis=1)
        dom_names = [IDX_TO_LABEL[i] for i in dom_idx]
        scores    = np.array([EMOTION_SCORE.get(e, 0.0) for e in dom_names])
        return {
            "timestamps":[(c["start"], c["end"]) for c in chunks],
            "probs":probs_arr,
            "dominant_emotions":dom_names,
            "dominant_indices":dom_idx.tolist(),
            "emotion_scores":scores,
            "emotion_classes":[IDX_TO_LABEL[i] for i in range(self.num_classes)],
            "audio_path":audio_path,
        }

    @staticmethod
    def weighted_score(probs, emotion_classes):
        valences = np.array([EMOTION_SCORE.get(e, 0.0) for e in emotion_classes])
        return probs @ valences