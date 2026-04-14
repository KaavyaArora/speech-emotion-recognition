import numpy as np
import torch
import torch.nn as nn
from transformers import Wav2Vec2Model, Wav2Vec2Processor

MODEL_NAME  = "facebook/wav2vec2-base"
TARGET_SR   = 16_000
HIDDEN_SIZE = 768


class Wav2VecFineTuner(nn.Module):
    def __init__(
        self,
        num_classes:     int   = 5,
        unfreeze_layers: int   = 4,
        proj_dim:        int   = 256,
        lstm_hidden:     int   = 256,
        lstm_layers:     int   = 2,
        dropout:         float = 0.3,
        model_name:      str   = MODEL_NAME,
    ):
        super().__init__()

        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.wav2vec   = Wav2Vec2Model.from_pretrained(model_name)

        for param in self.wav2vec.parameters():
            param.requires_grad = False

        total_layers = len(self.wav2vec.encoder.layers)
        for i, layer in enumerate(self.wav2vec.encoder.layers):
            if i >= total_layers - unfreeze_layers:
                for param in layer.parameters():
                    param.requires_grad = True

        for param in self.wav2vec.encoder.layer_norm.parameters():
            param.requires_grad = True

        self.wav2vec.gradient_checkpointing_enable()

        frozen   = sum(p.numel() for p in self.wav2vec.parameters() if not p.requires_grad)
        unfrozen = sum(p.numel() for p in self.wav2vec.parameters() if p.requires_grad)
        print(f"[Wav2Vec] Frozen: {frozen:,}  |  Unfrozen: {unfrozen:,}")

        self.input_proj = nn.Sequential(
            nn.Linear(768, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(
            proj_dim, lstm_hidden,
            num_layers    = lstm_layers,
            batch_first   = True,
            bidirectional = True,
            dropout       = dropout if lstm_layers > 1 else 0.0,
        )
        lstm_out_dim    = lstm_hidden * 2
        self.attention  = nn.Linear(lstm_out_dim, 1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_out_dim, num_classes),
        )

    def forward(self, input_values):
        hidden      = self.wav2vec(input_values).last_hidden_state
        x           = self.input_proj(hidden)
        lstm_out, _ = self.lstm(x)
        scores      = self.attention(lstm_out).squeeze(-1)
        weights     = torch.softmax(scores, dim=-1)
        context     = (lstm_out * weights.unsqueeze(-1)).sum(dim=1)
        return self.classifier(context)


class Wav2VecFeatureExtractor:
    def __init__(self, model_name=MODEL_NAME, device=None, pooling="none"):
        self.device  = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.pooling = pooling
        print(f"[Wav2Vec] Loading {model_name} on {self.device}...")
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model     = Wav2Vec2Model.from_pretrained(model_name)
        self.model.eval().to(self.device)
        print("[Wav2Vec] Ready.")

    @torch.no_grad()
    def extract(self, waveform):
        inputs = self.processor(
            waveform, sampling_rate=TARGET_SR,
            return_tensors="pt", padding=True
        )
        input_values = inputs.input_values.to(self.device)
        hidden = self.model(input_values).last_hidden_state.squeeze(0)
        if self.pooling == "mean":
            return hidden.mean(dim=0).cpu()
        return hidden.cpu()

    @torch.no_grad()
    def extract_batch(self, waveforms):
        inputs = self.processor(
            waveforms, sampling_rate=TARGET_SR,
            return_tensors="pt", padding=True
        )
        input_values = inputs.input_values.to(self.device)
        hidden = self.model(input_values).last_hidden_state
        if self.pooling == "mean":
            return hidden.mean(dim=1).cpu()
        return hidden.cpu()

    def __call__(self, waveform):
        return self.extract(waveform)


def precompute_embeddings(audio_chunks, extractor, batch_size=8):
    all_embeddings = []
    total = len(audio_chunks)
    for i in range(0, total, batch_size):
        batch = audio_chunks[i:i+batch_size]
        emb   = extractor.extract_batch(batch)
        all_embeddings.append(emb)
        print(f"  Embedded {min(i+batch_size, total)}/{total}", end="\r")
    print()
    return torch.cat(all_embeddings, dim=0)