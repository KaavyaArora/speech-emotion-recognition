import torch
import torch.nn as nn


class SimpleEmotionClassifier(nn.Module):
    def __init__(self, input_dim=768, num_classes=5, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256),       nn.LayerNorm(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )
    def forward(self, x):
        return self.net(x)


class BiLSTMEmotionClassifier(nn.Module):
    def __init__(self, input_dim=768, proj_dim=512, lstm_hidden=512,
                 lstm_layers=3, num_classes=5, dropout=0.3):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, proj_dim), nn.LayerNorm(proj_dim), nn.ReLU(),
        )
        self.lstm = nn.LSTM(proj_dim, lstm_hidden, num_layers=lstm_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if lstm_layers > 1 else 0.0)
        lstm_out_dim    = lstm_hidden * 2
        self.attention  = nn.Linear(lstm_out_dim, 1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_out_dim, num_classes)
        )
    def forward(self, x):
        x = self.input_proj(x)
        lstm_out, _ = self.lstm(x)
        scores  = self.attention(lstm_out).squeeze(-1)
        weights = torch.softmax(scores, dim=-1)
        context = (lstm_out * weights.unsqueeze(-1)).sum(dim=1)
        return self.classifier(context)


def build_model(architecture="bilstm", num_classes=5):
    arch = architecture.lower()
    if arch == "simple":   return SimpleEmotionClassifier(num_classes=num_classes)
    elif arch == "bilstm": return BiLSTMEmotionClassifier(num_classes=num_classes)
    else: raise ValueError(f"Unknown architecture: {architecture}")