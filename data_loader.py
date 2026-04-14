import os, glob, random
import numpy as np
import librosa
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from collections import Counter

TARGET_SR = 16_000

RAVDESS_LABEL_MAP = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry",   "06": "fearful", "07": "disgust", "08": "surprised",
}

EMOTION_CLASSES = ["neutral", "happy", "sad", "angry", "fearful"]
LABEL_TO_IDX    = {e: i for i, e in enumerate(EMOTION_CLASSES)}
IDX_TO_LABEL    = {i: e for e, i in LABEL_TO_IDX.items()}

EMOTION_SCORE = {
    "neutral": 0.0, "happy": 1.0, "sad": -1.0,
    "angry": -0.5,  "fearful": -0.7, "calm": 0.3,
    "disgust": -0.6, "surprised": 0.5,
}


def load_audio(path, target_sr=TARGET_SR):
    waveform, sr = librosa.load(path, sr=target_sr, mono=True)
    return waveform.astype(np.float32)


def chunk_audio(waveform, sr=TARGET_SR, window_sec=2.5, stride_sec=1.0):
    window_samples = int(window_sec * sr)
    stride_samples = int(stride_sec * sr)
    total_samples  = len(waveform)
    chunks = []
    start  = 0
    while start + window_samples <= total_samples:
        end = start + window_samples
        chunks.append({"start": start/sr, "end": end/sr, "audio": waveform[start:end]})
        start += stride_samples
    remaining = total_samples - start
    if remaining > window_samples // 2:
        chunk = waveform[start:]
        chunk = np.pad(chunk, (0, window_samples - len(chunk)))
        chunks.append({"start": start/sr, "end": total_samples/sr, "audio": chunk})
    return chunks

def load_ravdess(ravdess_root, window_sec=2.5, stride_sec=1.0):
    audio_list, label_list, actor_list = [], [], []
    wav_paths = glob.glob(os.path.join(ravdess_root, "**", "*.wav"), recursive=True)
    if not wav_paths:
        raise FileNotFoundError(f"No .wav files found under {ravdess_root}")

    for path in wav_paths:
        fname  = os.path.splitext(os.path.basename(path))[0]
        tokens = fname.split("-")
        if len(tokens) < 7:
            continue

        emotion_name = RAVDESS_LABEL_MAP.get(tokens[2])
        if emotion_name not in LABEL_TO_IDX:
            continue

        label    = LABEL_TO_IDX[emotion_name]
        actor_id = int(tokens[6])

        try:
            waveform = load_audio(path)
        except Exception as e:
            print(f"[WARN] {path}: {e}")
            continue

        for c in chunk_audio(waveform, window_sec=window_sec, stride_sec=stride_sec):
            audio_list.append(c["audio"])
            label_list.append(label)
            actor_list.append(actor_id)

    print(f"[RAVDESS] {len(audio_list)} chunks from {len(wav_paths)} files")
    counts = Counter(label_list)
    for idx in sorted(counts):
        print(f"  {IDX_TO_LABEL[idx]:10s}: {counts[idx]}")
    return audio_list, label_list, actor_list


def speaker_independent_split(actor_list, test_actors=None):
    if test_actors is None:
        test_actors = [21, 22, 23, 24]

    test_actors = set(test_actors)

    train_idx = [i for i, a in enumerate(actor_list) if a not in test_actors]
    test_idx  = [i for i, a in enumerate(actor_list) if a in test_actors]

    print(f"\n[Split] Speaker-independent split:")
    print(f"  Train actors: 1-{max(set(actor_list)-test_actors)}")
    print(f"  Test  actors: {sorted(test_actors)}")
    print(f"  Train chunks: {len(train_idx)}")
    print(f"  Test  chunks: {len(test_idx)}")
    return train_idx, test_idx


def make_weighted_sampler(labels):
    counts   = Counter(labels)
    total    = len(labels)
    class_w  = {cls: total / cnt for cls, cnt in counts.items()}
    sample_w = [class_w[l] for l in labels]
    return WeightedRandomSampler(sample_w, num_samples=total, replacement=True)


def train_test_split_indices(n, test_ratio=0.2, seed=42):
    indices = list(range(n))
    random.seed(seed)
    random.shuffle(indices)
    split = int(n * (1 - test_ratio))
    return indices[:split], indices[split:]

def augment_audio(waveform, sr=16000):
    import random
    aug = waveform.copy()

    # 1. Add gaussian noise
    if random.random() < 0.5:
        noise = np.random.randn(len(aug)) * 0.005
        aug   = aug + noise

    # 2. Time stretching (speed up or slow down slightly)
    if random.random() < 0.5:
        rate = random.uniform(0.9, 1.1)
        aug  = librosa.effects.time_stretch(aug, rate=rate)

    # 3. Pitch shifting
    if random.random() < 0.5:
        steps = random.uniform(-2, 2)
        aug   = librosa.effects.pitch_shift(aug, sr=sr, n_steps=steps)

    # 4. Volume scaling
    if random.random() < 0.5:
        scale = random.uniform(0.8, 1.2)
        aug   = aug * scale

    if len(aug) > len(waveform):
        aug = aug[:len(waveform)]
    elif len(aug) < len(waveform):
        aug = np.pad(aug, (0, len(waveform) - len(aug)))

    return aug.astype(np.float32)

def load_combined(
    ravdess_root = "D:\\data\\RAVDESS",
    emodb_root   = "D:\\data\\EMODB",
    window_sec   = 2.5,
    stride_sec   = 0.5,
):
    print("[Combined] Loading RAVDESS...")
    ravdess_audio, ravdess_labels, ravdess_actors = load_ravdess(
        ravdess_root, window_sec, stride_sec
    )

    print("[Combined] Loading EMODB...")
    from data_loader_emodb import load_emodb
    emodb_audio, emodb_labels, emodb_speakers = load_emodb(
        emodb_root, window_sec, stride_sec
    )

    all_audio    = ravdess_audio + emodb_audio
    all_labels   = ravdess_labels + emodb_labels

    sources      = (
        [("ravdess", a) for a in ravdess_actors] +
        [("emodb",   s) for s in emodb_speakers]
    )

    print(f"\n[Combined] Total chunks: {len(all_audio)}")
    counts = Counter(all_labels)
    for idx in sorted(counts):
        print(f"  {IDX_TO_LABEL[idx]:10s}: {counts[idx]}")

    return all_audio, all_labels, sources


def combined_split(sources):
    ravdess_test_actors   = {21, 22, 23, 24}
    emodb_test_speakers   = {15, 16}

    train_idx, test_idx = [], []
    for i, (dataset, speaker_id) in enumerate(sources):
        if dataset == "ravdess" and speaker_id in ravdess_test_actors:
            test_idx.append(i)
        elif dataset == "emodb" and speaker_id in emodb_test_speakers:
            test_idx.append(i)
        else:
            train_idx.append(i)

    print(f"[Combined Split] Train: {len(train_idx)} | Test: {len(test_idx)}")
    return train_idx, test_idx
