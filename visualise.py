import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.signal  import savgol_filter

from data_loader import EMOTION_SCORE

EMOTION_COLORS = {
    "neutral": "#9e9e9e", "happy": "#fdd835", "sad": "#42a5f5",
    "angry":   "#ef5350", "fearful": "#ab47bc", "calm": "#66bb6a",
    "disgust": "#8d6e63", "surprised": "#ff7043",
}


def smooth(signal, method="gaussian", sigma=1.5, window=7):
    if method == "gaussian":
        return gaussian_filter1d(signal.astype(float), sigma=sigma)
    elif method == "moving_average":
        k = np.ones(window) / window
        return np.convolve(signal, k, mode="same")
    elif method == "savgol":
        w = window if window % 2 == 1 else window + 1
        return savgol_filter(signal, window_length=max(w, 5), polyorder=2) if len(signal) >= w else signal
    return signal


def plot_full_dashboard(result, smoothing="gaussian", sigma=1.5,
                        save_path="", show=True):
    times = np.array([(s+e)/2 for s, e in result["timestamps"]])
    probs = result["probs"]
    cls = result["emotion_classes"]
    dom = result["dominant_emotions"]


    valences = np.array([EMOTION_SCORE.get(e, 0.0) for e in cls])
    raw_score = probs @ valences
    smoothed = smooth(raw_score, method=smoothing, sigma=sigma)

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.5]})
    fig.suptitle(f"Speech Emotion Recognition\n{result['audio_path']}", fontsize=13)


    ax = axes[0]
    for i, (ts, emo) in enumerate(zip(result["timestamps"], dom)):
        ax.axvspan(ts[0], ts[1], alpha=0.07,
                   color=EMOTION_COLORS.get(emo, "#607d8b"), lw=0)
    ax.plot(times, raw_score,  color="#bdbdbd", lw=0.8, linestyle=":", label="raw")
    ax.plot(times, smoothed,   color="#1565c0", lw=2.5, label=f"smoothed ({smoothing})")
    ax.axhline(0, color="#424242", lw=0.8, linestyle="--", alpha=0.5)
    ax.set_ylim(-1.3, 1.3)
    ax.set_ylabel("Valence Score", fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    ax2 = axes[1]
    for ci, emotion in enumerate(cls):
        s = smooth(probs[:, ci], method=smoothing, sigma=sigma)
        c = EMOTION_COLORS.get(emotion, "#607d8b")
        ax2.plot(times, s, label=emotion, color=c, lw=2)
        ax2.fill_between(times, s, alpha=0.07, color=c)
    ax2.set_ylim(-0.02, 1.05)
    ax2.set_xlabel("Time (seconds)", fontsize=10)
    ax2.set_ylabel("Probability", fontsize=10)
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Saved -> {save_path}")
    if show:
        plt.show()
    return fig