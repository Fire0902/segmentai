"""Audio decoding (via ffmpeg) and log-mel feature extraction on GPU.

Features are used to compare episodes against each other: each episode is turned
into a sequence of L2-normalised log-mel vectors at `FEATURE_FPS` frames/sec.
Two excerpts of the *same* song (the OP, the ED) produce nearly identical vectors,
so a simple dot product (cosine similarity) makes them stand out.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import numpy as np
import torch
import torchaudio

# Feature parameters (shared by the recurrence matcher and the music AI model)
SAMPLE_RATE = 32000          # PANNs expects 32 kHz; also fine for recurrence matching
FEATURE_FPS = 10             # 10 vectors / second -> hop = SR / FEATURE_FPS
N_FFT = 2048
N_MELS = 64
HOP_LENGTH = SAMPLE_RATE // FEATURE_FPS   # 3200

CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache_chapters"


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def decode_waveform(video_path: str | Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode audio from a video file to mono float32 [-1, 1] at `sr` Hz via ffmpeg."""
    video_path = str(video_path)
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin",
        "-i", video_path,
        "-ac", "1", "-ar", str(sr),
        "-f", "f32le", "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed on {video_path}:\n{proc.stderr.decode(errors='ignore')}"
        )
    return np.frombuffer(proc.stdout, dtype=np.float32)


def _mel_transform(device: torch.device) -> torchaudio.transforms.MelSpectrogram:
    return torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=N_FFT,
        win_length=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0,
        center=True,
    ).to(device)


def waveform_to_features(wave: np.ndarray, device: torch.device | None = None) -> torch.Tensor:
    """Convert a mono waveform to a sequence of L2-normalised log-mel vectors.

    Returns a (T, N_MELS) tensor on `device`. Each row has unit norm except for
    near-silent frames which are left close to zero.
    """
    device = device or _device()
    x = torch.from_numpy(np.ascontiguousarray(wave)).to(device)
    mel = _mel_transform(device)(x)        # (N_MELS, T)
    logmel = torch.log1p(mel)              # compress dynamic range
    feats = logmel.t().contiguous()        # (T, N_MELS)
    norms = feats.norm(dim=1, keepdim=True)
    feats = feats / norms.clamp_min(1e-6)
    return feats


def _cache_key(video_path: Path) -> Path:
    st = video_path.stat()
    raw = f"{video_path.resolve()}|{st.st_size}|{int(st.st_mtime)}|{SAMPLE_RATE}|{N_MELS}|{FEATURE_FPS}|{N_FFT}"
    h = hashlib.sha1(raw.encode()).hexdigest()[:16]
    return CACHE_DIR / f"{video_path.stem}.{h}.feat.npy"


def episode_features(video_path: str | Path, device: torch.device | None = None,
                     use_cache: bool = True) -> torch.Tensor:
    """Return (T, N_MELS) features for one episode, with disk cache (.npy)."""
    video_path = Path(video_path)
    device = device or _device()
    cache_file = _cache_key(video_path)

    if use_cache and cache_file.exists():
        arr = np.load(cache_file)
        return torch.from_numpy(arr).to(device)

    wave = decode_waveform(video_path)
    feats = waveform_to_features(wave, device)

    if use_cache:
        CACHE_DIR.mkdir(exist_ok=True)
        np.save(cache_file, feats.detach().cpu().numpy())

    return feats


def get_duration(video_path: str | Path) -> float:
    """Return video duration in seconds (via ffprobe)."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed on {video_path}:\n{proc.stderr.decode(errors='ignore')}"
        )
    return float(proc.stdout.decode().strip())


def frames_to_seconds(n_frames: float) -> float:
    return n_frames / FEATURE_FPS


def seconds_to_frames(seconds: float) -> int:
    return int(round(seconds * FEATURE_FPS))
