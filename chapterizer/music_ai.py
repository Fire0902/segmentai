"""Music AI (PyTorch / PANNs): fallback and boundary refinement.

Uses the PANNs SoundEventDetection model (CNN trained on AudioSet) to obtain,
frame by frame, the probability of *music* / *singing* / *speech*. Used when
multi-episode recurrence is not enough:
  - only one episode available (no recurrence possible);
  - a special Ending different from the others (e.g. episode 6);
  - light boundary refinement around recurrence results.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from . import audio
from .recurrence import MatchConfig, Segment

# AudioSet classes treated as "music" (we take the max probability across them)
_MUSIC_NAMES = {
    "Music", "Theme music", "Soundtrack music", "Background music",
    "Singing", "Song", "Pop music", "Opening music (theme)", "Jingle (music)",
    "Musical instrument", "Tender music", "Happy music", "Sad music",
    "Exciting music", "Christmas music",
}
_SPEECH_NAMES = {"Speech", "Male speech, man speaking", "Female speech, woman speaking",
                 "Conversation", "Narration, monologue"}

# Frame rate of the PANNs SED framewise output (~100 Hz)
_SED_FPS = 100.0
_CHUNK_SEC = 60.0   # process audio in chunks to keep VRAM usage low


def load_model(device: torch.device):
    """Load the PANNs SED model. Downloads ~300 MB on first call."""
    import os
    import sys

    # PANNs pulls in numba/librosa, which do `import coverage`. A local
    # coverage/ folder (JS coverage report) would shadow the real package and
    # crash numba. We strip the project root and cwd from sys.path while loading.
    root = str(Path(__file__).resolve().parent.parent)
    bad = {os.path.abspath(p) for p in ("", ".", os.getcwd(), root)}
    import contextlib
    import io

    saved = sys.path[:]
    sys.path = [p for p in sys.path if os.path.abspath(p or ".") not in bad]
    try:
        from panns_inference import SoundEventDetection, labels
        with contextlib.redirect_stdout(io.StringIO()):  # silence PANNs print output
            sed = SoundEventDetection(checkpoint_path=None, device=str(device))
    finally:
        sys.path = saved

    music_idx = [i for i, l in enumerate(labels) if l in _MUSIC_NAMES]
    speech_idx = [i for i, l in enumerate(labels) if l in _SPEECH_NAMES]
    if not music_idx:  # safety net in case the ontology changes
        music_idx = [labels.index("Music")]
    return {"sed": sed, "music_idx": music_idx, "speech_idx": speech_idx}


def _curves_for_slice(model, wave: np.ndarray, t0: float, t1: float):
    """Return music / speech probability curves at 1 Hz over [t0, t1] (seconds)."""
    sr = audio.SAMPLE_RATE
    i0, i1 = int(t0 * sr), min(len(wave), int(t1 * sr))
    music_per_sec: list[float] = []
    speech_per_sec: list[float] = []
    times: list[float] = []

    pos = i0
    while pos < i1:
        end = min(i1, pos + int(_CHUNK_SEC * sr))
        chunk = wave[pos:end][None, :]              # (1, N)
        fw = model["sed"].inference(chunk)          # (1, frames, 527)
        fw = fw[0]
        music = fw[:, model["music_idx"]].max(axis=1)   # (frames,)
        speech = fw[:, model["speech_idx"]].max(axis=1) if model["speech_idx"] else np.zeros(len(fw))

        n_sec = max(1, int(round((end - pos) / sr)))
        # bin ~100 frames/s into per-second averages
        idx = np.linspace(0, len(music), n_sec + 1).astype(int)
        for k in range(n_sec):
            sl = slice(idx[k], max(idx[k] + 1, idx[k + 1]))
            music_per_sec.append(float(music[sl].mean()))
            speech_per_sec.append(float(speech[sl].mean()))
            times.append(t0 + (pos - i0) / sr + k)
        pos = end

    return np.array(times), np.array(music_per_sec), np.array(speech_per_sec)


def _smooth(x: np.ndarray, w: int = 3) -> np.ndarray:
    if len(x) < w or w <= 1:
        return x
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


def find_music_segment(times, music, speech, cfg: MatchConfig, target: float = 90.0,
                       thr: float = 0.30, prefer: str = "early") -> Segment | None:
    """Find the best sustained-music block with length close to `target` seconds.

    `prefer` in {"early", "late"}: an Opening is early, an Ending is late. Blocks
    with more singing (less speech) are preferred over insert music or "next episode"
    previews (music + voice).
    """
    if len(times) == 0:
        return None
    m = _smooth(music, 3)
    sp = _smooth(speech, 3) if speech is not None else np.zeros_like(m)
    on = m > thr
    span = max(1.0, float(times[-1] - times[0]))

    # Build runs of music, merging gaps <= 3 s
    runs: list[list[int]] = []
    gap = 0
    for i, v in enumerate(on):
        if v:
            if runs and gap <= 3:
                runs[-1][1] = i
            else:
                runs.append([i, i])
            gap = 0
        else:
            gap += 1

    best = None
    best_score = -1.0
    for s, e in runs:
        dur = times[e] - times[s] + 1
        if dur < cfg.min_seg_sec:
            continue
        # Block too long: trim to the ~target-second window with the most singing
        # and least speech (excludes a "next episode" preview tacked on at the end)
        if dur > target + 15:
            win = int(target)
            best_in = (s, s + win, -1e9)
            for a in range(s, e - win + 1):
                val = float(m[a:a + win].mean()) - 0.5 * float(sp[a:a + win].mean())
                if val > best_in[2]:
                    best_in = (a, a + win, val)
            s, e = best_in[0], best_in[1]
            dur = times[e] - times[s] + 1

        seg_music = float(m[s:e + 1].mean())
        seg_speech = float(sp[s:e + 1].mean())
        length_fit = min(dur, target) / max(dur, target)    # 1 when dur == target
        p = (0.5 * (times[s] + times[e]) - times[0]) / span  # position in [0, 1]
        pos_w = (0.5 + 0.5 * p) if prefer == "late" else (0.5 + 0.5 * (1 - p))
        score = seg_music * (0.5 + 0.5 * length_fit) * pos_w * (1 - 0.4 * seg_speech)
        if score > best_score:
            best_score = score
            best = Segment(float(times[s]), float(times[s] + dur), seg_music)
    return best


def _overlap(a: Segment, b: Segment) -> float:
    return max(0.0, min(a.end, b.end) - max(a.start, b.start))


def refine_or_detect(model, video_path, duration: float,
                     op: Segment | None, ed: Segment | None,
                     cfg: MatchConfig, device: torch.device):
    """Complete or refine detections using the music AI. Returns (op, ed, source)."""
    wave = audio.decode_waveform(video_path)
    srcs = []

    if op is None:
        t1 = min(duration, cfg.op_region_sec)
        times, music, speech = _curves_for_slice(model, wave, 0.0, t1)
        cand = find_music_segment(times, music, speech, cfg, prefer="early")
        # Don't confuse with a known Ending that happens to sit early
        if cand and ed and _overlap(cand, ed) > 0.5 * cand.duration:
            cand = None
        if cand:
            op = cand
            srcs.append("AI-OP")

    if ed is None:
        t0 = max(0.0, duration - cfg.ed_region_sec)
        times, music, speech = _curves_for_slice(model, wave, t0, duration)
        cand = find_music_segment(times, music, speech, cfg, prefer="late")
        # e.g. episode 1: the Opening replayed at the end falls inside the ED zone
        if cand and op and _overlap(cand, op) > 0.5 * cand.duration:
            cand = None
        if cand:
            ed = cand
            srcs.append("AI-ED")

    source = "recurrence" + (" + " + "+".join(srcs) if srcs else "")
    if op is None and ed is None:
        source = "none"
    return op, ed, source
