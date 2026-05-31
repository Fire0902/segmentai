"""Multi-episode recurrence engine.

The Opening and Ending are the *same song* in every episode of a season. By
comparing the features of episode A against episode B, the OP frames of A find
their matches in the OP of B at a constant offset. We vote for that offset, then
extract the contiguous block of matching frames: that is exactly the shared segment
(OP or ED), with precise boundaries. Works even for a quiet ED: we measure
recurrence, not energy.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median

import torch

from . import audio


@dataclass
class Segment:
    start: float       # seconds
    end: float         # seconds
    confidence: float  # 0..1 (fraction of inlier frames inside the block)
    support: int = 1   # number of episodes that confirmed this segment

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class MatchConfig:
    sim_threshold: float = 0.55   # minimum cosine similarity to consider two frames a match
    offset_tol: int = 3           # frame tolerance around the dominant offset
    max_gap: int = 12             # tolerated gap inside a contiguous block (~1.2 s)
    min_seg_sec: float = 30.0     # minimum length of a plausible shared segment
    max_seg_sec: float = 150.0    # maximum length
    op_region_sec: float = 360.0  # search for OP within the first 6 minutes of source B
    ed_region_sec: float = 420.0  # search for ED within the last 7 minutes of source B


def _largest_run(inlier: torch.Tensor, max_gap: int) -> tuple[int, int, int]:
    """Longest block of `inlier=True` indices tolerating gaps <= max_gap.

    Returns (start_idx, end_idx_inclusive, n_inliers) or (-1, -1, 0) if empty.
    """
    idx = torch.nonzero(inlier, as_tuple=False).flatten().tolist()
    if not idx:
        return -1, -1, 0

    best_start = best_end = idx[0]
    best_count = 1
    cur_start = prev = idx[0]
    cur_count = 1
    for k in idx[1:]:
        if k - prev <= max_gap:
            cur_count += 1
        else:
            cur_start = k
            cur_count = 1
        prev = k
        if cur_count > best_count or (cur_count == best_count and (k - cur_start) > (best_end - best_start)):
            best_count = cur_count
            best_start = cur_start
            best_end = k
    return best_start, best_end, best_count


def match_pair(feats_a: torch.Tensor, feats_b: torch.Tensor,
               region: str, cfg: MatchConfig) -> tuple[Segment, int] | None:
    """Find the shared segment (OP or ED) between A and B, expressed in A's timeline.

    `region` in {"op", "ed"}. Returns (Segment_in_A, offset_frames) or None.
    """
    ta, tb = feats_a.shape[0], feats_b.shape[0]

    # Asymmetric search: source B is restricted to its reliable region (OP early /
    # ED late), but we search for the segment anywhere in target A. This recovers
    # e.g. episode 1's Opening that is replayed at the very end.
    ra = (0, ta)
    if region == "op":
        rb = (0, min(tb, audio.seconds_to_frames(cfg.op_region_sec)))
    else:  # ed: window at the end of the episode
        rb = (max(0, tb - audio.seconds_to_frames(cfg.ed_region_sec)), tb)

    A = feats_a[ra[0]:ra[1]]   # (na, D)
    B = feats_b[rb[0]:rb[1]]   # (nb, D)
    na, nb = A.shape[0], B.shape[0]
    if na < 5 or nb < 5:
        return None

    sim = A @ B.t()                    # (na, nb) cosine similarities
    best_val, best_j = sim.max(dim=1)  # best match in B for each frame of A
    offsets = best_j - torch.arange(na, device=A.device)   # j - i

    keep = best_val > cfg.sim_threshold
    if keep.sum().item() < 5:
        return None

    # Vote for the dominant offset via a smoothed histogram.
    # offset = j - i in [-(na-1), nb-1]; shift by (na-1) to keep values >= 0.
    shift = na - 1
    hist = torch.bincount(offsets[keep] + shift, minlength=na + nb - 1).float()
    if cfg.offset_tol > 0:
        k = 2 * cfg.offset_tol + 1
        hist = torch.nn.functional.avg_pool1d(
            hist.view(1, 1, -1), kernel_size=k, stride=1, padding=cfg.offset_tol
        ).view(-1) * k
    peak = int(hist.argmax().item()) - shift

    # Inliers: frames whose best match falls at the dominant offset
    inlier = keep & (offsets >= peak - cfg.offset_tol) & (offsets <= peak + cfg.offset_tol)
    s_idx, e_idx, n_in = _largest_run(inlier, cfg.max_gap)
    if s_idx < 0:
        return None

    block_len = e_idx - s_idx + 1
    dur = audio.frames_to_seconds(block_len)
    if dur < cfg.min_seg_sec or dur > cfg.max_seg_sec:
        return None

    start_a = audio.frames_to_seconds(ra[0] + s_idx)
    end_a = audio.frames_to_seconds(ra[0] + e_idx + 1)
    conf = n_in / block_len
    return Segment(start_a, end_a, conf), peak


def detect_recurring(features: dict[str, torch.Tensor], region: str,
                     cfg: MatchConfig, min_support: int = 2) -> dict[str, Segment | None]:
    """For each episode, return the OP or ED segment confirmed by consensus with others.

    `features`: {episode_name: tensor (T, D)}. Returns {name: Segment|None}.
    """
    names = list(features)
    result: dict[str, Segment | None] = {}

    for a in names:
        cands: list[Segment] = []
        for b in names:
            if a == b:
                continue
            m = match_pair(features[a], features[b], region, cfg)
            if m is not None:
                cands.append(m[0])

        good = [c for c in cands if c.confidence >= 0.5]
        if len(good) < min_support:
            result[a] = None
            continue

        starts = sorted(c.start for c in good)
        ends = sorted(c.end for c in good)
        seg = Segment(
            start=median(starts),
            end=median(ends),
            confidence=median(sorted(c.confidence for c in good)),
            support=len(good),
        )
        result[a] = seg

    return result
