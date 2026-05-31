"""Automatic Opening/Ending chapter detection for anime episodes.

Two combined engines:
  - multi-episode recurrence: finds the audio segment that repeats across episodes
    (= the OP / ED, same song throughout the season);
  - music AI (PyTorch): classifies music / singing / speech to refine boundaries
    and act as fallback when only a single episode is available.
"""

__all__ = ["audio", "recurrence", "chapters", "music_ai"]
