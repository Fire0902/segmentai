# Automatic Opening / Ending chapter detection (anime)

Detects **Opening** and **Ending** chapters in anime episodes and writes an MKV
with embedded chapters (`Episode | Opening | Episode | Ending | Preview`).

Replaces the old JS scripts (`index.js`, `advancedAudioScrap.js`, `save.js`) that
mixed image-diff and audio-energy detection — unreliable, especially on quiet
Endings. The new engine is built on two much stronger ideas.

## How it works

### 1. Main engine — multi-episode recurrence (most reliable)
The OP and ED are **the same song in every episode** of the season. Each episode is
turned into a sequence of *log-mel* vectors (10/s, on GPU), then episodes are
compared pairwise: OP frames of one episode find their matches in the OP of another
at a constant offset. Voting on that offset isolates the shared block =
**exact OP / ED boundaries**.

- Works even for a **quiet Ending**: measures *recurrence*, not energy.
- Target episode is searched over its full length → recovers the **Opening replayed
  at the end** of episode 1, for example.
- Sub-second precision, by median consensus across all other episodes.

### 2. Fallback / refinement — PyTorch music AI (PANNs)
A CNN trained on **AudioSet** (PANNs, `Cnn14_DecisionLevelMax`) gives, second by
second, the probability of **music / singing / speech**. Used when recurrence is
not enough:
- **single episode** available (no recurrence possible);
- a **special Ending** different from the others (e.g. episode 6);
- best ~90 s block selected with a position prior (OP early, ED late) and a speech
  penalty (avoids the "next episode" preview music).

## Setup

```powershell
py -3.12 -m venv .venv
./.venv/Scripts/python.exe -m pip install torch torchaudio numpy --index-url https://download.pytorch.org/whl/cu124
./.venv/Scripts/python.exe -m pip install panns-inference
```

On the first AI run, the model (~300 MB) and AudioSet class list are downloaded to
`~/panns_data/`. Requires **ffmpeg/ffprobe** and **mkvmerge** in PATH.

## Usage

```powershell
# Preview detected timestamps without writing anything (good first check)
./.venv/Scripts/python.exe chapterize.py ./Season1 --ext .mp4 --dry-run

# Generate MKVs with chapters into ./output
./.venv/Scripts/python.exe chapterize.py ./Season1 --ext .mp4 --out ./output

# Same, then remove process files (XMLs, cache, frames); keep mp4 + mkv
./.venv/Scripts/python.exe chapterize.py ./Season1 --ext .mp4 --out ./output --clean

# Same, but keep ONLY the MKVs (also deletes source MP4s)
./.venv/Scripts/python.exe chapterize.py ./Season1 --ext .mp4 --out ./output --clean-all

# Single episode (automatically switches to AI fallback)
./.venv/Scripts/python.exe chapterize.py ./Season1/Episode-7.mp4 --out ./output
```

### Options
| Option            | Effect |
|-------------------|--------|
| `--dry-run`       | print detected timestamps, write nothing |
| `--out DIR`       | output folder (default `./output_chapters`) |
| `--ext .mp4`      | extension to process (otherwise tries mp4 > mkv > … in folder) |
| `--chapters-only` | write only `.chapters.xml` files (no MKV) |
| `--clean`         | after muxing, remove process files (XMLs, cache, frames); **keep mp4 + mkv** |
| `--clean-all`     | after muxing, keep only the **MKVs** (also removes source MP4s) |
| `--no-ai`         | recurrence only, no music AI |
| `--min-support N` | minimum episodes confirming a segment (default 2) |

## Results on the test season (12 episodes)
- **12/12 Openings** detected (~90 s), precise boundaries, including episode 1
  (Opening replayed at 21:55).
- **10/12 Endings** via recurrence; episode 6 (special Ending) recovered by the AI;
  episode 1 has no standard Ending (correctly left empty).
- On a **single isolated episode**, the AI alone lands within ~1–5 s of ground truth.

## Layout
```
chapterize.py            entry point (CLI)
chapterizer/
  audio.py               ffmpeg decoding + log-mel features (GPU) + cache
  recurrence.py          multi-episode recurrence matcher (OP/ED)
  music_ai.py            PANNs music AI (fallback + refinement)
  chapters.py            Matroska XML generation + mkvmerge mux
.cache_chapters/         feature cache (.npy files, reused across runs)
```

This project was vibe coded (I made it in a personal utility purpose)