"""Matroska chapter XML generation and MKV muxing."""

from __future__ import annotations

import subprocess
from pathlib import Path

from .recurrence import Segment


def sec_to_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def _atom(start: float, end: float | None, name: str, lang: str = "fre") -> str:
    end_line = f"      <ChapterTimeEnd>{sec_to_time(end)}</ChapterTimeEnd>\n" if end is not None else ""
    return (
        "    <ChapterAtom>\n"
        f"      <ChapterTimeStart>{sec_to_time(start)}</ChapterTimeStart>\n"
        f"{end_line}"
        "      <ChapterDisplay>\n"
        f"        <ChapterString>{name}</ChapterString>\n"
        f"        <ChapterLanguage>{lang}</ChapterLanguage>\n"
        "      </ChapterDisplay>\n"
        "    </ChapterAtom>\n"
    )


def ordered_chapters(duration: float, op: Segment | None,
                     ed: Segment | None) -> list[tuple[float, float, str]]:
    """Return (start, end, label) tuples in chronological order.

    Detected OP/ED segments are placed at their actual timestamps; gaps are filled
    with "Episode". Handles atypical layouts (e.g. episode 1 with the Opening
    replayed at the end). Shared by the XML (MKV) output path.
    """
    named = [(op, "Opening"), (ed, "Ending")]
    segs = sorted(((s, label) for s, label in named if s is not None),
                  key=lambda x: x[0].start)

    out: list[tuple[float, float, str]] = []
    cursor = 0.0
    for seg, label in segs:
        if seg.start - cursor > 2.0:
            out.append((cursor, seg.start, "Episode"))
        out.append((seg.start, seg.end, label))
        cursor = seg.end

    if duration - cursor > 2.0:
        last_label = segs[-1][1] if segs else ""
        out.append((cursor, duration, "Preview" if last_label == "Ending" else "Episode"))

    if not out:
        out.append((0.0, duration, "Episode"))
    return out


def build_chapters_xml(duration: float, op: Segment | None, ed: Segment | None) -> str:
    """Build a Matroska chapter XML string from OP/ED segments."""
    atoms = [_atom(s, e, label) for s, e, label in ordered_chapters(duration, op, ed)]
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<Chapters>\n"
        "  <EditionEntry>\n"
        + "".join(atoms)
        + "  </EditionEntry>\n"
        "</Chapters>\n"
    )


def write_chapters_xml(path: str | Path, duration: float,
                       op: Segment | None, ed: Segment | None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_chapters_xml(duration, op, ed), encoding="utf-8")
    return path


def mux_mkv(video_path: str | Path, chapters_xml: str | Path, out_path: str | Path) -> None:
    """Create an MKV with embedded chapters (source file is not modified)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "mkvmerge", "-o", str(out_path),
        "--chapters", str(chapters_xml),
        str(video_path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode not in (0, 1):  # mkvmerge exits 1 for warnings, which is fine
        raise RuntimeError(
            f"mkvmerge failed:\n{proc.stdout.decode(errors='ignore')}\n"
            f"{proc.stderr.decode(errors='ignore')}"
        )
