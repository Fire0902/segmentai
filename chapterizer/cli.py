"""OP/ED detection pipeline and MKV chapter writing."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

from . import audio, chapters
from .recurrence import MatchConfig, Segment, detect_recurring

VIDEO_EXTS = (".mp4", ".mkv", ".m4v", ".webm")


def _fmt(sec: float | None) -> str:
    if sec is None:
        return "   --   "
    m = int(sec // 60)
    s = sec % 60
    return f"{m:02d}:{s:05.2f}"


def collect_videos(target: Path, ext: str | None) -> list[Path]:
    if target.is_file():
        return [target]
    # Pick the first extension that has results to avoid processing mp4 + mkv doubles
    for e in ([ext] if ext else [".mp4", ".mkv", ".m4v", ".webm"]):
        found = sorted(p for p in target.iterdir() if p.suffix.lower() == e)
        if found:
            return found
    return []


def run(target: str, out_dir: str, ext: str | None, dry_run: bool,
        use_ai: bool, min_support: int, chapters_only: bool = False,
        clean: str | None = None) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target = Path(target)
    out = Path(out_dir)

    videos = collect_videos(target, ext)
    if not videos:
        print(f"No video found in {target}", file=sys.stderr)
        return 1

    print(f"Device: {device} | {len(videos)} episode(s)")
    print("Extracting audio + computing features (cached)...")

    features: dict[str, torch.Tensor] = {}
    durations: dict[str, float] = {}
    paths: dict[str, Path] = {}
    t0 = time.time()
    for v in videos:
        name = v.stem
        paths[name] = v
        durations[name] = audio.get_duration(v)
        features[name] = audio.episode_features(v, device)
        print(f"  · {name:<14} {features[name].shape[0]} frames "
              f"({durations[name]/60:.1f} min)")
    print(f"  features ready in {time.time()-t0:.1f}s")

    cfg = MatchConfig()
    single = len(videos) == 1

    if not single:
        print("\nMulti-episode recurrence...")
        op_map = detect_recurring(features, "op", cfg, min_support)
        ed_map = detect_recurring(features, "ed", cfg, min_support)
    else:
        op_map = {videos[0].stem: None}
        ed_map = {videos[0].stem: None}
        print("\nSingle episode — recurrence not possible, AI fallback required.")

    music_model = None
    if use_ai:
        try:
            from . import music_ai
            music_model = music_ai.load_model(device)
        except Exception as e:  # noqa: BLE001
            print(f"  [music AI unavailable: {e}]", file=sys.stderr)
            music_model = None

    print(f"\n{'Episode':<14} {'OP start':>9} {'OP end':>9} {'dur':>6} "
          f"{'ED start':>9} {'ED end':>9} {'dur':>6}  source")
    print("-" * 78)

    results: dict[str, tuple[Segment | None, Segment | None]] = {}
    for name in (v.stem for v in videos):
        op = op_map.get(name)
        ed = ed_map.get(name)
        src = "recurrence"

        if music_model is not None and (op is None or ed is None or single):
            from . import music_ai
            op, ed, src = music_ai.refine_or_detect(
                music_model, paths[name], durations[name], op, ed, cfg, device
            )

        results[name] = (op, ed)
        op_dur = _fmt(op.duration) if op else "  --  "
        ed_dur = _fmt(ed.duration) if ed else "  --  "
        print(f"{name:<14} {_fmt(op.start if op else None):>9} "
              f"{_fmt(op.end if op else None):>9} {op_dur:>6} "
              f"{_fmt(ed.start if ed else None):>9} "
              f"{_fmt(ed.end if ed else None):>9} {ed_dur:>6}  {src}")

    if dry_run:
        print("\n[dry-run] no files written.")
        return 0

    action = "Writing chapter XMLs" if chapters_only else "Writing chapters + muxing MKV"
    print(f"\n{action}...")
    out.mkdir(parents=True, exist_ok=True)
    xml_files: list[Path] = []
    converted: list[tuple[Path, Path]] = []  # (source mp4, produced mkv)
    for name in (v.stem for v in videos):
        op, ed = results[name]
        xml_path = out / f"{name}.chapters.xml"
        chapters.write_chapters_xml(xml_path, durations[name], op, ed)
        xml_files.append(xml_path)
        if chapters_only:
            print(f"  ✓ {xml_path}")
        else:
            mkv_path = out / f"{name}.mkv"
            chapters.mux_mkv(paths[name], xml_path, mkv_path)
            converted.append((paths[name], mkv_path))
            print(f"  ✓ {mkv_path}")

    if clean and not chapters_only:
        _cleanup(clean, xml_files, converted)

    print("\nDone.")
    return 0


def _cleanup(level: str, xml_files: list[Path],
             converted: list[tuple[Path, Path]]) -> None:
    """Remove process artifacts. `level` in {"process", "all"}.

    "process": chapter XMLs, feature cache, frames folder (keeps mp4 + mkv).
    "all":     same + removes source MP4 files (only MKVs remain).
    """
    import shutil

    label = " (process + source MP4)" if level == "all" else " (process files)"
    print(f"\nCleaning up{label}...")
    removed = 0

    for xml in xml_files:
        if xml.exists():
            xml.unlink()
            removed += 1

    for d in (audio.CACHE_DIR, Path("frames")):
        if d.exists() and d.is_dir():
            shutil.rmtree(d, ignore_errors=True)
            print(f"  - {d}/ removed")

    if level == "all":
        for src, mkv in converted:
            # Safety: only delete the source MP4 if its MKV exists and looks valid
            if mkv.exists() and mkv.stat().st_size > 1_000_000 and src.exists():
                src.unlink()
                removed += 1
        print("  - source MP4s removed (MKVs kept)")

    print(f"  {removed} file(s) removed")


def _force_utf8_output() -> None:
    """Reconfigure stdout/stderr to UTF-8 to avoid cp1252 crashes on Windows."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass


def main(argv: list[str] | None = None) -> int:
    _force_utf8_output()
    p = argparse.ArgumentParser(
        description="Detect Opening/Ending chapters and write them into an MKV."
    )
    p.add_argument("target", help="season folder or a single video file")
    p.add_argument("--out", default="./output_chapters", help="output folder")
    p.add_argument("--ext", default=None, help="file extension to process (e.g. .mp4)")
    p.add_argument("--dry-run", action="store_true",
                   help="print detected timestamps without writing anything")
    p.add_argument("--no-ai", action="store_true",
                   help="disable the music AI (recurrence only)")
    p.add_argument("--chapters-only", action="store_true",
                   help="write only .chapters.xml files (no MKV)")
    p.add_argument("--clean", action="store_true",
                   help="after muxing, remove process files "
                        "(XMLs, feature cache, frames); keep mp4 + mkv")
    p.add_argument("--clean-all", action="store_true",
                   help="after muxing, keep only the MKVs "
                        "(also removes source MP4 files)")
    p.add_argument("--min-support", type=int, default=2,
                   help="minimum number of episodes confirming a segment (default 2)")
    a = p.parse_args(argv)
    clean = "all" if a.clean_all else ("process" if a.clean else None)
    return run(a.target, a.out, a.ext, a.dry_run, not a.no_ai, a.min_support,
               a.chapters_only, clean)


if __name__ == "__main__":
    raise SystemExit(main())
