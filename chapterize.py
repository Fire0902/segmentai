#!/usr/bin/env python
"""Point d'entrée : détection de chapitres Opening/Ending.

Exemples :
    python chapterize.py ./Saison1 --dry-run
    python chapterize.py ./Saison1 --out ./output_chapters
    python chapterize.py ./Saison1/Episode-7.mp4 --out ./output_chapters
"""
from chapterizer.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
