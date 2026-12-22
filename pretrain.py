"""Source-checkout training entry point; safe to import without starting training."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

if __name__ == "__main__":
    from model.trainer import main

    main()
