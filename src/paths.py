"""Folder layout for data runs.

Each run (e.g., "sample" for a small test, "full" for the real dataset) lives in its own
folder under data/, so it is self-contained and can be deleted on its own:

    data/<run>/raw/edgar/              SEC filing indexes, exactly as downloaded
    data/<run>/raw/filings/<TICKER>/   8-K and 10-K documents, exactly as downloaded
    data/<run>/processed/              outputs produced by our code

Files under raw/ are never edited. Anything derived from them goes in processed/.
"""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


@dataclass(frozen=True)
class RunPaths:
    root: Path

    @property
    def raw_edgar(self) -> Path:
        return self.root / "raw" / "edgar"

    @property
    def raw_filings(self) -> Path:
        return self.root / "raw" / "filings"

    @property
    def processed(self) -> Path:
        return self.root / "processed"


def run_paths(run: str) -> RunPaths:
    return RunPaths(DATA_DIR / run)
