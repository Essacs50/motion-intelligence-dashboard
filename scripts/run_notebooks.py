"""Execute notebooks in place so their outputs are saved for the reader.

    python scripts/run_notebooks.py 01 02
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"


def run(stem: str) -> None:
    path = NB / stem
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=900, kernel_name="python3",
                            resources={"metadata": {"path": str(ROOT)}})
    client.execute()
    nbformat.write(nb, path)
    print("executed", path.name)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        matches = sorted(p.name for p in NB.glob(f"{arg}*.ipynb"))
        for m in matches:
            run(m)
