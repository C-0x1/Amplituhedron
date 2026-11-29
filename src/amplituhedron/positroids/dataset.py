"""Reference datasets of positroid cells in every encoding."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from amplituhedron.core.cache import content_hash
from amplituhedron.core.features import package_root
from amplituhedron.core.rng import make_rng
from amplituhedron.positroids.affine import AffinePermutation, as_affine
from amplituhedron.positroids.boundaries import boundary_cells
from amplituhedron.positroids.bridges import bridge_decomposition
from amplituhedron.positroids.enumeration import enumerate_cells, f_vector
from amplituhedron.positroids.le_network import le_of_affine
from amplituhedron.positroids.necklace import necklace_from_affine
from amplituhedron.positroids.oh import bases_of_cell

__all__ = ["build_dataset", "cell_record", "dataset_path", "load_dataset", "save_dataset", "verify_dataset"]
__features__ = ("R09", "R55")


def cell_record(f: Any) -> dict[str, Any]:
    """All encodings of one cell as JSON-friendly data."""
    cell = as_affine(f)
    return {
        "affine": list(cell.values),
        "one_line": list(cell.one_line()),
        "loops": cell.loops(),
        "coloops": cell.coloops(),
        "dimension": cell.dimension(),
        "necklace": [list(I) for I in necklace_from_affine(cell)],
        "le_diagram": [list(row) for row in le_of_affine(cell).fill],
        "bridges": [list(b) for b in bridge_decomposition(cell).bridges],
        "boundaries": [list(g.values) for g in boundary_cells(cell)],
        "num_bases": len(bases_of_cell(cell)),
    }


def build_dataset(k: int, n: int) -> dict[str, Any]:
    """The dataset of all cells of ``Gr>=0(k, n)`` with a content hash."""
    records = [cell_record(f) for f in enumerate_cells(k, n)]
    return {"k": k, "n": n, "f_vector": f_vector(k, n), "records": records, "sha256": content_hash(records)}


def dataset_path(k: int, n: int, folder: str | Path | None = None) -> Path:
    """Path of the dataset file (default folder: ``datasets/reference`` of a source checkout)."""
    base = Path(folder) if folder is not None else package_root().parent.parent / "datasets" / "reference"
    return base / f"positroids_k{k}_n{n}.json"


def save_dataset(data: dict[str, Any], folder: str | Path | None = None) -> Path:
    """Write a dataset and return its path."""
    path = dataset_path(data["k"], data["n"], folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return path


def load_dataset(k: int, n: int, folder: str | Path | None = None) -> dict[str, Any]:
    """Load the stored dataset, or rebuild it when no file is available."""
    path = dataset_path(k, n, folder)
    if path.is_file():
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return data
    return build_dataset(k, n)


def verify_dataset(data: dict[str, Any], seed: int = 0) -> bool:
    """Recompute the content hash and three randomly chosen records."""
    records = data["records"]
    if content_hash(records) != data["sha256"] or len(records) != sum(data["f_vector"]):
        return False
    rng = make_rng(seed)
    for idx in rng.integers(0, len(records), size=min(3, len(records))):
        record = records[int(idx)]
        if cell_record(AffinePermutation(tuple(record["affine"]))) != record:
            return False
    return True
