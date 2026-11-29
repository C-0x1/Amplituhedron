"""The experiment registry: finished runs kept in an SQLite database, with JSONL export and import."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import TracebackType
from typing import Any

from amplituhedron.core.configuration import get_config
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.serialization import dumps, loads
from amplituhedron.experiments.runner import ExperimentRecord

__all__ = ["ExperimentRegistry"]
__features__ = ("R47",)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    task TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    started TEXT,
    duration REAL NOT NULL,
    status TEXT NOT NULL,
    json TEXT NOT NULL
)
"""
_ORDER = "ORDER BY started IS NULL, started, rowid"


class ExperimentRegistry:
    """Store of experiment records.

    Parameters
    ----------
    path
        Database file.  ``None`` selects ``registry.sqlite`` in the configured data directory, and
        ``":memory:"`` keeps the registry in memory for the lifetime of the object.

    Examples
    --------
    >>> from amplituhedron.experiments.config import ExperimentConfig
    >>> from amplituhedron.experiments.runner import ExperimentRunner
    >>> registry = ExperimentRegistry(":memory:")
    >>> config = ExperimentConfig("census", "cell_census", {"k": 1, "n": 3})
    >>> record = ExperimentRunner(config, registry).run()
    >>> registry.get(record.id).outputs["f_vector"]
    [3, 3, 1]
    >>> [r.id == record.id for r in registry.find(task="cell_census")]
    [True]
    >>> registry.close()
    """

    def __init__(self, path: str | Path | None = None) -> None:
        if path is None:
            path = get_config().data_dir / "registry.sqlite"
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        self._connection = sqlite3.connect(self.path)
        with self._connection:
            self._connection.execute(_SCHEMA)

    def __enter__(self) -> ExperimentRegistry:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, value: BaseException | None, trace: TracebackType | None
    ) -> None:
        self.close()

    def __len__(self) -> int:
        return int(self._connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0])

    def __contains__(self, id: object) -> bool:
        row = self._connection.execute("SELECT 1 FROM runs WHERE id = ?", (str(id),)).fetchone()
        return row is not None

    def close(self) -> None:
        """Close the database connection (an in-memory registry is discarded)."""
        self._connection.close()

    def add(self, record: ExperimentRecord, replace: bool = False) -> str:
        """Store a record and return its id.

        Raises
        ------
        ValidationError
            If a record with the same id exists and ``replace`` is false.
        """
        if record.id in self and not replace:
            raise ValidationError(f"a run with id {record.id!r} is already registered")
        row = (
            record.id,
            record.config.name,
            record.config.task,
            record.config.config_hash(),
            record.started,
            float(record.duration),
            record.status,
            dumps(record.to_dict()),
        )
        with self._connection:
            self._connection.execute("INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)", row)
        return record.id

    def get(self, id: str) -> ExperimentRecord:
        """The record with the given id.

        Raises
        ------
        ValidationError
            If there is no such run.
        """
        row = self._connection.execute("SELECT json FROM runs WHERE id = ?", (id,)).fetchone()
        if row is None:
            raise ValidationError(f"no run with id {id!r}")
        return ExperimentRecord.from_dict(loads(row[0]))

    def _select(self, where: str, values: tuple[Any, ...], tail: str = "") -> list[ExperimentRecord]:
        rows = self._connection.execute(f"SELECT json FROM runs {where} {_ORDER} {tail}", values)
        return [ExperimentRecord.from_dict(loads(row[0])) for row in rows.fetchall()]

    def find(
        self, name: str | None = None, task: str | None = None, config_hash: str | None = None
    ) -> list[ExperimentRecord]:
        """Records that match every given criterion, oldest first (all records without criteria)."""
        criteria = {"name": name, "task": task, "config_hash": config_hash}
        given = [(column, value) for column, value in criteria.items() if value is not None]
        where = "WHERE " + " AND ".join(f"{column} = ?" for column, _ in given) if given else ""
        return self._select(where, tuple(value for _, value in given))

    def latest(self, n: int = 1) -> list[ExperimentRecord]:
        """The ``n`` most recently started records, newest first."""
        if n < 1:
            raise ValidationError(f"need n >= 1, got {n}")
        return self._select("", ())[::-1][:n]

    def delete(self, id: str) -> bool:
        """Remove a record; return whether it existed."""
        with self._connection:
            cursor = self._connection.execute("DELETE FROM runs WHERE id = ?", (id,))
        return cursor.rowcount > 0

    def export_jsonl(self, path: str | Path) -> int:
        """Write every record as one JSON line (oldest first); return the number written."""
        records = self.find()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(dumps(record.to_dict()) + "\n")
        return len(records)

    def import_jsonl(self, path: str | Path, replace: bool = False) -> int:
        """Add the records of a JSONL file; return the number added.

        Records whose id is already present are skipped unless ``replace`` is true.
        """
        added = 0
        with Path(path).open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = ExperimentRecord.from_dict(loads(line))
                except (ValueError, TypeError, KeyError) as exc:
                    raise ValidationError(f"line {number} of {path} is not an experiment record") from exc
                if record.id in self and not replace:
                    continue
                self.add(record, replace=True)
                added += 1
        return added
