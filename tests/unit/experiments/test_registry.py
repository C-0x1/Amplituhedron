"""The experiment registry: SQLite storage, queries and JSONL exchange."""

from __future__ import annotations

import pytest

from amplituhedron.core.configuration import override
from amplituhedron.core.errors import ValidationError
from amplituhedron.experiments.config import ExperimentConfig
from amplituhedron.experiments.registry import ExperimentRegistry
from amplituhedron.experiments.runner import ExperimentRunner

CENSUS = ExperimentConfig("census", "cell_census", {"k": 2, "n": 4})
SAMPLING = ExperimentConfig("sampling", "sample_positivity", {"k": 2, "n": 4, "count": 3}, seed=5)


@pytest.fixture
def registry():
    with ExperimentRegistry(":memory:") as store:
        yield store


def test_add_get_find_round_trip_in_memory(registry):
    census = ExperimentRunner(CENSUS, registry).run()
    sampling = ExperimentRunner(SAMPLING, registry).run()
    assert len(registry) == 2 and census.id in registry and "missing" not in registry
    assert registry.get(census.id) == census
    assert registry.get(sampling.id).outputs["smallest_minor"] == sampling.outputs["smallest_minor"]
    assert [r.id for r in registry.find(name="census")] == [census.id]
    assert [r.id for r in registry.find(task="sample_positivity")] == [sampling.id]
    assert [r.id for r in registry.find(config_hash=CENSUS.config_hash())] == [census.id]
    assert registry.find(name="census", task="sample_positivity") == []
    assert [r.id for r in registry.find()] == [census.id, sampling.id]


def test_latest_is_newest_first(registry):
    ids = [ExperimentRunner(CENSUS, registry).run().id for _ in range(3)]
    assert [r.id for r in registry.latest(2)] == ids[::-1][:2]
    assert [r.id for r in registry.latest()] == [ids[-1]]
    with pytest.raises(ValidationError, match="n >= 1"):
        registry.latest(0)


def test_duplicates_missing_ids_and_delete(registry):
    record = ExperimentRunner(CENSUS).run()
    assert registry.add(record) == record.id
    with pytest.raises(ValidationError, match="already registered"):
        registry.add(record)
    record.artifacts.append("report.md")
    registry.add(record, replace=True)
    assert registry.get(record.id).artifacts == ["report.md"] and len(registry) == 1
    with pytest.raises(ValidationError, match="no run with id"):
        registry.get("0" * 32)
    assert registry.delete(record.id) is True
    assert registry.delete(record.id) is False and len(registry) == 0


def test_export_and_import_jsonl_preserve_records(registry, tmp_path):
    records = [ExperimentRunner(config, registry).run() for config in (CENSUS, SAMPLING)]
    path = tmp_path / "out" / "runs.jsonl"
    assert registry.export_jsonl(path) == 2
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2
    with ExperimentRegistry(":memory:") as other:
        assert other.import_jsonl(path) == 2
        assert other.find() == records
        assert other.import_jsonl(path) == 0  # already present
        assert other.import_jsonl(path, replace=True) == 2 and len(other) == 2


def test_import_refuses_lines_that_are_not_records(registry, tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('\n{"id": "abc"}\n', encoding="utf-8")
    with pytest.raises(ValidationError, match="line 2"):
        registry.import_jsonl(path)
    path.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="line 1"):
        registry.import_jsonl(path)


def test_file_registry_persists_between_connections(tmp_path):
    path = tmp_path / "nested" / "registry.sqlite"
    with ExperimentRegistry(path) as first:
        record = ExperimentRunner(CENSUS, first).run()
    with ExperimentRegistry(path) as second:
        assert second.get(record.id).outputs["f_vector"] == [6, 12, 10, 4, 1]


def test_default_location_is_the_configured_data_directory(tmp_path):
    with override(data_dir=tmp_path / "data"), ExperimentRegistry() as store:
        assert store.path == str(tmp_path / "data" / "registry.sqlite")
        assert (tmp_path / "data" / "registry.sqlite").is_file()
