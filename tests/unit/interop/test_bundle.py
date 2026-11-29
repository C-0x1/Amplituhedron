"""Research bundles: creation, manifest contents, verification, tampering, listing and safe extraction."""

from __future__ import annotations

import hashlib
import json
import zipfile

import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.experiments.config import ExperimentConfig
from amplituhedron.experiments.runner import ExperimentRunner
from amplituhedron.interop.bundle import FORMAT, create_bundle, extract_bundle, list_bundle, verify_bundle


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "source" / "cells.csv"
    path.parent.mkdir()
    path.write_text("n,cells\n1,1\n2,3\n3,7\n", encoding="utf-8")
    return path


def _rewrite_member(source, destination, member, new_bytes):
    """Copy a zip archive, replacing one member's bytes (the archive stays a valid zip)."""
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(destination, "w") as new:
        for info in old.infolist():
            data = new_bytes if info.filename == member else old.read(info.filename)
            new.writestr(info.filename, data)


def test_bundle_with_one_dataset_verifies(tmp_path, dataset):
    bundle = create_bundle(tmp_path / "study.zip", datasets=[dataset])
    report = verify_bundle(bundle)
    assert report == {"ok": True, "problems": [], "files": 1}


def test_one_changed_byte_in_the_member_fails_verification(tmp_path, dataset):
    bundle = create_bundle(tmp_path / "study.zip", datasets=[dataset])
    original = zipfile.ZipFile(bundle).read("datasets/cells.csv")
    flipped = bytearray(original)
    flipped[0] ^= 0x01
    tampered = tmp_path / "tampered.zip"
    _rewrite_member(bundle, tampered, "datasets/cells.csv", bytes(flipped))
    report = verify_bundle(tampered)
    assert report["ok"] is False
    assert any("SHA-256" in problem for problem in report["problems"])
    with pytest.raises(ValidationError):
        extract_bundle(tampered, tmp_path / "out")


def test_manifest_records_format_licence_environment_and_extra(tmp_path, dataset):
    bundle = create_bundle(tmp_path / "study.zip", datasets=[dataset], extra={"purpose": "demo", "k": 2})
    manifest = json.loads(zipfile.ZipFile(bundle).read("manifest.json"))
    assert manifest["format"] == FORMAT
    assert manifest["licence"] == "MIT"
    assert manifest["created"]
    assert manifest["environment"]["python"]
    assert manifest["extra"] == {"purpose": "demo", "k": 2}
    assert [entry["path"] for entry in manifest["files"]] == ["datasets/cells.csv"]


def test_list_bundle_gives_paths_sizes_and_digests(tmp_path, dataset):
    bundle = create_bundle(tmp_path / "study.zip", datasets=[dataset])
    entries = list_bundle(bundle)
    assert len(entries) == 1
    assert entries[0]["path"] == "datasets/cells.csv"
    assert entries[0]["size"] == dataset.stat().st_size
    assert len(entries[0]["sha256"]) == 64


def test_experiment_records_are_stored_as_json_members(tmp_path):
    config = ExperimentConfig(name="census", task="cell_census", parameters={"k": 2, "n": 4})
    record = ExperimentRunner(config).run()
    bundle = create_bundle(tmp_path / "runs.zip", records=[record])
    names = zipfile.ZipFile(bundle).namelist()
    assert any(name.startswith("records/0000-") and name.endswith(".json") for name in names)
    assert verify_bundle(bundle)["ok"] is True


def test_unlisted_members_are_reported(tmp_path, dataset):
    bundle = create_bundle(tmp_path / "study.zip", datasets=[dataset])
    extended = tmp_path / "extended.zip"
    with zipfile.ZipFile(bundle) as old, zipfile.ZipFile(extended, "w") as new:
        for name in old.namelist():
            new.writestr(name, old.read(name))
        new.writestr("notes.txt", "not in the manifest")
    report = verify_bundle(extended)
    assert report["ok"] is False
    assert any("notes.txt" in problem for problem in report["problems"])


def test_unsafe_member_names_are_reported_and_never_extracted(tmp_path):
    payload = b"escape"
    digest = hashlib.sha256(payload).hexdigest()
    manifest = {
        "format": FORMAT,
        "files": [{"path": "../escape.txt", "sha256": digest, "size": len(payload)}],
    }
    bundle = tmp_path / "evil.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        archive.writestr("../escape.txt", payload)
    assert verify_bundle(bundle)["ok"] is False
    with pytest.raises(ValidationError):
        extract_bundle(bundle, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_files_that_are_not_bundles_are_reported(tmp_path):
    plain = tmp_path / "plain.zip"
    with zipfile.ZipFile(plain, "w") as archive:
        archive.writestr("readme.txt", "hello")
    assert verify_bundle(plain)["ok"] is False
    assert verify_bundle(tmp_path / "missing.zip")["ok"] is False
    not_zip = tmp_path / "text.zip"
    not_zip.write_text("definitely not a zip", encoding="utf-8")
    assert verify_bundle(not_zip)["ok"] is False
    with pytest.raises(ValidationError):
        list_bundle(plain)


def test_extraction_restores_the_dataset(tmp_path, dataset):
    bundle = create_bundle(tmp_path / "study.zip", datasets=[dataset])
    folder = extract_bundle(bundle, tmp_path / "restored")
    assert (folder / "datasets" / "cells.csv").read_text(encoding="utf-8") == dataset.read_text(
        encoding="utf-8"
    )


def test_creation_inputs_are_checked(tmp_path, dataset):
    with pytest.raises(ValidationError):
        create_bundle(tmp_path / "a.zip", datasets=[tmp_path / "absent.csv"])
    twin = tmp_path / "other" / "cells.csv"
    twin.parent.mkdir()
    twin.write_text("x", encoding="utf-8")
    with pytest.raises(ValidationError):
        create_bundle(tmp_path / "b.zip", datasets=[dataset, twin])
    with pytest.raises(ValidationError):
        create_bundle(tmp_path / "c.zip", extra={"bad": object()})
