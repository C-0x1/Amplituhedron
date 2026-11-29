r"""Research bundles: zip archives of records, notebooks, datasets and figures, with a verified manifest.

A bundle holds a ``manifest.json`` that lists every other member with its size and SHA-256 digest, plus the
environment in which it was made, the creation time, the licence and any extra metadata. :func:`verify_bundle`
recomputes every digest, so a single changed byte is reported. :func:`extract_bundle` verifies first and then
refuses member names that would escape the target folder.

Examples
--------
>>> import tempfile, pathlib
>>> folder = pathlib.Path(tempfile.mkdtemp())
>>> data = folder / "values.csv"
>>> _ = data.write_text("n,cells\n1,1\n2,3\n", encoding="utf-8")
>>> bundle = create_bundle(folder / "study.zip", datasets=[data])
>>> verify_bundle(bundle)["ok"]
True
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import zipfile
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from amplituhedron.core.configuration import get_config
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.serialization import dumps, to_jsonable
from amplituhedron.experiments.reproducibility import capture_environment

__all__ = ["FORMAT", "create_bundle", "extract_bundle", "list_bundle", "verify_bundle"]
__features__ = ("R55",)

FORMAT = "amplituhedron-bundle-1"
MANIFEST = "manifest.json"
LICENCE = "MIT"
_FOLDERS = ("records", "notebooks", "datasets", "figures")
_SAFE_STEM = re.compile(r"[^A-Za-z0-9_.-]+")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_member(name: str) -> bool:
    if not name or name.startswith("/") or "\\" in name:
        return False
    parts = PurePosixPath(name).parts
    return bool(parts) and ".." not in parts and "." not in parts


def _record_members(records: Iterable[Any]) -> dict[str, bytes]:
    members: dict[str, bytes] = {}
    for index, record in enumerate(records):
        data = record.to_dict() if hasattr(record, "to_dict") else dict(record)
        identifier = _SAFE_STEM.sub("-", str(data.get("id", index)))
        members[f"records/{index:04d}-{identifier}.json"] = dumps(data, indent=2).encode("utf-8")
    return members


def _file_members(folder: str, items: Iterable[str | Path], members: dict[str, bytes]) -> None:
    for item in items:
        source = Path(item)
        if not source.is_file():
            raise ValidationError(f"{folder} member {str(source)!r} is not a file")
        name = f"{folder}/{source.name}"
        if name in members:
            raise ValidationError(f"two bundle members are called {name!r}")
        members[name] = source.read_bytes()


def create_bundle(
    path: str | Path,
    records: Iterable[Any] = (),
    notebooks: Iterable[str | Path] = (),
    datasets: Iterable[str | Path] = (),
    figures: Iterable[str | Path] = (),
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write a zip bundle and return its path.

    Parameters
    ----------
    path:
        Destination file.
    records:
        Experiment records (objects with ``to_dict`` or plain dictionaries), stored as JSON.
    notebooks, datasets, figures:
        Existing files, copied into the bundle under their own names.
    extra:
        JSON-compatible metadata stored in the manifest.

    Raises
    ------
    ValidationError
        If a named file does not exist, two members would have the same name, or ``extra`` is not JSON-ready.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> folder = pathlib.Path(tempfile.mkdtemp())
    >>> out = create_bundle(folder / "empty.zip", extra={"purpose": "demo"})
    >>> list_bundle(out)
    []
    """
    members = _record_members(records)
    _file_members("notebooks", notebooks, members)
    _file_members("datasets", datasets, members)
    _file_members("figures", figures, members)
    config = get_config()
    manifest: dict[str, Any] = {
        "format": FORMAT,
        "created": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "licence": LICENCE,
        "environment": capture_environment(config.precision_digits, config.seed),
        "files": [
            {"path": name, "sha256": _digest(data), "size": len(data)} for name, data in members.items()
        ],
        "extra": to_jsonable(dict(extra or {})),
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(MANIFEST, dumps(manifest, indent=2))
        for name, data in members.items():
            archive.writestr(name, data)
    return target


def _read_manifest(archive: zipfile.ZipFile) -> dict[str, Any]:
    if MANIFEST not in archive.namelist():
        raise ValidationError("the bundle has no manifest")
    try:
        manifest = json.loads(archive.read(MANIFEST).decode("utf-8"))
    except (ValueError, zipfile.BadZipFile) as exc:
        raise ValidationError("the bundle manifest cannot be read") from exc
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise ValidationError(f"the bundle is not of format {FORMAT}")
    return manifest


def verify_bundle(path: str | Path) -> dict[str, Any]:
    """Check every member against the manifest: presence, size, SHA-256, and no unlisted members.

    Returns
    -------
    dict
        ``ok`` (bool), ``problems`` (list of text) and ``files`` (number of listed members). A file that is
        not a bundle is reported as a problem rather than raising.

    Examples
    --------
    >>> verify_bundle("/nonexistent/bundle.zip")["ok"]
    False
    """
    try:
        archive = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile):
        return {"ok": False, "problems": ["not a readable zip archive"], "files": 0}
    problems: list[str] = []
    with archive:
        try:
            manifest = _read_manifest(archive)
        except ValidationError as exc:
            return {"ok": False, "problems": [str(exc)], "files": 0}
        listed = manifest.get("files", [])
        listed_names = {entry["path"] for entry in listed}
        for entry in listed:
            name = entry["path"]
            if not _safe_member(name):
                problems.append(f"unsafe member name {name!r}")
                continue
            if name not in archive.namelist():
                problems.append(f"member {name!r} is missing")
                continue
            try:
                data = archive.read(name)
            except zipfile.BadZipFile:
                problems.append(f"member {name!r} is corrupt")
                continue
            if len(data) != entry["size"]:
                problems.append(f"member {name!r} has the wrong size")
            if _digest(data) != entry["sha256"]:
                problems.append(f"member {name!r} fails its SHA-256 check")
        for name in archive.namelist():
            if name != MANIFEST and name not in listed_names:
                problems.append(f"member {name!r} is not listed in the manifest")
    return {"ok": not problems, "problems": problems, "files": len(listed)}


def list_bundle(path: str | Path) -> list[dict[str, Any]]:
    """The manifest's file entries (path, size, SHA-256) without checking their contents.

    Raises
    ------
    ValidationError
        If the file is not a readable bundle.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            manifest = _read_manifest(archive)
    except (OSError, zipfile.BadZipFile) as exc:
        raise ValidationError(f"{path} is not a readable bundle") from exc
    return [dict(entry) for entry in manifest.get("files", [])]


def extract_bundle(path: str | Path, folder: str | Path) -> Path:
    r"""Verify a bundle, then extract its members into ``folder``.

    Raises
    ------
    ValidationError
        If verification fails, or a member name would leave the folder.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> root = pathlib.Path(tempfile.mkdtemp())
    >>> data = root / "x.csv"
    >>> _ = data.write_text("a\n", encoding="utf-8")
    >>> bundle = create_bundle(root / "b.zip", datasets=[data])
    >>> (extract_bundle(bundle, root / "out") / "datasets" / "x.csv").read_text(encoding="utf-8")
    'a\n'
    """
    report = verify_bundle(path)
    if not report["ok"]:
        raise ValidationError("the bundle does not verify: " + "; ".join(report["problems"]))
    target = Path(folder)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if name == MANIFEST:
                continue
            if not _safe_member(name):
                raise ValidationError(f"refusing to extract unsafe member {name!r}")
            destination = (target / name).resolve()
            if target.resolve() not in destination.parents:
                raise ValidationError(f"refusing to extract {name!r} outside the target folder")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(name))
    return target
