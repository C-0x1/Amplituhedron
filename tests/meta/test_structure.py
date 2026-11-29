"""Structural conventions that keep every module small, documented, tested and auto-stitched."""

import ast

import pytest

from amplituhedron._autoload import scan_literal
from amplituhedron.core.features import load_catalog, package_root

ROOT = package_root()
REPO = ROOT.parent.parent
MODULES = sorted(p for p in ROOT.rglob("*.py") if not p.name.startswith("_"))
MAX_LINES = 400
# packages whose modules deliberately share one interface (register/router/...)
INTERFACE_PACKAGES = {"cli/commands", "server/routes", "viz/gallery", "ai/tools"}


def _ids(paths):
    return [str(p.relative_to(ROOT)) for p in paths]


@pytest.mark.parametrize("path", MODULES, ids=_ids(MODULES))
def test_module_conventions(path):
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert ast.get_docstring(tree), "module docstring missing"
    assert scan_literal(path, "__all__"), "literal __all__ missing or empty"
    assert len(source.splitlines()) <= MAX_LINES, f"module longer than {MAX_LINES} lines; split it"
    known = {f.id for f in load_catalog()}
    assert set(scan_literal(path, "__features__")) <= known, "unknown feature id in __features__"


@pytest.mark.parametrize("path", MODULES, ids=_ids(MODULES))
def test_module_has_unit_tests(path):
    rel = path.relative_to(ROOT)
    expected = REPO / "tests" / "unit" / rel.parent / f"test_{rel.stem}.py"
    assert expected.is_file(), f"missing unit tests: {expected.relative_to(REPO)}"


def test_no_public_name_collisions():
    for folder in sorted({p.parent for p in MODULES}):
        if folder.relative_to(ROOT).as_posix() in INTERFACE_PACKAGES:
            continue
        seen: dict[str, str] = {}
        siblings = {p.stem for p in folder.glob("*.py")} | {p.name for p in folder.iterdir() if p.is_dir()}
        for path in sorted(folder.glob("*.py")):
            if path.name.startswith("_"):
                continue
            for name in scan_literal(path, "__all__"):
                assert name not in siblings, f"{path}: public name {name!r} shadows a sibling module"
                assert name not in seen, f"{name!r} exported by both {seen[name]} and {path.name}"
                seen[name] = path.name


def test_every_package_has_init():
    for folder in sorted({p.parent for p in MODULES}):
        assert (folder / "__init__.py").is_file(), f"{folder} lacks __init__.py"
