import pytest

from amplituhedron.core.configuration import (
    get_config,
    load_config,
    override,
    reset_config,
    save_config,
    set_config,
)
from amplituhedron.core.errors import ValidationError


@pytest.fixture(autouse=True)
def _restore():
    yield
    reset_config()


def test_override_restores():
    before = get_config().tolerance
    with override(tolerance=1e-3):
        assert get_config().tolerance == 1e-3
    assert get_config().tolerance == before


def test_env(monkeypatch):
    monkeypatch.setenv("AMPLITUHEDRON_PRECISION", "80")
    monkeypatch.setenv("AMPLITUHEDRON_SEED", "7")
    assert reset_config().precision_digits == 80 and get_config().seed == 7


def test_unknown_key_and_files(tmp_path):
    with pytest.raises(ValidationError):
        set_config(nonsense=1)
    with pytest.raises(ValidationError), override(nonsense=1):
        pass
    set_config(seed=99, data_dir=tmp_path)
    save_config(tmp_path / "c.json")
    set_config(seed=1)
    assert load_config(tmp_path / "c.json").seed == 99 and get_config().data_dir == tmp_path
