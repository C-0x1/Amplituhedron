from fractions import Fraction

from amplituhedron.core.cache import content_hash, disk_cache, memoize
from amplituhedron.core.configuration import override


def test_memoize():
    calls = []

    @memoize(maxsize=8)
    def f(x):
        calls.append(x)
        return x * 2

    assert f(2) == 4 and f(2) == 4 and calls == [2]
    assert f.cache_info().hits == 1
    f.cache_clear()
    assert f(2) == 4 and calls == [2, 2]


def test_disk_cache(tmp_path):
    calls = []

    @disk_cache("demo")
    def g(x):
        calls.append(x)
        return {"value": x}

    with override(data_dir=tmp_path):
        assert g(3) == {"value": 3} and g(3) == {"value": 3}
        assert calls == [3]
        assert len(list((tmp_path / "cache" / "demo").glob("*.json"))) == 1


def test_content_hash():
    assert content_hash({"a": 1, "b": [Fraction(1, 2)]}) == content_hash({"b": [Fraction(1, 2)], "a": 1})
    assert content_hash({1, 2}) == content_hash({2, 1})
    assert content_hash([1, 2]) != content_hash([2, 1])
