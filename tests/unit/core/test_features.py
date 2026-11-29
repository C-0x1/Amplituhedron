from amplituhedron.core.features import feature_status, implemented_features, load_catalog


def test_catalog_ids_unique_and_complete():
    cat = load_catalog()
    ids = [f.id for f in cat]
    assert len(ids) == len(set(ids))
    assert sum(f.kind == "core" for f in cat) == 4
    assert sum(f.kind == "research" for f in cat) == 55
    assert sum(f.kind == "ai" for f in cat) >= 60


def test_status_rows_match_catalog():
    rows = feature_status()
    assert [r["id"] for r in rows] == [f.id for f in load_catalog()]
    done = implemented_features()
    for r in rows:
        assert (r["status"] == "implemented") == (r["id"] in done)
