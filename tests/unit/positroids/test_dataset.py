from amplituhedron.positroids.dataset import (
    build_dataset,
    cell_record,
    load_dataset,
    save_dataset,
    verify_dataset,
)


def test_build_save_load_verify(tmp_path):
    data = build_dataset(2, 4)
    assert len(data["records"]) == 33 and data["f_vector"] == [6, 12, 10, 4, 1]
    save_dataset(data, tmp_path)
    assert load_dataset(2, 4, tmp_path) == data and verify_dataset(data)
    assert load_dataset(1, 3, tmp_path)["f_vector"] == [3, 3, 1]
    tampered = {**data, "records": [dict(r) for r in data["records"]]}
    tampered["records"][0]["dimension"] = 99
    assert not verify_dataset(tampered)


def test_record():
    r = cell_record((2, 5, 4, 7))
    assert (
        r["dimension"] == 2 and r["num_bases"] == 4 and r["necklace"][0] == [1, 3] and len(r["bridges"]) == 2
    )
