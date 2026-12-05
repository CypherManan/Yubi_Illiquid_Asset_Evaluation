import os

from illiq import cli


def _run(seed, out):
    assert cli.main(["run", "--seed", str(seed), "--out", str(out), "--n-bonds", "250"]) == 0
    return open(os.path.join(out, "predictions.csv"), "rb").read()


def test_same_seed_byte_identical_and_different_seed_differs(tmp_path):
    a = _run(7, tmp_path / "a"); b = _run(7, tmp_path / "b"); c = _run(8, tmp_path / "c")
    assert a == b and len(a) > 1000
    assert a != c
