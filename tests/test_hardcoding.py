"""Anti-hardcoding detectors (Yubi mandate 4)."""
import glob
import os
import re

import numpy as np

from illiq import pipeline as P

SRC = os.path.join(os.path.dirname(__file__), "..", "src", "illiq")


def test_no_bond_issuer_or_synth_import_in_model_code():
    for f in glob.glob(os.path.join(SRC, "*.py")):
        name = os.path.basename(f)
        txt = open(f).read()
        if name != "synth.py":
            assert not re.search(r"\bB\d{5}\b|ISS\d{4}", txt), name          # no per-bond / per-issuer constants
        if name not in ("synth.py", "cli.py", "bench.py"):
            assert "import synth" not in txt and "from .synth" not in txt and "from . import synth" not in txt, name


def test_spread_level_shift_equivariance(market):
    """Shift every observed yield by +50bp: predicted spreads move by ~+50bp (nothing keyed to absolute levels).

    Regression test: an earlier version leaked absolute spread levels via fallback-filled anchors (err up to 13bp)."""
    tbl, cs, cfg = market["tbl"], market["cs"], market["cfg"]
    sp = P.split_indices(tbl, cfg.data)
    B = P.build_everything(tbl, cs, cfg, market["ty"], split=sp)
    t2 = tbl.take(np.arange(len(tbl))); t2["y"] = t2["y"] + 0.005
    B2 = P.build_everything(t2, cs, cfg, market["ty"], split=sp)
    tg = sp["test"][:1000]
    a = B["v"].predict_spread(B["ds"].take(tg)).point; b = B2["v"].predict_spread(B2["ds"].take(tg)).point
    err = np.abs(b - a - 50.0)
    assert err.max() < 1.0
