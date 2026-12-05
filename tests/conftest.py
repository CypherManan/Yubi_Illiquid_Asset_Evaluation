import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dataclasses import replace

import pytest

from illiq import pipeline as P
from illiq import synth
from illiq.config import Config
from illiq.curve import CurveSet
from illiq.schema import load_curve_points, load_observations


@pytest.fixture(scope="session")
def market(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("mkt"))
    params = replace(synth.SynthParams(), n_bonds=600, n_issuers=90)
    info = synth.generate(42, d, params)
    tbl, rep = load_observations(info["observations"])
    cs = CurveSet(load_curve_points(info["curve"]))
    ty = P.truth_vector(tbl, P.load_truth(info["truth"]))
    return {"dir": d, "info": info, "tbl": tbl, "cs": cs, "ty": ty, "cfg": Config()}


@pytest.fixture(scope="session")
def experiment(market):
    B = P.build_everything(market["tbl"], market["cs"], market["cfg"], market["ty"])
    ev = P.evaluate_experiment(B, market["cfg"], market["ty"])
    return B, ev
