import numpy as np

from illiq.conformal import MondrianCalibrator, aci_run


def _cal(seed=0, n=500):
    r = np.random.default_rng(seed)
    return MondrianCalibrator(50).fit(np.abs(r.standard_normal(n)), np.zeros(n, int), np.zeros(n, int)), r


def test_alpha_moves_toward_coverage_and_is_clamped():
    cal, r = _cal()
    e = np.full(400, 50.0)                         # every score is a miss -> alpha must fall to the floor
    _, path = aci_run(cal, np.zeros(400, int), e, np.arange(400), 0.1, 0.05)
    assert path[0] == 0.1 and path[:3].tolist() == sorted(path[:3], reverse=True)
    assert path.min() < 1 / 501 and path.min() > -0.1     # dips below 1/(n+1) (infinite interval) but never winds up
    e = np.zeros(400)                              # every score covered -> alpha rises to the cap
    _, path = aci_run(cal, np.zeros(400, int), e, np.arange(400), 0.1, 0.05)
    assert path[-1] == 0.5


def test_no_feedback_means_no_update():
    cal, _ = _cal()
    _, path = aci_run(cal, np.zeros(50, int), np.full(50, 9.0), np.arange(50), 0.1, 0.05,
                      feedback=np.zeros(50, bool))
    assert np.all(path == 0.1)


def test_labels_revealed_only_after_batch():
    cal, r = _cal()
    e = np.abs(r.standard_normal(60)) * 3
    q, path = aci_run(cal, np.zeros(60, int), e, np.repeat(np.arange(3), 20), 0.1, 0.05)
    assert len(set(q[:20])) == 1 and path[0] == 0.1        # whole first batch priced with the initial alpha


def test_stress_window_aci_improves_coverage(experiment):
    _, ev = experiment
    s = ev["windows"]["stress"]
    assert s["aci"]["levels"][0.9]["picp"] >= s["static"]["levels"][0.9]["picp"] + 0.10
    t = ev["windows"]["test"]
    assert abs(t["static"]["levels"][0.9]["picp"] - 0.90) < 0.04     # calibrated in-distribution
    assert abs(t["aci"]["levels"][0.9]["picp"] - 0.90) < 0.04        # and ACI does no harm there
