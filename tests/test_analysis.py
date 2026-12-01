import json

import numpy as np
import pandas as pd
import pytest

from qmb.analysis import analyze_run, fit_protocol, validate_observations, wilson


def make_frame(protocol="t1", source="synthetic", n=10000):
    t = np.linspace(0, 600e-6, 61)
    phase = 2*np.pi*10000*t if protocol == "ramsey" else np.zeros_like(t)
    if protocol == "t1":
        ideal = np.exp(-t/200e-6)
    elif protocol == "ramsey":
        ideal = (1+np.exp(-t/100e-6)*np.cos(phase+2*np.pi*1200*t+0.3))/2
    else:
        ideal = (1+np.exp(-t/150e-6))/2
    # Nonideal readout from a monotone two-outcome response matrix.
    p = 0.04 + (0.94-0.04)*ideal
    k = np.random.default_rng(10).binomial(n,p)
    is_t1 = protocol == "t1"
    return pd.DataFrame(dict(protocol=protocol, source=source, actual_free_evolution_s=t,
                             counts_0=n-k if is_t1 else k, counts_1=k if is_t1 else n-k,
                             shots_returned=n, success_count=k, observable="p1" if is_t1 else "p0",
                             analysis_phase_rad=phase, circuit_id=[f"test-{i}" for i in range(len(t))],
                             backend_name="offline-fixture", physical_qubit=0, job_id="mock-fixture"))


def test_wilson_intervals_handle_all_or_none():
    lo, hi = wilson(np.array([0,100]),100)
    assert lo[0] == pytest.approx(0)
    assert hi[1] == pytest.approx(1)
    assert hi[0] > 0 and lo[1] < 1


@pytest.mark.parametrize("source", ["synthetic", "ibm_qpu"])
def test_t1_fit_recovers_time_with_unknown_readout_and_source(source):
    f = make_frame(source=source)
    validate_observations(f)
    ans, _ = fit_protocol(f, "t1")
    assert ans["status"] == "ok"
    interval = ans["parameters"]["decay_time_s"]
    assert interval["lo95"] < 200e-6 < interval["hi95"]


def test_recovery_of_hardware_style_ramsey_detuning_and_envelope():
    f = make_frame(protocol="ramsey")
    ans, _ = fit_protocol(f, "ramsey")
    assert ans["status"] == "ok"
    p = ans["parameters"]
    assert abs(p["decay_time_s"]["value"]-100e-6) < 10e-6
    assert abs(p["residual_frequency_hz"]["value"]-1200) < 120


def test_pilot_can_be_inconclusive():
    ans, func = fit_protocol(make_frame().iloc[:3], "t1")
    assert ans["status"] == "inconclusive" and func is None


@pytest.mark.parametrize("column, value", [("success_count", 0), ("counts_0", -1),
                                            ("shots_returned", 7000), ("actual_free_evolution_s", -1)])
def test_invalid_observation_is_rejected(column, value):
    f = make_frame()
    f.loc[0,column] = value
    with pytest.raises(ValueError):
        validate_observations(f)


def test_time_unit_crosscheck_from_hardware_delay_segments():
    f = make_frame(source="ibm_qpu")
    f["backend_dt_s"] = 1e-9
    f["delay_segments_dt"] = [json.dumps([round(t/1e-9)]) for t in f.actual_free_evolution_s]
    validate_observations(f)
    f.loc[1,"actual_free_evolution_s"] *= 1e6
    with pytest.raises(ValueError,match="expected seconds"):
        validate_observations(f)


def test_raw_hardware_counts_consistency_before_fitting(tmp_path):
    f = make_frame(source="ibm_qpu").iloc[:3]
    f.to_csv(tmp_path/"observations.csv",index=False)
    raw = {"source":"ibm_qpu", "register":"meas",
           "counts":[{"circuit_id":r.circuit_id, "counts":{"0":r.counts_0,"1":r.counts_1}}
                     for r in f.itertuples()]}
    raw["counts"][1]["counts"]["1"] += 1
    (tmp_path/"counts.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="Counts disagree"):
        analyze_run(tmp_path, tmp_path/"derived")
