"""No network. Runtime is exercised on five locally simulated qubits."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from qiskit import qpy
from qiskit_ibm_runtime.executor_sampler import Sampler
from qiskit_ibm_runtime.fake_provider import FakeManilaV2
from qiskit_ibm_runtime.fake_provider.local_runtime_job import LocalRuntimeJob
from qiskit_ibm_runtime.runtime_job_v2 import RuntimeJobV2

from qmb import hardware
from qmb.circuits import quantized_segments

CONFIG = Path(__file__).resolve().parents[1] / "configs/hardware.yaml"


@pytest.fixture
def planned(tmp_path):
    run = tmp_path / "pilot"
    backend = FakeManilaV2()
    manifest = hardware.plan(backend, "fixture", "pilot", CONFIG, run)
    return run, backend, manifest


def test_open_plan_only():
    service = Mock()
    service.instances.return_value = [{"crn": "other", "plan": "open"}, {"crn": "mine", "plan": "pay-as-you-go"}]
    with pytest.raises(ValueError, match="Open Plan"):
        hardware.verify_open(service, "mine")
    hardware.verify_open(service, "other")


def test_isa_timing():
    t = SimpleNamespace(granularity=4, pulse_alignment=8, acquire_alignment=16, min_length=32)
    assert quantized_segments("echo", 99e-9, 1e-9, t) == [48, 48]
    assert quantized_segments("echo", 0, 1e-9, t) == [0, 0]
    assert quantized_segments("t1", 1e-9, 1e-9, t) == [32]
    with pytest.raises(ValueError):
        quantized_segments("ramsey", -1, 1, t)


def test_main_layout_time_and_phase(tmp_path):
    backend = FakeManilaV2()
    run = tmp_path / "main"
    m = hardware.plan(backend, "fixture", "main", CONFIG, run, qubit=1)
    with (run / "circuits.qpy").open("rb") as f:
        circuits = qpy.load(f)
    with (run / "circuit_map.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(circuits) == 48
    assert m["shots_requested"] == 1024 and m["physical_qubit"] == 1
    assert [int(r["original_index"]) for r in rows] != list(range(48))
    for i, (r, c) in enumerate(zip(rows, circuits, strict=True)):
        assert c.layout.final_index_layout() == [1]
        assert r["circuit_id"] == c.metadata["circuit_id"] and int(r["submission_index"]) == i
        delays = json.loads(r["delay_segments_dt"])
        actual = float(r["actual_free_evolution_s"])
        assert actual == pytest.approx(sum(delays) * backend.dt)
        assert float(r["estimated_circuit_duration_s"]) >= actual
        if r["protocol"] == "ramsey":
            assert float(r["analysis_phase_rad"]) == pytest.approx(2 * np.pi * m["reference_hz"] * actual)
        if r["protocol"] == "echo":
            assert len(delays) == 2 and delays[0] == delays[1]


def test_altered_plan_is_refused(planned):
    run, _, _ = planned
    with pytest.raises(ValueError, match="different IBM instance"):
        hardware.read_plan(run, "OTHER")
    with (run / "circuit_map.csv").open("a") as f:
        f.write("edit")
    with pytest.raises(ValueError, match="Changed plan file"):
        hardware.read_plan(run, "fixture")


def test_submission_requires_confirmation_and_survives_ambiguous_failure(planned, monkeypatch):
    run, backend, _ = planned
    service = Mock()
    service.instances.return_value = [{"crn": "fixture", "plan": "open"}]
    service.active_instance.return_value = "fixture"
    service.backends.return_value = [backend]
    sampler = Mock()
    sampler.run.side_effect = ConnectionError("lost response")
    monkeypatch.setattr(hardware, "Sampler", lambda **kwargs: sampler)
    with pytest.raises(ValueError, match="confirm-submit"):
        hardware.submit(service, "fixture", run, False)
    assert not (run / "job_manifest.json").exists()
    with pytest.raises(ConnectionError):
        hardware.submit(service, "fixture", run, True)
    assert json.loads((run / "job_manifest.json").read_text())["job_id"] is None
    with pytest.raises(FileExistsError):
        hardware.submit(service, "fixture", run, True)
    assert sampler.run.call_count == 1


def test_sampler_fresh_job_decode_and_idempotent_recovery(planned):
    run, backend, manifest = planned
    with (run / "circuits.qpy").open("rb") as f:
        circuits = qpy.load(f)
    # Start a real local executor job with the same primitive and options as production.
    sampler = Sampler(mode=backend, options=manifest["options"])
    local = sampler.run(circuits, shots=32)
    # Obtain the pre-Sampler Executor result and discard the submitting Sampler.
    raw_executor_result = super(LocalRuntimeJob, local).result()
    del sampler, local
    service = Mock()
    service.active_instance.return_value = "fixture"
    transport = Mock()
    transport.job_results.return_value = raw_executor_result
    # Newly constructed RuntimeJobV2 with default Executor decoder chain, as after service.job(id).
    job = RuntimeJobV2(backend, transport, "local-fixture", "executor", service, tags=[manifest["run_id"]])
    job.wait_for_final_state = Mock()
    service.jobs.return_value = [job]
    service.job.return_value = job
    # No receipt ID emulates process termination after the submission was accepted.
    hardware.write_json(run / "job_manifest.json", {"job_id": None, "submitted_at": hardware.now()})
    hardware.fetch(service, "fixture", run)
    original = (run / "counts.json").read_bytes()
    hardware.fetch(service, "fixture", run)
    assert original == (run / "counts.json").read_bytes()
    assert service.jobs.call_count == 1 and service.job.call_count == 2
    with (run / "observations.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    assert all(int(r["shots_returned"]) == 32 and int(r["shots_requested"]) == 256 for r in rows)
    assert all(int(r["counts_0"]) + int(r["counts_1"]) == 32 for r in rows)
    assert all(r["success_count"] == r['counts_1' if r['protocol'] == 't1' else 'counts_0'] for r in rows)
