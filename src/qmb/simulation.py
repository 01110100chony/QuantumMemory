"""Time-resolved one-qubit Aer circuits and sampled readout of a static Gaussian ensemble."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, qpy
from qiskit.quantum_info import SuperOp
from qiskit_aer import AerSimulator
from qiskit_aer.noise import thermal_relaxation_error

from qmb.model import bloch_numeric, echo_numeric, protocol_probability

PROTOCOLS = ("t1", "ramsey", "echo")


def detunings(mean, sigma, nodes):
    """Integrate a normal law using physicists' Gauss-Hermite nodes."""
    if sigma == 0:
        return np.array([mean]), np.array([1.0])
    abscissa, weights = np.polynomial.hermite.hermgauss(nodes)
    return mean + np.sqrt(2) * sigma * abscissa, weights / np.sqrt(np.pi)


def free_channel(time_s, t1_s, t2_s):
    # Rates apply only to idle time. The ground-state thermal population is one.
    if not (0 < t2_s <= 2 * t1_s):
        raise ValueError("Require 0 < T2 <= 2*T1")
    if time_s < 0:
        raise ValueError("Free evolution time must be nonnegative")
    if time_s == 0:
        return None
    return SuperOp(thermal_relaxation_error(t1_s, t2_s, time_s)).to_instruction()


def trajectory_circuit(protocol, time_s, detuning, phase, channel):
    """Conditional circuit for a single fixed angular detuning. Time in seconds."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown protocol {protocol}")
    circuit = QuantumCircuit(1)
    if protocol == "t1":
        circuit.x(0)
    else:
        circuit.h(0)
    segments = 2 if protocol == "echo" else 1
    for index in range(segments):
        dt = time_s / segments
        circuit.rz(detuning * dt, 0)
        if channel is not None:
            circuit.append(channel, [0])
        if protocol == "echo" and index == 0:
            circuit.x(0)
    if protocol == "ramsey":
        circuit.rz(phase, 0)
    if protocol != "t1":
        circuit.h(0)
    circuit.save_density_matrix()
    return circuit


def ensemble_states(backend, protocol, times, model, nodes):
    """Run the conditional circuits and average their final states before sampling."""
    delta = model["delta_rad_per_s"]
    sigma = model["sigma_delta_rad_per_s"] if protocol != "t1" else 0.0
    offsets, weights = detunings(delta, sigma, nodes)
    states = []
    for t in times:
        phase = 2 * np.pi * model["reference_hz"] * t if protocol == "ramsey" else 0.
        dt = t / 2 if protocol == "echo" else t
        channel = free_channel(dt, model["t1_s"], model["t2_homogeneous_s"])
        circuits = [trajectory_circuit(protocol, t, d, phase, channel) for d in offsets]
        result = backend.run(circuits, shots=1).result()
        if not result.success:
            raise RuntimeError(result.status)
        matrices = np.asarray([np.asarray(result.data(i)["density_matrix"])
                               for i in range(len(circuits))])
        states.append(np.einsum("i,ijk->jk", weights, matrices))
    return states


def numerical_prediction(protocol, times, model, nodes):
    """Integrate Bloch for independent cross-checks, including the echo jump."""
    delta = model["delta_rad_per_s"]
    gamma1 = 1 / model["t1_s"]
    gamma2 = 1 / model["t2_homogeneous_s"]
    if protocol == "t1":
        r = bloch_numeric(times, (0, 0, -1), gamma1, gamma2, delta)
        return (1 - r[:, 2]) / 2
    if protocol == "echo":
        # Constant detuning cancels algebraically. Test that cancellation for
        # a nonzero member of the ensemble while Aer averages over all nodes.
        r = echo_numeric(times, (1, 0, 0), gamma1, gamma2, delta + model["sigma_delta_rad_per_s"])
        return (1 + r[:, 0]) / 2
    offsets, weights = detunings(delta, model["sigma_delta_rad_per_s"], nodes)
    phase = 2 * np.pi * model["reference_hz"] * times
    p = np.zeros(len(times))
    for d, weight in zip(offsets, weights):
        r = bloch_numeric(times, (1, 0, 0), gamma1, gamma2, d)
        p += weight * (1 + r[:, 0] * np.cos(phase) - r[:, 1] * np.sin(phase)) / 2
    return p


def simulate_run(config_path, out):
    config_path, out = Path(config_path), Path(out)
    config = json.loads(config_path.read_text())
    model, sampling = config["model"], config["sampling"]
    nodes, shots = sampling["gauss_hermite_nodes"], sampling["shots_per_point"]
    times = np.linspace(0, sampling["duration_max_s"], sampling["points"])
    if not (len(times) >= 2 and times[-1] > 0 and shots > 0 and nodes > 0 and
            model["sigma_delta_rad_per_s"] >= 0):
        raise ValueError("Invalid simulation grid, shots, quadrature order or dispersion")
    backend = AerSimulator(method="density_matrix", max_parallel_threads=1)
    config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
    run_id = f"aer-{config_hash[:12]}"
    rows, predictions, readouts = [], [], []
    for protocol in PROTOCOLS:
        states = ensemble_states(backend, protocol, times, model, nodes)
        numeric = numerical_prediction(protocol, times, model, nodes)
        analytic = protocol_probability(protocol, times, **model)
        for i, (t, state) in enumerate(zip(times, states)):
            circuit = QuantumCircuit(QuantumRegister(1, "q"), ClassicalRegister(1, "meas"))
            circuit.set_density_matrix(state)
            circuit.measure(0, 0)
            readouts.append(circuit)
            index = len(readouts) - 1
            target = int(protocol == "t1")
            circuit_id = f"{protocol}-{i:03d}"
            rows.append(dict(
                schema_version=1, source="aer", run_id=run_id, circuit_id=circuit_id,
                protocol=protocol, requested_delay_s=t, actual_free_evolution_s=t,
                analysis_phase_rad=2*np.pi*model["reference_hz"]*t if protocol == "ramsey" else 0,
                observable=f"p{target}", shots_requested=shots, backend_name=None, job_id=None,
                physical_qubit=None, requested_index=i, submission_index=index, original_index=index,
                delay_segments_dt=None, backend_dt_s=None, calibration_timestamp=None,
                submitted_at=None, executed_at=None, git_commit=None, config_hash=config_hash))
            predictions.append(dict(protocol=protocol, circuit_id=circuit_id, time_s=t,
                                    source="analytic", p_analytic=analytic[i],
                                    p_ivp=numeric[i], p_aer=float(state[target, target].real)))
    result = backend.run(readouts, shots=shots, seed_simulator=config["seed"]).result()
    if not result.success:
        raise RuntimeError(result.status)
    counts = {}
    for i, row in enumerate(rows):
        raw = result.get_counts(i)
        counts[row["circuit_id"]] = raw
        n0, n1 = raw.get("0", 0), raw.get("1", 0)
        row.update(counts_0=n0, counts_1=n1, shots_returned=n0+n1,
                   success_count=n1 if row["protocol"] == "t1" else n0)
    out.mkdir(exist_ok=True, parents=True)
    obs, pred = pd.DataFrame(rows), pd.DataFrame(predictions)
    obs.to_csv(out / "observations.csv", index=False)
    obs[["circuit_id", "submission_index", "original_index", "protocol", "actual_free_evolution_s"]].to_csv(
        out / "circuit_map.csv", index=False)
    pred.to_csv(out / "predictions.csv", index=False)
    (out / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    (out / "run_config.resolved.json").write_text(json.dumps(config, indent=2) + "\n")
    # QPY stores actual sampled readout circuits. The conditional propagation
    # is deterministic and reconstructed from the source and resolved inputs.
    with (out / "circuits.qpy").open("wb") as stream:
        qpy.dump(readouts, stream)
    manifest = dict(run_id=run_id, source="aer", utc=datetime.now(timezone.utc).isoformat(),
                    config_hash=config_hash, simulator="AerSimulator(method=density_matrix)",
                    mixture="normal detuning, Gauss-Hermite, fixed within each trajectory",
                    qpy_contents="readout from ensemble-averaged premeasurement density matrices",
                    phase_reference="Rz(+2*pi*reference_hz*t)", shots_per_point=shots,
                    readout_assumption="ideal preparation, gates and measurement", job_id=None)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    versions = [platform.python_version(), platform.platform()]
    versions += [f"{pkg}=={version(pkg)}" for pkg in
                 ["qiskit", "qiskit-aer", "numpy", "scipy", "pandas", "matplotlib"]]
    (out / "versions.txt").write_text("\n".join(versions) + "\n")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/simulation.json", type=Path)
    parser.add_argument("--out", default="data/synthetic/reference", type=Path)
    args = parser.parse_args()
    print(simulate_run(args.config, args.out))


if __name__ == "__main__":
    main()
