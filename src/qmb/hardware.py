"""Plan IBM Quantum experiments, submit once to Open Plan, and recover by job ID."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from getpass import getpass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml
from qiskit import qpy
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_ibm_runtime.executor_sampler import Sampler

from .circuits import build_circuit, quantized_segments, verify_isa


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def atomic(path, content):
    """A reader sees the previous complete file or the new complete file."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
        temp = Path(f.name)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, value):
    atomic(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def write_rows(path, rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, buf.getvalue().encode())


def credentials():
    crn = os.environ.get("IBM_QUANTUM_CRN", "").strip()
    if not crn.startswith("crn:"):
        raise ValueError("Set IBM_QUANTUM_CRN to the Open Plan instance CRN first.")
    token = os.environ.get("IBM_QUANTUM_API_KEY") or getpass("IBM Cloud API key (hidden): ")
    service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token, instance=crn)
    verify_open(service, crn)
    return service, crn


def verify_open(service, crn):
    plans = [str(x["plan"]).lower() for x in service.instances() if x.get("crn") == crn]
    if plans != ["open"]:
        raise ValueError("Exactly one verified Open Plan instance with the selected CRN is required.")


def available(service, crn, name=None):
    backends = service.backends(name=name, instance=crn, operational=True, simulator=False, include_mocks=False)
    if not backends:
        raise ValueError("No operational physical backend matches this Open Plan instance and name.")
    if service.active_instance() != crn:
        raise ValueError("Runtime active instance does not match the selected CRN.")
    return sorted(backends, key=lambda b: (b.status().pending_jobs, b.name))


def select_qubit(backend, index=None):
    props = backend.properties()
    if props is None:
        raise ValueError("The backend did not provide a calibration.")
    candidates = []
    if index is not None and not (0 <= index < backend.num_qubits):
        raise ValueError("Qubit index outside the backend.")
    indices = range(backend.num_qubits) if index is None else [index]
    for q in indices:
        if not props.is_qubit_operational(q):
            continue
        p = props.qubit_property(q)
        if not all(k in p for k in ("T1", "T2", "readout_error")):
            continue
        t1, t2, err = (float(p[k][0]) for k in ("T1", "T2", "readout_error"))
        if not (math.isfinite(t1) and math.isfinite(t2) and t1 > 0 and t2 > 0 and 0 <= err <= 1):
            continue
        if any(not backend.target.instruction_supported(operation_name=op, qargs=(q,))
               for op in ("x", "sx", "rz", "delay", "measure")):
            continue
        candidates.append((err, -min(t1, t2), q))
    if not candidates:
        raise ValueError("No operational qubit with the required gates and calibration fields.")
    _, _, q = min(candidates)
    d = props.qubit_property(q)
    fields = {"T1": "s", "T2": "s", "readout_error": "1", "frequency": "Hz", "readout_length": "s"}
    cal = {k: {"value": float(d[k][0]), "unit": unit, "updated": d[k][1].isoformat()}
           for k, unit in fields.items() if k in d}
    snapshot = props.last_update_date.isoformat() if props.last_update_date else None
    return q, cal, snapshot


def build_plan(backend, qubit, cal, cfg, stage):
    stage_cfg = cfg[stage]
    dt = backend.dt
    constraints = backend.target.timing_constraints()
    base_times = {"t1": cal["T1"]["value"], "ramsey": cal["T2"]["value"], "echo": cal["T2"]["value"]}
    fref = cfg["ramsey_cycles"] / (base_times["ramsey"] * cfg["main"]["max_calibration_multiples"]["ramsey"])
    logical, rows = [], []
    for protocol, base in base_times.items():
        n = stage_cfg["points"][protocol]
        span = base * stage_cfg["max_calibration_multiples"][protocol]
        if n < 2 or span <= 0 or cfg["ramsey_cycles"] <= 0 or stage_cfg["shots"] < 1:
            raise ValueError("A protocol requires positive span, shots and at least two points.")
        if protocol == "ramsey" and stage == "main" and fref * span / (n - 1) >= 0.5:
            raise ValueError("Reference fringes exceed the main grid's Nyquist limit.")
        previous = -1
        for j, requested in enumerate(np.linspace(0.0, span, n)):
            seg = quantized_segments(protocol, float(requested), dt, constraints)
            effective = sum(seg) * dt
            if effective <= previous:
                raise ValueError("Duplicate effective delays; increase span or reduce point count.")
            previous = effective
            phase = 2 * math.pi * fref * effective if protocol == "ramsey" else 0.0
            cid = f"{protocol}-{j:03d}"
            logical.append(build_circuit(protocol, seg, phase, cid))
            rows.append(dict(circuit_id=cid, protocol=protocol, original_index=len(rows),
                             requested_delay_s=float(requested), actual_free_evolution_s=effective,
                             delay_segments_dt=json.dumps(seg), backend_dt_s=dt, analysis_phase_rad=phase))
    pm = generate_preset_pass_manager(optimization_level=0, backend=backend, initial_layout=[qubit],
                                      seed_transpiler=cfg["transpiler_seed"])
    order = list(range(len(rows)))
    random.Random(cfg["order_seed"]).shuffle(order)
    rows = [rows[i] for i in order]
    logical = [logical[i] for i in order]
    isa = pm.run(logical, num_processes=1)
    for i, (circuit, row) in enumerate(zip(isa, rows, strict=True)):
        verify_isa(circuit, qubit, row["protocol"], json.loads(row["delay_segments_dt"]))
        row["submission_index"] = i
        row["estimated_circuit_duration_s"] = float(circuit.estimate_duration(backend.target, unit="s"))
    return logical, isa, rows, fref


def sampler_options(tag, limit):
    return {"max_execution_time": limit, "environment": {"job_tags": [tag]},
            "execution": {"init_qubits": True, "meas_type": "classified"},
            "twirling": {"enable_gates": False, "enable_measure": False},
            "dynamical_decoupling": {"enable": False}}


def git_commit():
    if not shutil.which("git"):
        return None
    p = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=Path(__file__).parent,
                       capture_output=True, text=True)
    if p.returncode or Path(p.stdout.strip()).resolve() != Path(__file__).resolve().parents[2]:
        return None
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=p.stdout.strip(), capture_output=True, text=True)
    return rev.stdout.strip() if rev.returncode == 0 else None


def plan(backend, crn, stage, config, out, qubit=None):
    cfg = yaml.safe_load(config.read_text())
    q, cal, snapshot = select_qubit(backend, qubit)
    logical, isa, rows, fref = build_plan(backend, q, cal, cfg, stage)
    out.mkdir(parents=True, exist_ok=False)
    run_id = f"qmb-{stage}-{uuid.uuid4().hex[:16]}"
    options = sampler_options(run_id, cfg["max_execution_time_s"])
    # Record parameters used and leave secret / private account identifiers outside the dataset.
    resolved = {**cfg, "stage": stage, "backend_name": backend.name, "physical_qubit": q,
                "backend_dt_s": backend.dt, "reference_hz": fref, "options": options}
    (out / "run_config.resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    for filename, circuits in (("logical.qpy", logical), ("circuits.qpy", isa)):
        with (out / filename).open("wb") as f:
            qpy.dump(circuits, f)
    write_rows(out / "circuit_map.csv", rows)
    packages = ["qiskit", "qiskit-ibm-runtime", "samplomatic", "qiskit-aer", "numpy", "scipy"]
    versions = [platform.platform(), sys.version] + [p + "==" + version(p) for p in packages]
    (out / "versions.txt").write_text("\n".join(versions) + "\n")
    hashes = {f: sha((out / f).read_bytes()) for f in ("run_config.resolved.yaml", "circuits.qpy", "logical.qpy", "circuit_map.csv")}
    xprop = backend.target["x"][(q,)]
    manifest = {"schema_version": 1, "run_id": run_id, "backend_name": backend.name, "physical_qubit": q,
                "stage": stage, "planned_at": now(), "calibration_timestamp": snapshot,
                "calibration": cal, "selection": "explicit" if qubit is not None else "lowest readout error, then largest min(T1,T2)",
                "dt_s": backend.dt, "timing_constraints_dt": vars(backend.target.timing_constraints()),
                "x_gate_duration_s": xprop.duration if xprop else None, "reference_hz": fref,
                "options": options, "shots_requested": cfg[stage]["shots"], "n_circuits": len(rows),
                "instance_hash": sha(crn.encode()), "hashes": hashes, "git_commit": git_commit(),
                "primitive": "qiskit_ibm_runtime.executor_sampler.Sampler"}
    write_json(out / "manifest.json", manifest)
    return manifest


def read_plan(run, crn):
    m = json.loads((run / "manifest.json").read_text())
    if m["instance_hash"] != sha(crn.encode()):
        raise ValueError("This plan belongs to a different IBM instance.")
    for filename, expected in m["hashes"].items():
        if sha((run / filename).read_bytes()) != expected:
            raise ValueError(f"Changed plan file: {filename}")
    return m


def summary(m):
    return (f"{m['stage']} | {m['backend_name']} | q={m['physical_qubit']} | "
            f"{m['n_circuits']} circuits × {m['shots_requested']} shots | "
            f"limit={m['options']['max_execution_time']} s | DD/twirling off")


def submit(service, crn, run, confirm):
    m = read_plan(run, crn)
    print(summary(m), flush=True)
    if not confirm:
        raise ValueError("Inspect this plan; use --confirm-submit to consume Open Plan quota.")
    backend = available(service, crn, m["backend_name"])[0]
    verify_open(service, crn)
    if not backend.properties().is_qubit_operational(m["physical_qubit"]) or backend.dt != m["dt_s"]:
        raise ValueError("Qubit status or backend dt changed. Prepare a fresh plan.")
    with (run / "circuits.qpy").open("rb") as f:
        circuits = qpy.load(f)
    sampler = Sampler(mode=backend, options=m["options"])
    path = run / "job_manifest.json"
    intent = {"run_id": m["run_id"], "submitted_at": now(), "job_id": None}
    # Exclusive create precludes a second submit, including after a lost HTTP response.
    with path.open("x") as f:
        json.dump(intent, f)
        f.flush()
        os.fsync(f.fileno())
    job = sampler.run(circuits, shots=m["shots_requested"])
    job_id = job.job_id()
    write_json(path, {**intent, "job_id": job_id})
    print(f"Job ID: {job_id}", flush=True)


def returned_counts(result, rows):
    if len(result) != len(rows):
        raise ValueError("Number of PUB results differs from the plan.")
    counts = []
    for pub, row in zip(result, rows, strict=True):
        # Registered sampler_v2 semantic role dispatches the Runtime decoder on job retrieval.
        if not hasattr(pub, "data") or not hasattr(pub.data, "meas"):
            raise ValueError("Expected decoded SamplerV2 PUB with meas. Check the locked Runtime version.")
        cid = pub.metadata.get("circuit_metadata", {}).get("circuit_id")
        if cid != row["circuit_id"]:
            raise ValueError("PUB metadata disagrees with submission map.")
        bits = pub.data.meas
        if bits.num_bits != 1 or bits.shape != ():
            raise ValueError("Expected one classical bit and no parameter sweep.")
        c = bits.get_counts()
        if not set(c) <= {"0", "1"} or sum(c.values()) != bits.num_shots or bits.num_shots <= 0:
            raise ValueError("Invalid one-bit counts.")
        counts.append({"circuit_id": row["circuit_id"], "counts": c})
    return counts


def fetch(service, crn, run):
    m = read_plan(run, crn)
    path = run / "job_manifest.json"
    receipt = json.loads(path.read_text())
    if not receipt["job_id"]:
        jobs = service.jobs(instance=crn, backend_name=m["backend_name"], job_tags=[m["run_id"]], limit=2)
        if len(jobs) != 1:
            raise ValueError("No unique job with this run tag. Inspect Workloads before any further submission.")
        receipt["job_id"] = jobs[0].job_id()
        write_json(path, receipt)
    job = service.job(receipt["job_id"])
    if service.active_instance() != crn or job.backend().name != m["backend_name"] or m["run_id"] not in job.tags:
        raise ValueError("Job instance, tag or backend differs from the recorded plan.")
    result = job.result()
    with (run / "circuit_map.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    raw = {"source": "ibm_qpu", "job_id": receipt["job_id"], "register": "meas",
           "counts": returned_counts(result, rows)}
    counts_path = run / "counts.json"
    if counts_path.exists():
        if json.loads(counts_path.read_text()) != raw:
            raise ValueError("Refusing to replace a different raw counts file.")
    else:
        write_json(counts_path, raw)
    # Use the per-item first actual QPU chunk when the service exposes timing.
    timing = getattr(result.metadata.get("executor"), "chunk_timing", None) or []
    starts = {}
    for span in timing:
        for part in span.parts:
            stamp = span.start.isoformat()
            starts[part.idx_item] = min(stamp, starts.get(part.idx_item, stamp))
    for i, (row, item) in enumerate(zip(rows, raw["counts"], strict=True)):
        c = item["counts"]
        observable = "p1" if row["protocol"] == "t1" else "p0"
        row.update(schema_version=1, run_id=m["run_id"], source="ibm_qpu", backend_name=m["backend_name"],
                   physical_qubit=m["physical_qubit"], job_id=receipt["job_id"],
                   counts_0=c.get("0", 0), counts_1=c.get("1", 0), shots_returned=sum(c.values()),
                   shots_requested=m["shots_requested"], observable=observable, success_count=c.get(observable[1], 0),
                   calibration_timestamp=m["calibration_timestamp"], submitted_at=receipt["submitted_at"],
                   executed_at=starts.get(i), git_commit=m["git_commit"], config_hash=m["hashes"]["run_config.resolved.yaml"])
    write_rows(run / "observations.csv", rows)
    print(f"Recovered {len(rows)} PUBs from {receipt['job_id']}.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="List operational physical backends on the selected Open Plan instance.")
    prepare = sub.add_parser("plan", help="Read calibration and compile; consumes no QPU shots.")
    prepare.add_argument("--config", type=Path, default=Path("configs/hardware.yaml"))
    prepare.add_argument("--stage", choices=["pilot", "main"], required=True)
    prepare.add_argument("--out", required=True, type=Path)
    prepare.add_argument("--backend")
    prepare.add_argument("--qubit", type=int)
    prepare.add_argument("--pilot", type=Path, help="Use the same backend and qubit as this pilot.")
    send = sub.add_parser("submit", help="Submit a previously compiled plan to an Open Plan QPU.")
    send.add_argument("--run", required=True, type=Path)
    send.add_argument("--confirm-submit", action="store_true")
    get = sub.add_parser("fetch", help="Recover the recorded job, waiting for completion if necessary.")
    get.add_argument("--run", required=True, type=Path)
    args = p.parse_args(argv)
    service, crn = credentials()
    if args.cmd == "list":
        for b in available(service, crn):
            print(f"{b.name}: {b.num_qubits} qubits, pending jobs={b.status().pending_jobs}")
    elif args.cmd == "plan":
        name, qubit = args.backend, args.qubit
        if args.pilot:
            before = read_plan(args.pilot, crn)
            if before["stage"] != "pilot" or name not in (None, before["backend_name"]) or qubit not in (None, before["physical_qubit"]):
                raise ValueError("Conflicting pilot, backend or qubit selection.")
            name, qubit = before["backend_name"], before["physical_qubit"]
        b = available(service, crn, name)[0]
        m = plan(b, crn, args.stage, args.config, args.out, qubit)
        print(summary(m))
    elif args.cmd == "submit":
        submit(service, crn, args.run, args.confirm_submit)
    elif args.cmd == "fetch":
        fetch(service, crn, args.run)


if __name__ == "__main__":
    main()
