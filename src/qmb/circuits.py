"""One-qubit hardware circuits. All public times are in seconds."""
from __future__ import annotations

import math

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister


def quantized_segments(protocol, seconds, dt, constraints):
    if protocol not in {"t1", "ramsey", "echo"}:
        raise ValueError(f"Unknown protocol {protocol}")
    if not math.isfinite(seconds) or seconds < 0 or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Time must be finite and nonnegative; dt must be positive.")
    parts = 2 if protocol == "echo" else 1
    grid = math.lcm(constraints.granularity, constraints.pulse_alignment, constraints.acquire_alignment)
    blocks = round(seconds / (parts * dt * grid))
    if seconds > 0:
        blocks = max(1, math.ceil(constraints.min_length / grid), blocks)
    return [int(blocks * grid)] * parts


def build_circuit(protocol, segments, phase, circuit_id):
    q = QuantumRegister(1, "q")
    meas = ClassicalRegister(1, "meas")
    qc = QuantumCircuit(q, meas, name=circuit_id)
    qc.metadata = {"circuit_id": circuit_id}
    if protocol == "t1":
        qc.x(0)
    else:
        qc.h(0)
    if segments[0]:
        qc.delay(segments[0], 0, unit="dt")
    if protocol == "ramsey":
        qc.rz(phase, 0)
    if protocol == "echo":
        qc.x(0)
        if segments[1]:
            qc.delay(segments[1], 0, unit="dt")
    if protocol != "t1":
        qc.h(0)
    qc.measure(0, 0)
    return qc


def verify_isa(circuit, qubit, protocol, segments):
    if circuit.layout.final_index_layout() != [qubit]:
        raise ValueError("Physical layout changed.")
    delays, active_ops = [], []
    for instruction in circuit.data:
        name = instruction.operation.name
        if name == "barrier":
            continue
        if [circuit.find_bit(q).index for q in instruction.qubits] != [qubit]:
            raise ValueError("Unexpected active physical qubit.")
        if name == "delay":
            if instruction.operation.unit != "dt":
                raise ValueError("Unexpected delay unit.")
            delays.append(int(instruction.operation.duration))
        if name == "measure":
            if len(circuit.cregs) != 1 or circuit.cregs[0].name != "meas" or instruction.clbits != (circuit.cregs[0][0],):
                raise ValueError("Unexpected readout mapping.")
        active_ops.append(name)
    if delays != [n for n in segments if n] or active_ops.count("measure") != 1 or active_ops[-1] != "measure":
        raise ValueError("Unexpected delays or measurement in ISA circuit.")
    if protocol == "echo" and segments[0]:
        start, stop = [i for i, op in enumerate(active_ops) if op == "delay"]
        if active_ops[start + 1:stop] != ["x"]:
            raise ValueError("Echo inversion was not preserved.")
