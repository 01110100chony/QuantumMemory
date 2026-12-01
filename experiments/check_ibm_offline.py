"""Exercise the six pilot circuits with the IBM client-side primitive on a small local fake backend."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from qiskit import qpy
from qiskit_ibm_runtime.executor_sampler import Sampler
from qiskit_ibm_runtime.fake_provider import FakeManilaV2

from qmb.hardware import plan, returned_counts


def main():
    config = Path(__file__).resolve().parents[1] / "configs" / "hardware.yaml"
    backend = FakeManilaV2()
    with TemporaryDirectory() as temp:
        run = Path(temp) / "offline"
        manifest = plan(backend, "offline-fixture", "pilot", config, run)
        with (run / "circuits.qpy").open("rb") as f:
            circuits = qpy.load(f)
        with (run / "circuit_map.csv").open() as f:
            rows = list(csv.DictReader(f))
        shots = manifest["shots_requested"]
        sampler = Sampler(mode=backend, options=manifest["options"])
        result = sampler.run(circuits, shots=shots).result()
        counts = returned_counts(result, rows)
        if any(sum(item["counts"].values()) != shots for item in counts):
            raise ValueError("Missing local shots.")
        print(f"Offline interface check: {len(counts)} PUBs × {shots} shots on {backend.name}.")
        print("Temporary fixture discarded. No IBM account, cloud job or QPU measurement.")


if __name__ == "__main__":
    main()
