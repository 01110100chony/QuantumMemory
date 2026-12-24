# Quantum Memory Benchmark

How long can a superconducting qubit preserve its energy and quantum coherence? This project uses the Bloch equations to model qubit dynamics and compares analytical solutions, numerical integration, and quantum circuit simulations with Qiskit Aer.

The project was developed for an Ordinary Differential Equations course at UTFPR. The accompanying report also explores applications of differential equations in chemical engineering, including diffusion and reaction in a porous layer. [Report sources](paper/)

## Results

A total of 187,392 measurement shots were collected in simulation. The fitted time constants closely matched the theoretical predictions:

| Protocol | Predicted (µs) | Fitted (µs) |
| --- | ---: | ---: |
| T1 relaxation | 200.00 | 200.73 |
| Ramsey | 77.98 | 76.93 |
| Hahn echo | 150.00 | 150.01 |

Hahn echo maintained the signal contrast for longer by compensating for the slow frequency fluctuations introduced in the simulation.

## Getting started

Python 3.12 is required. On Linux or macOS, run the following commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pytest -q
python -m qmb simulate --config configs/simulation.json --out runs/local
python -m qmb analyze --input runs/local --out runs/analysis
```

On Windows PowerShell, create the environment with `py -3.12 -m venv .venv` and use `.\.venv\Scripts\python.exe` to install dependencies and run the same Python commands.

To reproduce the porous-layer diffusion-reaction profile:

```bash
python -m qmb part3 --out runs/porous-layer
```

## Hardware experiments

The IBM Quantum pilot was tested using a simulated backend. Physical hardware data collection remains pending. The simulation results above should not be interpreted as measurements from a real quantum processor.

## Project structure

- `src/qmb/`: physical models, simulation, and analysis routines.
- `configs/`: experiment configurations.
- `experiments/`: experiment-related files.
- `tests/`: automated tests.
- `paper/`: academic report sources.
- `docs/`: supporting documentation.
