"""Command-line entry points. IBM access is opt-in."""
import argparse
from importlib import metadata
from pathlib import Path
import platform
import shutil


def parser():
    root = argparse.ArgumentParser(prog="qmb", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="show versions or inspect authorized Open Plan backends")
    options = doctor.add_mutually_exclusive_group(required=True)
    options.add_argument("--offline", action="store_true")
    options.add_argument("--ibm", action="store_true")
    sim = commands.add_parser("simulate", help="simulate T1, Ramsey and Hahn echo with Aer")
    sim.add_argument("--config", type=Path, default=Path("configs/simulation.json"))
    sim.add_argument("--out", type=Path, required=True)
    analysis = commands.add_parser("analyze", help="fit counts and generate curves and residuals")
    analysis.add_argument("--input", type=Path, required=True)
    analysis.add_argument("--out", type=Path, required=True)
    figures = commands.add_parser("figures", help="copy vector qubit figures for inclusion in the report")
    figures.add_argument("--input", type=Path, required=True)
    figures.add_argument("--out", type=Path, required=True)
    porous = commands.add_parser("part3", help="solve the porous-layer boundary value problem")
    porous.add_argument("--alpha", type=float, default=0.5)
    porous.add_argument("--phi", type=float, default=1.0)
    porous.add_argument("--degree", type=int, default=4)
    porous.add_argument("--out", type=Path, required=True)
    porous.add_argument("--paper-figures", type=Path)
    plan = commands.add_parser("plan-ibm", help="prepare ISA circuits for the selected IBM instance")
    plan.add_argument("--config", type=Path, default=Path("configs/hardware.yaml"))
    plan.add_argument("--stage", choices=("pilot", "main"), required=True)
    plan.add_argument("--out", type=Path, required=True)
    plan.add_argument("--backend")
    plan.add_argument("--qubit", type=int)
    plan.add_argument("--pilot", type=Path)
    submit = commands.add_parser("submit-ibm", help="submit a prepared job to the selected free instance")
    submit.add_argument("--plan", type=Path, required=True)
    submit.add_argument("--confirm-submit", action="store_true", required=True)
    fetch = commands.add_parser("fetch-ibm", help="retrieve a saved job by ID")
    fetch.add_argument("--run", type=Path, required=True)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "doctor" and args.offline:
        import numpy, scipy, sympy, matplotlib, pandas, yaml
        import qiskit, qiskit_aer, qiskit_ibm_runtime
        print("Python", platform.python_version(), platform.system(), platform.machine())
        for package in ("numpy", "scipy", "sympy", "matplotlib", "pandas", "PyYAML",
                        "qiskit", "qiskit-aer", "qiskit-ibm-runtime", "pytest"):
            print(package, metadata.version(package))
    elif args.command == "simulate":
        from .simulation import simulate_run
        simulate_run(args.config, args.out)
    elif args.command == "analyze":
        from .analysis import analyze_run
        analyze_run(args.input, args.out)
    elif args.command == "figures":
        paths = [args.input / name for name in ("qubit_curves.pdf", "qubit_residuals.pdf")]
        for path in paths:
            if not path.is_file():
                raise SystemExit(f"Missing figure: {path}. Run analyze first.")
        args.out.mkdir(parents=True, exist_ok=True)
        for path in paths:
            if path.resolve() != (args.out / path.name).resolve():
                shutil.copyfile(path, args.out / path.name)
    elif args.command == "part3":
        from .porous import generate
        generate(args.alpha, args.phi, args.degree, args.out, args.paper_figures)
    else:
        from .hardware import main as hardware_main
        if args.command == "doctor":
            return hardware_main(["list"])
        if args.command == "plan-ibm":
            options = ["plan", "--stage", args.stage, "--out", str(args.out), "--config", str(args.config)]
            for name in ("backend", "qubit", "pilot"):
                if getattr(args, name) is not None:
                    options.extend(["--" + name, str(getattr(args, name))])
            return hardware_main(options)
        if args.command == "submit-ibm":
            return hardware_main(["submit", "--run", str(args.plan), "--confirm-submit"])
        return hardware_main(["fetch", "--run", str(args.run)])
