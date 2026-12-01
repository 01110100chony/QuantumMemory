"""Power-series approximation and independent IVP check for a porous slab."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial
from scipy.integrate import solve_ivp


def _check_parameters(alpha, phi):
    if not (np.isfinite(alpha) and np.isfinite(phi) and alpha >= 0 and phi >= 0):
        raise ValueError("alpha and phi must be finite and nonnegative")


def power_series_coefficients(alpha, phi, degree):
    """Return coefficients for central value one and zero central derivative."""
    _check_parameters(alpha, phi)
    if not isinstance(degree, (int, np.integer)) or degree < 0:
        raise ValueError("degree must be a nonnegative integer")
    coefficients = np.zeros(degree + 1)
    coefficients[0] = 1.0
    for k in range(degree - 1):
        numerator = phi**2 * coefficients[k] - alpha * (k + 1)**2 * coefficients[k + 1]
        coefficients[k + 2] = numerator / ((k + 1) * (k + 2))
    return coefficients


def surface_normalized_polynomial(alpha, phi, degree):
    """Apply the surface condition to the finite partial sum at xi=1."""
    polynomial = Polynomial(power_series_coefficients(alpha, phi, degree))
    surface = polynomial(1.0)
    if not np.isfinite(surface) or abs(surface) <= 1e-14 * np.linalg.norm(polynomial.coef, 1):
        raise ValueError("the truncated series cannot be reliably normalized at the surface")
    return polynomial / surface


def reference_profile(alpha, phi, xi):
    """Return u and du/dxi at xi using an independently integrated flux balance."""
    _check_parameters(alpha, phi)
    xi = np.asarray(xi, dtype=float)
    if not np.all(np.isfinite(xi) & (xi >= 0) & (xi <= 1)):
        raise ValueError("xi must be in [0, 1]")

    # Positive outward-increasing concentration gradient; J here equals
    # (1+alpha*xi) du/dxi and is the negative of the scaled diffusive flux.
    def rhs(position, state):
        value, flux_variable = state
        return (flux_variable / (1 + alpha * position), phi**2 * value)

    ivp = solve_ivp(rhs, (0.0, 1.0), (1.0, 0.0), method="DOP853",
                    dense_output=True, rtol=1e-11, atol=1e-13)
    if not ivp.success:
        raise RuntimeError(ivp.message)
    value, flux_variable = ivp.sol(xi)
    surface = ivp.y[0, -1]
    return value / surface, flux_variable / ((1 + alpha * xi) * surface)


def _plot_axes(ax, title):
    ax.set_title(title, loc="left", fontsize=11, fontweight="semibold", pad=9)
    ax.set_xlim(0, 1)
    ax.set_xlabel(r"Posição $\xi=x/L$ (adimensional)")
    ax.set_ylabel(r"Concentração $u=C/C_s$ (adimensional)")
    ax.grid(True, linewidth=0.5, color="#d5dcdf")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left")


def _save_figure(figure, name, out, paper_figures):
    from matplotlib import pyplot as plt
    figure.savefig(out / (name + ".pdf"), bbox_inches="tight")
    figure.savefig(out / (name + ".png"), dpi=300, bbox_inches="tight")
    plt.close(figure)
    if paper_figures is not None and paper_figures.resolve() != out.resolve():
        shutil.copyfile(out / (name + ".pdf"), paper_figures / (name + ".pdf"))


def generate(alpha=0.5, phi=1.0, degree=4, out=Path("results/part3"), paper_figures=None):
    """Generate source data, two figures and a summary for the specified base case."""
    from matplotlib import pyplot as plt
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if paper_figures is not None:
        paper_figures = Path(paper_figures)
        paper_figures.mkdir(parents=True, exist_ok=True)
    xi = np.linspace(0, 1, 201)
    polynomial = surface_normalized_polynomial(alpha, phi, degree)
    reference, derivative = reference_profile(alpha, phi, xi)
    estimate = polynomial(xi)
    residual = (1 + alpha * xi) * polynomial.deriv(2)(xi) + alpha * polynomial.deriv()(xi) - phi**2 * estimate
    with (out / "profile.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["xi", "partial_sum_normalized", "ivp_reference", "ivp_du_dxi", "partial_sum_ode_residual"])
        writer.writerows(zip(xi, estimate, reference, derivative, residual))
    summary = {
        "alpha": float(alpha), "phi": float(phi), "degree": degree,
        "center_polynomial": float(estimate[0]), "center_reference": float(reference[0]),
        "relative_center_difference": float(abs(estimate[0] / reference[0] - 1)),
        "max_abs_difference_on_201_points": float(np.max(abs(estimate - reference))),
        "ivp_method": "DOP853 flux formulation, shooting by linear normalization",
        "ivp_rtol": 1e-11, "ivp_atol": 1e-13,
        "normalized_coefficients": polynomial.coef.tolist(),
    }

    colors = ("#143e62", "#be581f", "#007b72")
    styles = ("-", "--", "-.")
    with plt.rc_context({"font.size": 9, "pdf.fonttype": 42, "axes.axisbelow": True}):
        fig, ax = plt.subplots(figsize=(6.2, 2.85), layout="constrained")
        ax.plot(xi, reference, color=colors[0], linewidth=2, label="Referência numérica (DOP853)")
        ax.plot(xi, estimate, color=colors[1], linewidth=2, linestyle="--", label=f"Soma parcial de grau {degree}")
        _plot_axes(ax, rf"Perfil na camada porosa  ($\alpha={alpha:g},\ \phi={phi:g}$)")
        _save_figure(fig, "porous_profile", out, paper_figures)

        fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.15), sharey=True, layout="constrained")
        with (out / "sensitivity.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["varied_parameter", "alpha", "phi", "xi", "ivp_reference"])
            cases = [
                ("phi", [(alpha, value) for value in (0.5, 1, 2)], rf"Efeito de $\phi$ ($\alpha={alpha:g}$)"),
                ("alpha", [(value, phi) for value in (0.25, 0.5, 0.75)], rf"Efeito de $\alpha$ ($\phi={phi:g}$)"),
            ]
            for ax, (parameter, pairs, title) in zip(axes, cases):
                for (a, p), color, style in zip(pairs, colors, styles):
                    values, _ = reference_profile(a, p, xi)
                    value = p if parameter == "phi" else a
                    ax.plot(xi, values, color=color, linestyle=style, linewidth=2, label=rf"$\{parameter}={value:g}$")
                    writer.writerows((parameter, a, p, x, u) for x, u in zip(xi, values))
                _plot_axes(ax, title)
            axes[1].set_ylabel("")
        _save_figure(fig, "porous_sensitivity", out, paper_figures)

    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--phi", type=float, default=1.0)
    parser.add_argument("--degree", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("results/part3"))
    parser.add_argument("--paper-figures", type=Path)
    print(json.dumps(generate(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
