"""Binomial fits to one locally simulated or hardware run, using its actual free delays."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import xlogy

PROTOCOLS = ("t1", "ramsey", "echo")
NAMES = {"t1": "Relaxação", "ramsey": "Ramsey", "echo": "Hahn Echo"}
COLORS = {"t1": "#195e7b", "ramsey": "#96521b", "echo": "#26745c"}
Z95 = 1.959963984540054


def wilson(k, n):
    """Pointwise 95% Wilson intervals, valid even for 0 or n successes."""
    k, n = np.asarray(k), np.asarray(n)
    if np.any(n <= 0) or np.any((k < 0) | (k > n)):
        raise ValueError("Require 0 <= successes <= positive shots")
    p = k / n
    center = (p + Z95**2 / (2*n)) / (1 + Z95**2/n)
    half = Z95 * np.sqrt(p*(1-p)/n + Z95**2/(4*n*n)) / (1 + Z95**2/n)
    return np.maximum(0., center-half), np.minimum(1., center+half)


def validate_observations(frame):
    required = {"protocol", "actual_free_evolution_s", "analysis_phase_rad", "counts_0",
                "counts_1", "success_count", "shots_returned", "observable", "source", "circuit_id"}
    if missing := required - set(frame.columns):
        raise ValueError(f"Missing columns {sorted(missing)}")
    if frame.empty or frame.circuit_id.duplicated().any():
        raise ValueError("Expected at least one row and unique circuit IDs")
    if (not frame.protocol.isin(PROTOCOLS).all() or frame.source.nunique(dropna=False) != 1 or
            frame.source.iloc[0] not in {"synthetic", "aer", "ibm_qpu"}):
        raise ValueError("Unrecognized protocol or invalid/mixed data sources")
    if "run_id" in frame and frame.run_id.nunique(dropna=False) != 1:
        raise ValueError("Analyze one run at a time")
    if frame.source.iloc[0] == "ibm_qpu":
        for field in ("backend_name", "physical_qubit", "job_id"):
            if field not in frame or frame[field].isna().any():
                raise ValueError(f"Missing IBM provenance: {field}")
        if any(frame[c].nunique() != 1 for c in ("backend_name", "physical_qubit")):
            raise ValueError("Analyze one backend and physical qubit at a time")
    for field in ("counts_0", "counts_1", "success_count", "shots_returned"):
        col = frame[field]
        if not (np.isfinite(col) & (col >= 0) & (col == np.floor(col))).all():
            raise ValueError(f"Invalid integer counts in {field}")
    if ((frame.shots_returned == 0) |
            (frame.counts_0 + frame.counts_1 != frame.shots_returned)).any():
        raise ValueError("Invalid shot totals")
    t1 = frame.protocol == "t1"
    if not np.array_equal(frame.observable, np.where(t1, "p1", "p0")) or not np.array_equal(
            frame.success_count, np.where(t1, frame.counts_1, frame.counts_0)):
        raise ValueError("Protocol, observable and success count must agree")
    if not np.isfinite(frame.actual_free_evolution_s).all() or (frame.actual_free_evolution_s < 0).any():
        raise ValueError("Invalid actual free time in seconds")
    if not np.isfinite(frame.loc[frame.protocol == "ramsey", "analysis_phase_rad"]).all():
        raise ValueError("Each Ramsey observation needs its programmed phase in radians")
    if {"backend_dt_s", "delay_segments_dt"} <= set(frame) and frame.source.iloc[0] == "ibm_qpu":
        for row in frame.itertuples():
            reconstructed = sum(json.loads(row.delay_segments_dt)) * row.backend_dt_s
            if not np.isclose(reconstructed, row.actual_free_evolution_s, rtol=1e-9, atol=1e-16):
                raise ValueError("Delay segments and actual_free_evolution_s disagree (expected seconds)")


def signed_deviance(k, n, probability):
    """Signed binomial deviance residual. The epsilon handles log(0) at machine precision."""
    p = np.asarray(probability)
    if np.min(p) < -1e-12 or np.max(p) > 1+1e-12:
        raise ValueError("Predicted probability outside [0,1]")
    tiny = np.finfo(float).eps
    p_log = np.clip(p, tiny, 1.-tiny)
    value = xlogy(k, k/(n*p_log)) + xlogy(n-k, (n-k)/(n*(1-p_log)))
    return np.sign(k/n - p) * np.sqrt(2*np.maximum(value, 0))


class DecayFit:
    """Time scaled by tmax so likelihood and curvature remain well conditioned."""
    def __init__(self, protocol, frame, calibrated, known_detuning_rad_s, mixed_envelope):
        self.protocol, self.calibrated = protocol, calibrated
        self.scale = frame.actual_free_evolution_s.max()
        self.known_detuning = known_detuning_rad_s
        self.mixed = protocol == "ramsey" and mixed_envelope
        self.names = ["decay_time_s"]
        self.lower, self.upper, self.initial = [0.001], [100.], [0.3]
        if self.mixed:
            self._add("linear_fraction", 0., 1., 0.5)
        if not calibrated:
            self._add("floor_probability", 0., 1., 0.02)
            self._add("contrast_fraction", 0., 1., 0.95)
            if protocol == "ramsey":
                # Positive total fringe branch, with a nominal Nyquist ceiling.
                # The opposite sign of the entire cosine is observationally equivalent.
                t = frame.actual_free_evolution_s.to_numpy()
                phase = frame.analysis_phase_rad.to_numpy()
                grid = np.unique(t)
                f_ref = np.polyfit(t, phase, 1)[0] / (2*np.pi)
                bandwidth = 0.5 / np.median(np.diff(grid))
                low, high = -f_ref*self.scale, (bandwidth-f_ref)*self.scale
                self._add("residual_frequency_hz", low, high, (low+high)/2)
                self._add("phase0_rad", -np.pi, np.pi, 0.)

    def _add(self, name, low, high, initial):
        self.names.append(name)
        self.lower.append(low)
        self.upper.append(high)
        self.initial.append(initial)

    def prob(self, x, time, phase):
        theta = dict(zip(self.names, x))
        u = time / self.scale
        ratio = u / x[0]
        w = theta.get("linear_fraction", 1.)
        env = np.exp(-w*ratio - (1-w)*ratio**2)
        if self.protocol == "t1":
            ideal = env
        else:
            arg = np.zeros_like(u)
            if self.protocol == "ramsey":
                arg = (phase + self.known_detuning*time + 2*np.pi*theta.get("residual_frequency_hz", 0.)*u
                       + theta.get("phase0_rad", 0.))
            ideal = (1 + env*np.cos(arg))/2
        floor = theta.get("floor_probability", 0.)
        width = theta.get("contrast_fraction", 1.) * (1-floor)
        return floor + width*ideal

    def units(self):
        factors = dict(decay_time_s=self.scale, residual_frequency_hz=1/self.scale)
        return np.array([factors.get(name, 1.) for name in self.names])


def fit_protocol(frame, protocol, calibrated=False, known_detuning_rad_s=0., mixed_envelope=None):
    """calibrated=True means fixed ideal SPAM, known carrier and zero phase offset."""
    frame = frame[frame.protocol == protocol].sort_values("actual_free_evolution_s")
    t = frame.actual_free_evolution_s.to_numpy()
    phase = frame.analysis_phase_rad.fillna(0).to_numpy()
    k, n = frame.success_count.to_numpy(), frame.shots_returned.to_numpy()
    distinct = len(np.unique(t))
    if distinct < 5 or t[-1] <= 0:
        return {"status": "inconclusive", "reason": "Poucos tempos distintos."}, None
    if mixed_envelope is None:
        mixed_envelope = calibrated
    spec = DecayFit(protocol, frame, calibrated, known_detuning_rad_s, mixed_envelope)
    if distinct < len(spec.names)+3:
        return {"status": "inconclusive", "reason": "Janela com poucos graus de liberdade."}, None

    def fun(x):
        return signed_deviance(k, n, spec.prob(x, t, phase))

    starts = [np.array(spec.initial)]
    if "residual_frequency_hz" in spec.names:
        fi, pi = spec.names.index("residual_frequency_hz"), spec.names.index("phase0_rad")
        extra = []
        for freq in np.linspace(spec.lower[fi], spec.upper[fi], max(50, distinct*3)):
            # Estimate phase at each candidate frequency by linear quadratures.
            angle = phase + 2*np.pi*freq*t/spec.scale
            design = np.stack([np.ones(len(t)), np.cos(angle), np.sin(angle)], axis=1)
            coefs = np.linalg.lstsq(design, k/n, rcond=None)[0]
            start = starts[0].copy()
            start[fi], start[pi] = freq, np.arctan2(-coefs[2], coefs[1])
            extra.append((np.linalg.norm(fun(start)), start))
        # Include a coarse scan to avoid reporting arbitrary phase aliases.
        for _, start in sorted(extra, key=lambda pair: pair[0]):
            if all(abs(start[fi]-s[fi]) > 0.3 for s in starts):
                starts.append(start)
            if len(starts) >= 8:
                break
    fits = [least_squares(fun, start, bounds=(spec.lower, spec.upper), max_nfev=1600,
                          ftol=1e-10, xtol=1e-10, gtol=1e-10) for start in starts]
    opt = min(fits, key=lambda obj: obj.cost)
    x = opt.x
    pred = spec.prob(x, t, phase)
    reasons = []
    if not opt.success:
        reasons.append("otimizador sem convergência")
    # Fisher information using binomial variance and derivatives of the probability.
    # Deterministic endpoints with zero derivatives carry no information on decay.
    sensible = (pred > 1e-9) & (pred < 1-1e-9)
    dof = int(sensible.sum()) - len(x)
    if dof <= 0:
        return {"status": "inconclusive", "reason": "Sem graus de liberdade informativos."}, None
    derivatives = []
    for i in range(len(x)):
        dx = 1e-5 * max(0.01, abs(x[i]))
        lo, hi = x.copy(), x.copy()
        lo[i], hi[i] = max(spec.lower[i], x[i]-dx), min(spec.upper[i], x[i]+dx)
        derivatives.append((spec.prob(hi,t,phase)-spec.prob(lo,t,phase))/(hi[i]-lo[i]))
    jac = np.asarray(derivatives).T[sensible]
    weights = np.sqrt(n[sensible] / (pred[sensible]*(1-pred[sensible])))
    jac = jac * weights[:, None]
    fisher = jac.T @ jac
    rank_ok = np.linalg.matrix_rank(fisher) == len(x) and np.linalg.cond(fisher) < 1e12
    se = np.sqrt(np.maximum(np.diag(np.linalg.pinv(fisher)), 0.))
    if not rank_ok:
        reasons.append("informação singular ou mal condicionada")
    if np.any(np.minimum(x-np.asarray(spec.lower), np.asarray(spec.upper)-x) < 1e-5):
        reasons.append("parâmetro no limite")
    if x[0]*spec.scale > t.max()-t.min() or Z95*se[0] >= x[0]:
        reasons.append("janela ou precisão insuficiente para tempo de decaimento")
    if protocol == "ramsey":
        residual_cycles = dict(zip(spec.names, x)).get("residual_frequency_hz", 0.)
        cycles = (np.ptp(phase + 2*np.pi*residual_cycles*t/spec.scale))/(2*np.pi)
        if cycles < 0.75 and not calibrated:
            reasons.append("franjas insuficientes")
    deviance = float(2*opt.cost)
    if deviance/dof > 3:
        reasons.append("dispersão residual excessiva para o modelo binomial")
    scale = spec.units()
    params = {name: dict(value=float(val), lo95=float(lo) if rank_ok else None,
                         hi95=float(hi) if rank_ok else None) for name, val, lo, hi in
              zip(spec.names, x*scale, (x-Z95*se)*scale, (x+Z95*se)*scale)}
    summary = dict(status="inconclusive" if reasons else "ok", reason=", ".join(reasons) or "ok",
                   model="mixed exponential-Gaussian" if spec.mixed else "exponential",
                   calibrated_readout=calibrated, known_detuning_rad_s=float(known_detuning_rad_s), n_points=len(t), parameters=params, dof=dof,
                   deviance=deviance, optimizer_success=bool(opt.success), optimizer_message=opt.message,
                   ci="approximate pointwise 95% Wald, binomial Fisher information",
                   residual_rms=float(np.sqrt(np.mean((k/n-pred)**2))))
    return summary, lambda time, phi: spec.prob(x, np.asarray(time), np.asarray(phi))


def plot_results(frame, summaries, funcs, predictions, out):
    protocols = [s for s in PROTOCOLS if s in summaries]
    curves, axes = plt.subplots(len(protocols), 1, figsize=(7.55, 1.70*len(protocols)+0.7),
                                sharex=True, squeeze=False, layout="constrained")
    resid, raxes = plt.subplots(1, len(protocols), figsize=(7.55, 2.30),
                                sharey=True, squeeze=False, layout="constrained")
    for j, protocol in enumerate(protocols):
        ax, rx = axes[j,0], raxes[0,j]
        obs = frame[frame.protocol == protocol].sort_values("actual_free_evolution_s")
        times = obs.actual_free_evolution_s.to_numpy()
        tplot = times*1e6
        color = COLORS[protocol]
        k, n = obs.success_count.to_numpy(), obs.shots_returned.to_numpy()
        prob = k/n
        lo, hi = wilson(k, n)
        lower, upper = np.maximum(0., prob-lo), np.maximum(0., hi-prob)
        ax.errorbar(tplot, prob, [lower,upper], fmt="o", color=color, ms=2.7, lw=.85,
                    alpha=.85, label="Frequência ± IC Wilson (95%)", zorder=3)
        if predictions is not None:
            pr = predictions[predictions.protocol == protocol]
            ax.plot(pr.time_s*1e6, pr.p_analytic, "--", lw=1.1, color="#6a7178", label="EDO analítica")
        func = funcs[protocol]
        if func is not None:
            dense = np.linspace(times.min(), times.max(), 900)
            phi = obs.analysis_phase_rad.fillna(0).to_numpy()
            line = func(dense, np.interp(dense, times, phi))
            ax.plot(dense*1e6, line, lw=1.05, color="#121923", label="Ajuste binomial")
            # Envelopes are the extreme values over the programmed analysis phase.
            if protocol == "ramsey" and summaries[protocol]["calibrated_readout"]:
                for sign in [0., np.pi]:
                    ax.plot(dense*1e6, func(dense, sign-summaries[protocol]["known_detuning_rad_s"]*dense), ":",
                            lw=0.9, color=color, label="Envoltória ajustada" if sign == 0. else None)
            e = prob-func(times, phi)
            rx.scatter(tplot, e, color=color, s=7, alpha=.8)
            rx.axhline(0, lw=.7, color="#444")
        else:
            rx.text(.5,.5,"Ajuste inconclusivo",ha="center",transform=rx.transAxes,fontsize=8)
        obs_label = "P(1)" if protocol == "t1" else "P(0)"
        ax.set_ylabel(obs_label)
        ax.set_title(NAMES[protocol], loc="left", fontsize=10, fontweight="bold")
        ax.set_ylim(-0.04,1.06)
        ax.set_yticks([0,.5,1])
        ax.legend(fontsize=6.8, loc="upper right", frameon=False, ncol=2)
        rx.set_title(NAMES[protocol], fontsize=9)
        rx.set_xlabel("Tempo (μs)", fontsize=8)
        for panel in [rx, ax]:
            panel.grid(alpha=.18)
            panel.tick_params(labelsize=8)
            panel.spines[["top","right"]].set_visible(False)
    axes[-1,0].set_xlabel("Tempo total de evolução livre (μs)")
    raxes[0,0].set_ylabel("Frequência − ajuste")
    shots = frame.shots_returned.unique()
    origin = {"aer":"Qiskit Aer", "synthetic":"Dados sintéticos", "ibm_qpu":"IBM Quantum"}[frame.source.iloc[0]]
    if frame.source.iloc[0] == "ibm_qpu":
        origin += f" · {frame.backend_name.iloc[0]} · qubit {frame.physical_qubit.iloc[0]}"
    shot_label = f"{shots[0]} medições por ponto" if len(shots) == 1 else f"{min(shots)}–{max(shots)} medições por ponto"
    curves.suptitle(origin+" · "+shot_label, fontsize=10)
    resid.suptitle("Resíduos por protocolo · "+origin+" · "+shot_label, fontsize=9)
    for fig, name in [(curves,"qubit_curves"), (resid,"qubit_residuals")]:
        fig.savefig(out/(name+".pdf"), bbox_inches="tight")
        fig.savefig(out/(name+".png"), dpi=300, bbox_inches="tight")
        plt.close(fig)


def analyze_run(input_dir, out):
    input_dir, out = Path(input_dir), Path(out)
    frame = pd.read_csv(input_dir/"observations.csv")
    validate_observations(frame)
    raw_path = input_dir/"counts.json"
    if raw_path.is_file():
        raw = json.loads(raw_path.read_text())
        if frame.source.iloc[0] == "ibm_qpu":
            if raw.get("source") != "ibm_qpu" or raw.get("register") != "meas":
                raise ValueError("IBM counts must identify their source and measurement register")
            raw = {entry["circuit_id"]: entry["counts"] for entry in raw["counts"]}
        if not isinstance(raw, dict) or set(raw) != set(frame.circuit_id):
            raise ValueError("Raw counts and observation circuit IDs must agree")
        for row in frame.itertuples():
            counts = raw[row.circuit_id]
            if (set(counts) - {"0", "1"} or counts.get("0",0) != row.counts_0 or
                    counts.get("1",0) != row.counts_1):
                raise ValueError(f"Counts disagree with raw data: {row.circuit_id}")
    # Only a simulation manifest with this explicit readout model can fix SPAM/phase.
    manifest_path = input_dir/"manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    cfg_path = input_dir/"run_config.resolved.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    calibrated = (frame.source.iloc[0] == "aer" and
                  manifest.get("readout_assumption") == "ideal preparation, gates and measurement" and
                  "model" in cfg)
    out.mkdir(parents=True, exist_ok=True)
    summaries, funcs = {}, {}
    derived = []
    for protocol in PROTOCOLS:
        obs = frame[frame.protocol == protocol].sort_values("actual_free_evolution_s").copy()
        if obs.empty:
            continue
        model = cfg.get("model", {})
        answer, func = fit_protocol(obs, protocol, calibrated=calibrated,
                                    known_detuning_rad_s=model.get("delta_rad_per_s", 0.) if calibrated else 0.,
                                    mixed_envelope=calibrated and model.get("sigma_delta_rad_per_s", 0.) > 0)
        summaries[protocol], funcs[protocol] = answer, func
        obs["frequency"] = obs.success_count/obs.shots_returned
        obs["wilson_lo95"], obs["wilson_hi95"] = wilson(obs.success_count,obs.shots_returned)
        obs["p_fit"] = func(obs.actual_free_evolution_s,obs.analysis_phase_rad.fillna(0)) if func else np.nan
        obs["residual"] = obs.frequency-obs.p_fit
        derived.append(obs)
    pd.concat(derived).to_csv(out/"fit_observations.csv", index=False)
    (out/"fits.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    pred_path = input_dir/"predictions.csv"
    predictions = pd.read_csv(pred_path) if pred_path.is_file() else None
    if predictions is not None:
        comparisons = []
        for protocol, pr in predictions.groupby("protocol"):
            comparisons.append(dict(protocol=protocol,
                                    max_abs_aer_vs_analytic=float(np.max(abs(pr.p_aer-pr.p_analytic))),
                                    max_abs_ivp_vs_analytic=float(np.max(abs(pr.p_ivp-pr.p_analytic)))))
        pd.DataFrame(comparisons).to_csv(out/"solver_comparison.csv",index=False)
    plot_results(frame, summaries, funcs, predictions, out)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for protocol, summary in analyze_run(args.input,args.out).items():
        print(protocol, summary["status"], summary.get("reason", ""))


if __name__ == "__main__":
    main()
