"""Single-qubit Bloch dynamics. Times are seconds and angular frequencies rad/s.

All propagators return shape (N, 3), including (1, 3) for scalar time.
A physical initial state is a three-vector inside the closed Bloch ball.
The echo state is immediately before the final analysis gate.
"""

import numpy as np
from scipy.integrate import solve_ivp


def _times(t_s):
    values = np.atleast_1d(np.asarray(t_s, dtype=float))
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("t_s must contain finite, nonnegative times in seconds")
    return values


def _initial(r0):
    state = np.asarray(r0, dtype=float)
    if state.shape != (3,) or not np.all(np.isfinite(state)) or np.linalg.norm(state) > 1 + 1e-12:
        raise ValueError("r0 must be a finite three-vector inside the Bloch ball")
    return state


def _rates(gamma1_s_inv, gamma2_s_inv, delta_rad_per_s):
    if not np.all(np.isfinite([gamma1_s_inv, gamma2_s_inv, delta_rad_per_s])):
        raise ValueError("rates and detuning must be finite")
    if gamma1_s_inv < 0 or gamma2_s_inv < gamma1_s_inv / 2:
        raise ValueError("require gamma1 >= 0 and gamma2 >= gamma1 / 2")


def bloch_rhs(t_s, r, gamma1_s_inv, gamma2_s_inv, delta_rad_per_s):
    """Autonomous derivative in s^-1 for solve_ivp; z=+1 is the ground state."""
    x, y, z = r
    return np.array([
        -gamma2_s_inv * x - delta_rad_per_s * y,
        delta_rad_per_s * x - gamma2_s_inv * y,
        gamma1_s_inv * (1 - z),
    ])


def bloch_exact(t_s, r0, gamma1_s_inv, gamma2_s_inv, delta_rad_per_s):
    """Analytic trajectory in a rotating frame for a free interval."""
    t = _times(t_s)
    x0, y0, z0 = _initial(r0)
    _rates(gamma1_s_inv, gamma2_s_inv, delta_rad_per_s)
    w = (x0 + 1j * y0) * np.exp((-gamma2_s_inv + 1j * delta_rad_per_s) * t)
    z = z0 + (z0 - 1) * np.expm1(-gamma1_s_inv * t)
    return np.column_stack([w.real, w.imag, z])


def echo_exact(t_s, r0, gamma1_s_inv, gamma2_s_inv, delta_rad_per_s):
    """Symmetric free waits around an instantaneous X and one static detuning."""
    t = _times(t_s)
    x0, y0, z0 = _initial(r0)
    _rates(gamma1_s_inv, gamma2_s_inv, delta_rad_per_s)
    envelope = np.exp(-gamma2_s_inv * t)
    # The X conjugates x+iy. Equal precession in both halves cancels exactly.
    z = np.expm1(-gamma1_s_inv * t / 2) ** 2 - z0 * np.exp(-gamma1_s_inv * t)
    return np.column_stack([x0 * envelope, -y0 * envelope, z])


def _integrate(t, state, rates):
    # solve_ivp expects distinct increasing t_eval. Restore input order afterwards.
    unique, inverse = np.unique(t, return_inverse=True)
    if unique[-1] == 0:
        return np.repeat(state[None, :], t.size, axis=0)
    solution = solve_ivp(
        bloch_rhs, (0, unique[-1]), state, t_eval=unique, args=rates,
        method="DOP853", rtol=1e-12, atol=1e-14,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y.T[inverse]


def bloch_numeric(t_s, r0, gamma1_s_inv, gamma2_s_inv, delta_rad_per_s):
    """Integrate the three real differential equations without analytic propagators."""
    t = _times(t_s)
    state = _initial(r0)
    rates = (gamma1_s_inv, gamma2_s_inv, delta_rad_per_s)
    _rates(*rates)
    return _integrate(t, state, rates)


def echo_numeric(t_s, r0, gamma1_s_inv, gamma2_s_inv, delta_rad_per_s):
    """Integrate the two free intervals with the X jump as internal boundary data."""
    half = _times(t_s) / 2
    state = _initial(r0)
    rates = (gamma1_s_inv, gamma2_s_inv, delta_rad_per_s)
    _rates(*rates)
    at_pulse = _integrate(half, state, rates)
    after_pulse = at_pulse * [1, -1, -1]
    return np.stack([
        _integrate(np.array([duration]), new_state, rates)[0]
        for duration, new_state in zip(half, after_pulse)
    ])


def ramsey_e_fold(t2_homogeneous_s, sigma_delta_rad_per_s):
    """Positive 1/e time of exp(-t/T2-sigma^2*t^2/2), including sigma=0."""
    if not np.isfinite(t2_homogeneous_s) or t2_homogeneous_s <= 0:
        raise ValueError("T2 must be finite and positive")
    if not np.isfinite(sigma_delta_rad_per_s) or sigma_delta_rad_per_s < 0:
        raise ValueError("sigma_delta must be finite and nonnegative")
    gamma2 = 1 / t2_homogeneous_s
    return 2 / (gamma2 + np.hypot(gamma2, np.sqrt(2) * sigma_delta_rad_per_s))


def protocol_probability(protocol, t_s, t1_s, t2_homogeneous_s, delta_rad_per_s=0.,
                         sigma_delta_rad_per_s=0., reference_hz=0.):
    """Return P(1) for T1 or P(0) after the final H for Ramsey and echo (shape N)."""
    t = _times(t_s)
    if not np.all(np.isfinite([t1_s, t2_homogeneous_s])) or min(t1_s, t2_homogeneous_s) <= 0:
        raise ValueError("T1 and homogeneous T2 must be finite positive seconds")
    _rates(1 / t1_s, 1 / t2_homogeneous_s, delta_rad_per_s)
    if not np.isfinite(sigma_delta_rad_per_s) or sigma_delta_rad_per_s < 0:
        raise ValueError("sigma_delta must be finite and nonnegative")
    if not np.isfinite(reference_hz):
        raise ValueError("reference_hz must be finite")
    if protocol == "t1":
        return np.exp(-t / t1_s)
    envelope = np.exp(-t / t2_homogeneous_s)
    if protocol == "echo":
        return (1 + envelope) / 2
    if protocol == "ramsey":
        spread = np.exp(-0.5 * (sigma_delta_rad_per_s * t) ** 2)
        phase = (delta_rad_per_s + 2 * np.pi * reference_hz) * t
        return (1 + envelope * spread * np.cos(phase)) / 2
    raise ValueError("protocol must be 't1', 'ramsey', or 'echo'")
