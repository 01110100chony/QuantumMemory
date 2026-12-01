import numpy as np
import pytest
from qiskit_aer import AerSimulator

from qmb.model import protocol_probability
from qmb.simulation import detunings, ensemble_states, free_channel, trajectory_circuit

MODEL = dict(t1_s=200e-6, t2_homogeneous_s=150e-6, delta_rad_per_s=2*np.pi*1400,
             sigma_delta_rad_per_s=2*np.pi*2000, reference_hz=10_000)


@pytest.mark.parametrize("protocol", ["t1", "ramsey", "echo"])
def test_aer_ensemble_density_and_analytical_probability(protocol):
    t = np.array([0., 30e-6, 100e-6, 240e-6])
    backend = AerSimulator(method="density_matrix", max_parallel_threads=1)
    states = np.array(ensemble_states(backend, protocol, t, MODEL, nodes=24))
    target = int(protocol == "t1")
    expected = protocol_probability(protocol, t, **MODEL)
    np.testing.assert_allclose(states[:, target, target].real, expected, atol=1e-10, rtol=0)
    np.testing.assert_allclose(np.trace(states, axis1=1, axis2=2), 1., atol=1e-12)
    assert np.min(np.linalg.eigvalsh(states)) >= -1e-12


def test_ideal_wait_has_no_relaxation_and_echo_cancels_a_static_detuning():
    backend = AerSimulator(method="density_matrix", max_parallel_threads=1)
    for protocol, target in [("t1", 1), ("echo", 0)]:
        qc = trajectory_circuit(protocol, 200e-6, 2*np.pi*2900, 0., channel=None)
        p = np.asarray(backend.run(qc, shots=1).result().data(0)["density_matrix"])[target, target]
        assert p.real == pytest.approx(1.0)
    with pytest.raises(ValueError, match="T2"):
        free_channel(2e-6, 100e-6, 210e-6)


def test_static_quadrature_normalization_and_gaussian_moments():
    d, w = detunings(2., 3., 16)
    assert w.sum() == pytest.approx(1)
    assert w @ d == pytest.approx(2)
    assert w @ ((d-2)**2) == pytest.approx(9)
