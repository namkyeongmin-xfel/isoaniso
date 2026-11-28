"""
Shared test fixtures: a small synthetic detector with a known ISO/ANISO signal.
Without a GPU the CUDA kernels run in Numba's CUDA simulator (slow, but checks the same code).
"""
import os, shutil, sys
from pathlib import Path

if shutil.which('nvidia-smi') is None:
    os.environ.setdefault('NUMBA_ENABLE_CUDASIM', '1')

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest


def make_setup():
    from pyFAI.detectors import Detector

    try:
        from pyFAI.integrator.azimuthal import AzimuthalIntegrator
    except ImportError:
        from pyFAI.azimuthalIntegrator import AzimuthalIntegrator

    from isoaniso import build_operator
    n, px = 96, 200e-6
    ai = AzimuthalIntegrator(dist=0.03, poni1=n / 2 * px, poni2=n / 2 * px,
                             detector=Detector(px, px, max_shape=(n, n)), wavelength=12.398419843320026 / 9.3 * 1e-10)
    good = np.ones((n, n), bool); good[44:52, 60:] = False                  # a masked strip (beamstop arm)
    op = build_operator(ai, good, q_range=(0.5, 1.4), nq=24, nphi=36, pump_azimuth=90.0, polarization=0.99)
    # true signal on every pixel, then multiplied by solid angle and polarization like a real measurement
    q = ai.array_from_unit(unit='q_A^-1') if hasattr(ai, 'array_from_unit') else ai.qArray() / 10
    chi = np.rad2deg(ai.center_array(unit='chi_rad') if hasattr(ai, 'center_array') else ai.chiArray())
    S0 = lambda x: 1.0 + 0.3 * np.cos(2 * x)
    S2 = lambda x: 0.05 * np.sin(1.5 * x)
    th = np.arcsin(q * ai.wavelength * 1e10 / (4 * np.pi))
    xx = -np.cos(th) * np.cos(np.deg2rad(chi - 90.0))
    true = S0(q) + S2(q) * 0.5 * (3 * xx * xx - 1)
    raw = true * ai.solidAngleArray() * ai.polarization(factor=0.99)
    rng = np.random.default_rng(1)
    frames = np.stack([raw * (1 + 0.1 * k) for k in range(6)]) * (1 + 1e-3 * rng.standard_normal((6, n, n)))
    frames[:, 3, 3] = np.nan                                                # a bad pixel

    return dict(ai=ai, good=good, op=op, frames=frames.astype(np.float32), S0=S0, S2=S2)


@pytest.fixture(scope='session')
def setup():
    return make_setup()
