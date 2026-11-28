"""
Quick start without real data: make a synthetic detector and signal, build the operator, decompose.
Run:  python examples/quickstart.py
With your own data, replace the first block by geometry.from_poni(...) or geometry.from_crystfel(...)
and load your frames as an (n, ...) float32 array.
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from pyFAI.detectors import Detector
from isoaniso import build_operator, decompose, gpu

# 1. geometry: 256 x 256 detector, 200 um pixels, 6 cm, 9.3 keV
try:
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator
except ImportError:
    from pyFAI.azimuthalIntegrator import AzimuthalIntegrator

n, px = 256, 200e-6
ai = AzimuthalIntegrator(dist=0.06, poni1=n / 2 * px, poni2=n / 2 * px, detector=Detector(px, px, max_shape=(n, n)),
                         wavelength=12.398419843320026 / 9.3 * 1e-10)
good = np.ones((n, n), bool); good[120:136, 140:] = False               # beamstop arm
# 2. operator: built once, then reused for every frame
t = time.perf_counter()
op = build_operator(ai, good, q_range=(0.3, 1.4), nq=128, nphi=180, pump_azimuth=90.0)
print(f'operator built in {time.perf_counter() - t:.1f} s, {op.B.nnz} nonzeros')
# 3. synthetic frames: ISO = water-like peak, ANISO = 5 % of it, times solid angle and polarization
q = ai.center_array(unit='q_A^-1')
chi = ai.center_array(unit='chi_rad')
x = -np.cos(np.arcsin(q * 9.3 / 12.398419843320026 / (4 * np.pi))) * np.cos(chi - np.pi / 2)
iso = np.exp(-((q - 1.0) / 0.25) ** 2)
img = (iso + 0.05 * iso * 0.5 * (3 * x * x - 1)) * ai.solidAngleArray() * ai.polarization(factor=0.99)
frames = np.random.default_rng(0).poisson(1e4 * img, size=(200, n, n)).astype(np.float32)
# 4. decomposition (GPU if available, else CPU)
t = time.perf_counter()
S, eta = decompose(frames, op)
print(f'{len(frames)} frames on {"GPU" if gpu.available() else "CPU"} in {time.perf_counter() - t:.2f} s')
m = S.mean(axis=0)

for i in range(0, op.nq, 16):
    print(f'q = {op.q[i]:.2f} 1/A   ISO = {m[0, i]:9.1f}   ANISO = {m[1, i]:8.1f}   ANISO/ISO = {m[1, i] / m[0, i]:.3f}')
