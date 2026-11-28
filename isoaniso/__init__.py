"""
isoaniso: fast isotropic/anisotropic (P0/P2) decomposition of 2D X-ray scattering images.

Typical use:
    from isoaniso import geometry, build_operator, Operator, decompose
    ai = geometry.from_poni('detector.poni')
    op = build_operator(ai, good_mask, q_range=(1.5, 3.5), nq=1024, nphi=360)
    op.save('operator.npz')
    S, eta = decompose(frames, op)        # S[:, 0] = ISO(q), S[:, 1] = ANISO(q); GPU if available
"""
from .operator import Operator, build_operator, p2_basis
from . import cpu, gpu, geometry

__version__ = '1.1.0'


def decompose(frames, op, use_gpu=None, kmax=352, mode='cake'):
    """
    Decompose frames on the GPU if one is visible (FP32), otherwise on the CPU (FP64).
    mode: 'cake' or 'folded' (static mask), 'dynamic' (per-frame NaN mask, see gpu.GpuDecomposer).
    """
    if use_gpu is None:
        use_gpu = gpu.available()

    if use_gpu:
        return gpu.GpuDecomposer(op, kmax=kmax, mode=mode).decompose(frames)

    return cpu.decompose(frames, op, dynamic_mask=(mode == 'dynamic'))
