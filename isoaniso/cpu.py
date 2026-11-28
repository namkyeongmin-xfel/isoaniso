"""
CPU reference implementation (NumPy/SciPy, FP64 by default). Works everywhere, no GPU needed.
"""
import numpy as np
from .operator import p2_basis


def prepare_frames(frames, npix, dtype=np.float64):
    """
    (n, ...) detector frames -> (n, npix) array; NaN/inf pixels are set to 0 (masked by B anyway).
    """
    x = np.asarray(frames, dtype).reshape(-1, npix)
    return np.where(np.isfinite(x), x, 0)


def decompose(frames, op, dtype=np.float64, chunk=64, dynamic_mask=False, min_bins=3):
    """
    ISO/ANISO decomposition of a stack of frames.
    Returns S of shape (n, K, nq) (S[:, 0] = ISO, S[:, 1] = ANISO) and the per-frame normalization eta
    (None if the operator has no normalization row).
    dynamic_mask=True: NaN/inf pixels of each frame are removed from both the bin sums and the bin normalization,
    and the fit uses only the (phi) bins left in that frame (q with fewer than min_bins bins -> NaN).
    """
    x = np.asarray(frames, dtype).reshape(-1, op.npix)
    B = op.B.astype(dtype)
    N = op.norm.astype(dtype) if op.norm is not None else None
    den = op.den.reshape(op.nphi, op.nq)
    ok = op.valid.reshape(op.nphi, op.nq)
    R = op.R.astype(dtype)

    if dynamic_mask:
        if op.pixnorm is None:
            raise ValueError('operator has no pixnorm; rebuild it to use the dynamic mask')

        P2 = p2_basis(op.q, op.phi, op.meta['wavelength_A'], op.meta['pump_azimuth'])[..., 1].T   # (nphi, nq)

    S = np.empty((len(x), op.nbasis, op.nq), dtype)
    eta = np.empty(len(x), dtype) if N is not None else None

    for i in range(0, len(x), chunk):                                   # chunks keep memory bounded
        fin = np.isfinite(x[i:i + chunk])
        xc = np.where(fin, x[i:i + chunk], 0)
        num = (B @ xc.T).T.reshape(-1, op.nphi, op.nq)                  # bin sums (n, nphi, nq)

        if not dynamic_mask:
            cake = np.divide(num, den, out=np.zeros_like(num), where=ok)   # normalized cake
            S[i:i + chunk] = np.einsum('qkp,npq->nkq', R, cake)            # per-q least squares (precomputed)
        else:
            d = (B @ (op.pixnorm[:, None] * fin.T)).T.reshape(num.shape)  # bin normalization of this frame only
            v = d > 1e-20
            y = np.divide(num, d, out=np.zeros_like(num), where=v)
            # straight-line fit y = ISO + ANISO * P2 over the bins valid in this frame
            n = v.sum(1); sx = (v * P2).sum(1); sy = y.sum(1); sxx = (v * P2 * P2).sum(1); sxy = (y * P2).sum(1)
            det = n * sxx - sx * sx
            good = (n >= min_bins) & (np.abs(det) > 1e-15)
            a = np.divide(n * sxy - sx * sy, det, out=np.full_like(det, np.nan), where=good)
            S[i:i + chunk, 0] = np.divide(sy - a * sx, n, out=np.full_like(det, np.nan), where=good)
            S[i:i + chunk, 1] = a

        if N is not None:
            eta[i:i + chunk] = (N @ xc.T).ravel()

    return S, eta


def pair_difference(S, eta, on, off):
    """
    Normalized ON-OFF difference per pair: S_on/eta_on - S_off/eta_off, shape (npairs, K, nq).
    """
    return S[on] / eta[on, None, None] - S[off] / eta[off, None, None]
