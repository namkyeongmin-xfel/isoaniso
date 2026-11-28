"""
Reusable sparse operator for the ISO/ANISO decomposition.

The operator is built once per geometry and mask, then applied to every frame:
    num  = B @ img                 bin sums of the 2D (q, phi) cake, row index p*nq + q
    cake = num / den               normalized cake (den = summed solid-angle/polarization weight)
    S[k, q] = sum_p R[q, k, p] * cake[p, q]
                                   per-q least squares on the basis [1, P2(cos theta)]
S[0] is the isotropic and S[1] the anisotropic (P2) component.
With a per-frame (dynamic) mask the bin normalization becomes B @ (pixnorm * finite pixels of the frame)
and the fit is redone on the bins left in that frame (see cpu.decompose and gpu mode 'dynamic').
B and den come from the pyFAI full-split CSR engine, so the cake is the same as pyFAI integrate2d.
"""
import json
from dataclasses import dataclass, field
import numpy as np
from scipy.sparse import csr_matrix, diags


@dataclass
class Operator:
    B: csr_matrix            # (nphi*nq, npix) cake bin sums
    den: np.ndarray          # (nphi*nq,) normalization of each bin
    valid: np.ndarray        # (nphi*nq,) bins with pixels and den > 0
    R: np.ndarray            # (nq, K, nphi) least-squares weights per q (zero on invalid bins)
    q: np.ndarray            # (nq,) bin centres in 1/A
    phi: np.ndarray          # (nphi,) bin centres in deg
    norm: csr_matrix = None  # (1, npix) frame normalization row (mean 1D intensity), optional
    pixnorm: np.ndarray = None  # (npix,) solid angle x polarization (0 on bad pixels); den = B @ pixnorm
    meta: dict = field(default_factory=dict)


    @property
    def nq(self): return len(self.q)

    @property
    def nphi(self): return len(self.phi)

    @property
    def npix(self): return self.B.shape[1]

    @property
    def nbasis(self): return self.R.shape[1]


    def folded_weights(self):
        """
        R / den: lets the fit act directly on the bin sums (skips the normalized cake).
        """
        den = self.den.reshape(self.nphi, self.nq).T                 # (nq, nphi)
        ok = self.valid.reshape(self.nphi, self.nq).T

        return np.divide(self.R, den[:, None, :], out=np.zeros_like(self.R), where=ok[:, None, :])


    def save(self, path):
        d = dict(B_data=self.B.data, B_indices=self.B.indices, B_indptr=self.B.indptr, B_shape=self.B.shape,
                 den=self.den, valid=self.valid, R=self.R, q=self.q, phi=self.phi, meta=json.dumps(self.meta))

        if self.norm is not None:
            d.update(N_data=self.norm.data, N_indices=self.norm.indices, N_indptr=self.norm.indptr)

        if self.pixnorm is not None:
            d.update(pixnorm=self.pixnorm)

        np.savez_compressed(path, **d)


    @classmethod
    def load(cls, path):
        z = np.load(path)
        B = csr_matrix((z['B_data'], z['B_indices'], z['B_indptr']), shape=tuple(z['B_shape']))
        norm = None

        if 'N_data' in z:
            norm = csr_matrix((z['N_data'], z['N_indices'], z['N_indptr']), shape=(1, B.shape[1]))

        return cls(B=B, den=z['den'], valid=z['valid'].astype(bool), R=z['R'], q=z['q'], phi=z['phi'], norm=norm,
                   pixnorm=z['pixnorm'] if 'pixnorm' in z else None, meta=json.loads(str(z['meta'])))


    def module_transposed(self, nmod, nslow, nfast):
        """
        Same operator for images whose modules arrive as (nmod, nfast, nslow) instead of (nmod, nslow, nfast).
        """
        idx = np.arange(self.npix).reshape(nmod, nslow, nfast)
        old_for_new = idx.transpose(0, 2, 1).ravel()                 # pixel of the original layout at each new index
        new_for_old = np.empty_like(old_for_new); new_for_old[old_for_new] = np.arange(self.npix)
        B = self.B.tocoo()
        B = csr_matrix((B.data, (B.row, new_for_old[B.col])), shape=B.shape)
        norm = None

        if self.norm is not None:
            n = self.norm.tocoo(); norm = csr_matrix((n.data, (n.row, new_for_old[n.col])), shape=n.shape)

        pixnorm = self.pixnorm[old_for_new] if self.pixnorm is not None else None

        return Operator(B=B, den=self.den, valid=self.valid, R=self.R, q=self.q, phi=self.phi, norm=norm,
                        pixnorm=pixnorm, meta=dict(self.meta, module_order='transposed'))


def p2_basis(q, phi, wavelength_A, pump_azimuth=90.0):
    """
    Basis [1, P2(x)] on the (q, phi) grid, shape (nq, nphi, 2).
    x = cos(angle between q and the pump polarization) for polarization in the detector plane
    at azimuth pump_azimuth; the Bragg angle enters through cos(theta_B).
    """
    th = np.arcsin(np.clip(np.asarray(q) * wavelength_A / (4 * np.pi), -1, 1))
    x = -np.outer(np.cos(th), np.cos(np.deg2rad(np.asarray(phi) - pump_azimuth)))

    return np.stack([np.ones_like(x), 0.5 * (3 * x * x - 1)], axis=-1)


def _csr_from_engine(ai, nrows, npix):
    # pyFAI keeps the sparse matrix of the last full_csr integration in its engine cache
    dat, idx, ptr = next(v.engine.lut for v in ai.engines.values() if hasattr(v.engine, 'lut'))
    return csr_matrix((dat.astype(np.float64), idx.astype(np.int64), ptr.astype(np.int64)), shape=(nrows, npix))


def build_operator(ai, good, q_range, nq=1024, nphi=360, pump_azimuth=90.0, polarization=0.99,
                   min_bins=3, with_norm=True):
    """
    Build the Operator from a pyFAI AzimuthalIntegrator.
    good: boolean pixel mask (True = use), same number of pixels as the detector.
    q_range: (qmin, qmax) in 1/A. polarization: pyFAI polarization_factor of the X-ray beam.
    """
    from copy import deepcopy
    shape = tuple(ai.detector.shape)
    good = np.asarray(good, bool).reshape(shape)
    npix = good.size
    eps = np.finfo(np.float32).eps
    kw = dict(radial_range=tuple(q_range), mask=~good, unit='q_A^-1', polarization_factor=polarization,
              correctSolidAngle=True, method='full_csr')
    # 2D cake on a probe image of ones: gives the CSR matrix, bin normalization and axes
    ai2 = deepcopy(ai); ai2.reset()
    res = ai2.integrate2d(np.ones(shape, np.float32), npt_rad=nq, npt_azim=nphi,
                          azimuth_range=(-180 / (1 + eps), 180 / (1 + eps)), **kw)
    B = _csr_from_engine(ai2, nq * nphi, npix)
    # pyFAI may order the CSR rows q-major or phi-major; force row = p*nq + q (same as res.sum_signal)
    probe = np.random.default_rng(0).random(npix)
    sig = np.asarray(ai2.integrate2d(probe.reshape(shape), npt_rad=nq, npt_azim=nphi,
                                     azimuth_range=(-180 / (1 + eps), 180 / (1 + eps)), **kw).sum_signal, float)

    if np.linalg.norm(B @ probe - sig.ravel()) > np.linalg.norm(B @ probe - sig.T.ravel()):
        B = B[np.arange(nq * nphi).reshape(nq, nphi).T.ravel()].tocsr()

    bad = ~good.ravel()

    if bad[B.indices].any():                                          # some pyFAI versions keep masked pixels in the CSR
        B.data[bad[B.indices]] = 0; B.eliminate_zeros()

    den = np.asarray(res.sum_normalization, float).ravel()
    # per-pixel normalization used by pyFAI (solid angle x polarization); needed for the per-frame (dynamic) mask
    pixnorm = (np.asarray(ai2.solidAngleArray(shape), float) * np.asarray(ai2.polarization(shape, factor=polarization), float)).ravel()
    pixnorm[bad] = 0

    if np.linalg.norm(B @ pixnorm - den) > 1e-5 * np.linalg.norm(den):
        pixnorm = None                                                # pyFAI convention changed: dynamic mask unavailable

    count = np.asarray(res.count, float).ravel()
    valid = np.isfinite(den) & (den > 0) & (count > 0)
    q, phi = np.asarray(res.radial, float), np.asarray(res.azimuthal, float)
    # per-q least squares: R[q] = pinv(X[q, valid phi]) so that S = R[q] @ cake[valid phi, q]
    X = p2_basis(q, phi, ai.wavelength * 1e10, pump_azimuth)
    K = X.shape[-1]
    R = np.zeros((nq, K, nphi))
    vv = valid.reshape(nphi, nq)

    for i in range(nq):
        v = vv[:, i]

        if v.sum() < max(min_bins, K) or np.linalg.matrix_rank(X[i, v]) < K:
            continue                                                  # too few azimuthal bins at this q

        R[i][:, v] = np.linalg.pinv(X[i, v])

    norm = None

    if with_norm:
        # normalization row: mean over valid q of the 1D azimuthal average (eta = norm @ img)
        ai1 = deepcopy(ai); ai1.reset()
        r1 = ai1.integrate1d(np.ones(shape, np.float32), npt=nq, **kw)
        B1 = _csr_from_engine(ai1, nq, npix)
        d1 = np.asarray(r1.sum_normalization, float)
        v1 = np.isfinite(d1) & (d1 > 0) & (np.asarray(r1.count) > 0)
        W1 = diags(np.divide(1.0, d1, out=np.zeros_like(d1), where=v1)) @ B1
        norm = csr_matrix(np.asarray(W1.tocsr()[np.flatnonzero(v1)].mean(axis=0)))

    meta = dict(q_range=list(q_range), nq=nq, nphi=nphi, pump_azimuth=pump_azimuth, polarization=polarization,
                wavelength_A=ai.wavelength * 1e10, distance_m=ai.dist, basis=['1', 'P2'],
                q_valid=int((np.abs(R).sum(axis=(1, 2)) > 0).sum()), pixels_used=int((np.asarray(B.sum(0)).ravel() > 0).sum()))
    meta['dynamic_mask'] = pixnorm is not None

    return Operator(B=B, den=den, valid=valid, R=R, q=q, phi=phi, norm=norm, pixnorm=pixnorm, meta=meta)
