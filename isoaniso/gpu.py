"""GPU implementation (Numba CUDA, FP32). Processes one whole train (up to kmax frames) per call.

Why it is fast: the operator is uploaded once and stays on the GPU; each train is copied once (H2D),
turned into pixel-major layout (img[pixel, frame]) so neighbouring threads read neighbouring memory,
and all frames go through the same sparse matrix in one kernel launch instead of one call per image.
Result per frame (row of z): [eta, S_0(q_1..q_nq), S_1(q_1..q_nq)].
"""
import math
import numpy as np
from .operator import p2_basis
try:
    from numba import cuda, float32
except ImportError:                                                     # numba not installed -> CPU only
    cuda = None

def available():
    """True if Numba can see a CUDA GPU (or the CUDA simulator is enabled)."""
    try:
        return cuda is not None and cuda.is_available()
    except Exception:
        return False

if cuda is not None:
    @cuda.jit
    def to_pixel_major(src, dst, K, layout, modpix, keep_nan):
        # src: flat train as received. layout 0 = (frame, pixel), layout 1 = (module, frame, module pixel)
        p, k = cuda.grid(2)
        if p >= dst.shape[0] or k >= K:
            return
        if layout == 0:
            v = src[k * dst.shape[0] + p]
        else:
            m = p // modpix
            v = src[m * (K * modpix) + k * modpix + (p - m * modpix)]
        if keep_nan == 0 and not math.isfinite(v):
            v = float32(0.0)                                             # NaN/inf -> 0 (static-mask modes)
        dst[p, k] = v
    @cuda.jit
    def csr_spmm(img, data, indices, indptr, out, K):
        # out[frame, row] = sum_j B[row, j] * img[j, frame]; one thread per (frame, cake bin)
        shot, row = cuda.grid(2)
        if shot >= K or row >= out.shape[1]:
            return
        acc = float32(0.0)
        for j in range(indptr[row], indptr[row + 1]):
            acc += data[j] * img[indices[j], shot]
        out[shot, row] = acc
    @cuda.jit
    def divide_bins(num, den, valid, cake, K):
        # normalized cake = bin sum / bin normalization (invalid bins -> 0)
        shot, row = cuda.grid(2)
        if shot >= K or row >= num.shape[1]:
            return
        cake[shot, row] = num[shot, row] / den[row] if valid[row] != 0 else float32(0.0)
    @cuda.jit
    def regression(cake, w, out, K):
        # per-q least squares: out[frame, 1 + k*nq + q] = sum_p w[k, q, p] * cake[frame, p*nq + q]
        shot, row = cuda.grid(2)
        nq = w.shape[1]
        if shot >= K or row >= w.shape[0] * nq:
            return
        k = row // nq
        q = row % nq
        acc = float32(0.0)
        for p in range(w.shape[2]):
            acc += w[k, q, p] * cake[shot, p * nq + q]
        out[shot, 1 + row] = acc
    @cuda.jit
    def norm_row(img, data, indices, nnz, out):
        # eta = sparse row . image, one block per frame, tree reduction in shared memory
        shot = cuda.blockIdx.x
        tid = cuda.threadIdx.x
        sm = cuda.shared.array(256, float32)
        acc = float32(0.0)
        for j in range(tid, nnz, 256):
            v = img[indices[j], shot]
            if math.isfinite(v):
                acc += data[j] * v
        sm[tid] = acc
        cuda.syncthreads()
        st = 128
        while st > 0:
            if tid < st:
                sm[tid] += sm[tid + st]
            cuda.syncthreads()
            st //= 2
        if tid == 0:
            out[shot, 0] = sm[0]
    @cuda.jit
    def dynamic_fit(img, data, indices, indptr, pixnorm, basis, out, nq, nphi, K, min_bins):
        # mask-aware path used online at the beamtime: one block per (q, frame), threads loop over phi bins.
        # Each bin: num = sum w*I and den = sum w*pixnorm over the finite pixels of THIS frame, y = num/den.
        # Then a straight-line fit y = ISO + ANISO * P2 over the bins with den > 0 (shared-memory reduction).
        iq = cuda.blockIdx.x
        shot = cuda.blockIdx.y
        tid = cuda.threadIdx.x
        sn = cuda.shared.array(128, float32)                             # one statement per line: the CUDA
        ssx = cuda.shared.array(128, float32)                            # simulator identifies shared arrays
        ssy = cuda.shared.array(128, float32)                            # by source line
        ssxx = cuda.shared.array(128, float32)
        ssxy = cuda.shared.array(128, float32)
        ln = float32(0.0); lsx = float32(0.0); lsy = float32(0.0); lsxx = float32(0.0); lsxy = float32(0.0)
        iphi = tid
        while iphi < nphi:
            row = iphi * nq + iq
            num = float32(0.0); den = float32(0.0)
            for k in range(indptr[row], indptr[row + 1]):
                v = img[indices[k], shot]
                if math.isfinite(v):
                    num += data[k] * v
                    den += data[k] * pixnorm[indices[k]]
            if den > 1e-20:
                y = num / den
                xx = basis[iq, iphi]
                ln += 1.0; lsx += xx; lsy += y; lsxx += xx * xx; lsxy += xx * y
            iphi += cuda.blockDim.x
        sn[tid] = ln; ssx[tid] = lsx; ssy[tid] = lsy; ssxx[tid] = lsxx; ssxy[tid] = lsxy
        cuda.syncthreads()
        st = 64
        while st > 0:
            if tid < st:
                sn[tid] += sn[tid + st]; ssx[tid] += ssx[tid + st]; ssy[tid] += ssy[tid + st]
                ssxx[tid] += ssxx[tid + st]; ssxy[tid] += ssxy[tid + st]
            cuda.syncthreads()
            st //= 2
        if tid == 0:
            n = sn[0]; sx = ssx[0]; sy = ssy[0]
            det = n * ssxx[0] - sx * sx
            if n >= min_bins and math.isfinite(det) and abs(det) > 1e-15:
                a = (n * ssxy[0] - sx * sy) / det
                out[shot, 1 + iq] = (sy - a * sx) / n                    # ISO
                out[shot, 1 + nq + iq] = a                               # ANISO
            else:
                out[shot, 1 + iq] = math.nan
                out[shot, 1 + nq + iq] = math.nan
    @cuda.jit
    def fill_col0(out, K, value):
        i = cuda.grid(1)
        if i < K:
            out[i, 0] = value
    @cuda.jit
    def pair_accumulate(z, on, off, acc):
        # running sum of normalized ON-OFF differences (the live curve)
        i, c = cuda.grid(2)
        if i >= on.shape[0] or c >= acc.shape[0]:
            return
        cuda.atomic.add(acc, c, z[on[i], 1 + c] / z[on[i], 0] - z[off[i], 1 + c] / z[off[i], 0])

class GpuDecomposer:
    """Keeps the operator and work buffers on the GPU.
    mode 'cake'  : bin sums -> normalized cake -> fit (same steps as pyFAI integrate2d + fit).
    mode 'folded': fit applied to the bin sums with weights R/den (one kernel less, same result).
    mode 'dynamic': per-frame NaN mask in bin sums and normalization, fit on the bins left (slower, for raw
                    detector data whose bad pixels change from frame to frame)."""
    def __init__(self, op, kmax=352, mode='cake', min_bins=3):
        if not available():
            raise RuntimeError('no CUDA GPU visible to Numba; use isoaniso.cpu instead')
        assert mode in ('cake', 'folded', 'dynamic')
        self.op, self.kmax, self.mode, self.min_bins = op, kmax, mode, min_bins
        self.npix, self.nrow = op.npix, op.B.shape[0]
        self.K, self.nq = op.nbasis, op.nq
        self.stride = 1 + self.K * self.nq
        # operator to device once (FP32 values, int64 indices)
        self.dB = [cuda.to_device(np.ascontiguousarray(x)) for x in
                   (op.B.data.astype(np.float32), op.B.indices.astype(np.int64), op.B.indptr.astype(np.int64))]
        W = op.R if mode == 'cake' else op.folded_weights()                 # (nq, K, nphi)
        self.dW = cuda.to_device(np.ascontiguousarray(W.transpose(1, 0, 2), np.float32))   # (K, nq, nphi)
        if mode == 'dynamic':
            if op.pixnorm is None or self.K != 2:
                raise ValueError('dynamic mode needs an operator with pixnorm and the [1, P2] basis')
            self.d_pixnorm = cuda.to_device(np.ascontiguousarray(op.pixnorm, np.float32))
            P2 = p2_basis(op.q, op.phi, op.meta['wavelength_A'], op.meta['pump_azimuth'])[..., 1]   # (nq, nphi)
            self.d_basis = cuda.to_device(np.ascontiguousarray(P2, np.float32))
        if mode == 'cake':
            self.d_den = cuda.to_device(np.ascontiguousarray(op.den, np.float32))
            self.d_valid = cuda.to_device(op.valid.astype(np.uint8))
            self.d_cake = cuda.device_array((kmax, self.nrow), np.float32)
        self.has_norm = op.norm is not None
        if self.has_norm:
            self.dN = [cuda.to_device(op.norm.data.astype(np.float32)), cuda.to_device(op.norm.indices.astype(np.int64))]
            self.nnz_norm = int(op.norm.nnz)
        # work buffers, allocated once for the largest train
        self.d_raw = cuda.device_array(kmax * self.npix, np.float32)
        self.d_img = cuda.device_array((self.npix, kmax), np.float32)
        self.d_num = cuda.device_array((kmax if mode != 'dynamic' else 1, self.nrow), np.float32)
        self.d_z = cuda.device_array((kmax, self.stride), np.float32)
        self.d_acc = cuda.to_device(np.zeros(self.K * self.nq, np.float32))
    def run(self, flat, Kp, layout=0, modpix=65536):
        """Process one train already flattened on the host (float32, Kp*npix values; pinned memory is faster).
        Result stays on the GPU in self.d_z[:Kp]."""
        assert Kp <= self.kmax
        n = Kp * self.npix
        self.d_raw[:n].copy_to_device(flat[:n])                             # H2D, usually the slowest step
        dyn = self.mode == 'dynamic'
        to_pixel_major[((self.npix + 255) // 256, (Kp + 3) // 4), (256, 4)](self.d_raw, self.d_img, Kp, layout, modpix, int(dyn))
        if dyn:
            dynamic_fit[(self.nq, Kp), 128](self.d_img, *self.dB, self.d_pixnorm, self.d_basis, self.d_z,
                                            self.nq, self.op.nphi, Kp, self.min_bins)
        else:
            grid = ((Kp + 3) // 4, (self.nrow + 63) // 64), (4, 64)
            csr_spmm[grid](self.d_img, *self.dB, self.d_num, Kp)
            src = self.d_num
            if self.mode == 'cake':
                divide_bins[grid](self.d_num, self.d_den, self.d_valid, self.d_cake, Kp)
                src = self.d_cake
            regression[((Kp + 7) // 8, (self.K * self.nq + 31) // 32), (8, 32)](src, self.dW, self.d_z, Kp)
        if self.has_norm:
            norm_row[Kp, 256](self.d_img, self.dN[0], self.dN[1], self.nnz_norm, self.d_z)
        else:
            fill_col0[(Kp + 127) // 128, 128](self.d_z, Kp, np.float32(1.0))
        return self.d_z[:Kp]
    def accumulate_pairs(self, on, off):
        """Add ON-OFF differences of the last train to the running sum (on/off: frame indices in the train)."""
        on = cuda.to_device(np.asarray(on, np.int64)); off = cuda.to_device(np.asarray(off, np.int64))
        npairs = on.shape[0]
        pair_accumulate[((npairs + 7) // 8, (self.K * self.nq + 31) // 32), (8, 32)](self.d_z, on, off, self.d_acc)
    def live_curve(self):
        """Running ON-OFF sum, shape (K, nq)."""
        return self.d_acc.copy_to_host().reshape(self.K, self.nq)
    def reset_accumulator(self):
        self.d_acc.copy_to_device(np.zeros(self.K * self.nq, np.float32))
    def decompose(self, frames):
        """Convenience wrapper with the same output as cpu.decompose: S (n, K, nq), eta (n,)."""
        x = np.ascontiguousarray(np.asarray(frames, np.float32).reshape(-1, self.npix))
        z = np.empty((len(x), self.stride), np.float32)
        for i in range(0, len(x), self.kmax):
            Kp = min(self.kmax, len(x) - i)
            z[i:i + Kp] = self.run(x[i:i + Kp].ravel(), Kp).copy_to_host()
        S = z[:, 1:].reshape(len(x), self.K, self.nq)
        return S, (z[:, 0] if self.has_norm else None)
