"""
Layout kernel and transfer types (float32 / float16 / uint8 counts).
"""
import numpy as np
import pytest
from isoaniso import gpu

pytestmark = pytest.mark.skipif(not gpu.available(), reason='no GPU and no CUDA simulator')


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def reference(raw, K, npix, layout, modpix, keep_nan, scale):
    # numpy version of to_pixel_major: (pixel, frame) float32
    if layout == 0:
        x = raw[:K * npix].reshape(K, npix)
    else:
        nmod = npix // modpix
        x = raw[:K * npix].reshape(nmod, K, modpix).transpose(1, 0, 2).reshape(K, npix)

    x = x.astype(np.float32) * np.float32(scale)

    if not keep_nan:
        x = np.where(np.isfinite(x), x, np.float32(0))

    return np.ascontiguousarray(x.T)


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'uint8'])
@pytest.mark.parametrize('layout', [0, 1])
@pytest.mark.parametrize('keep_nan', [0, 1])
def test_layout_kernel(dtype, layout, keep_nan):
    from numba import cuda
    K, npix, modpix = 37, 200, 40                                       # sizes that do not fill the 32 x 32 tiles
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 50, K * npix).astype(np.float32)
    x[::17] = np.nan; x[5] = np.inf
    scale = 9.0554 if dtype == 'uint8' else 1.0
    raw = gpu.to_transfer(x, dtype, scale)
    dst = cuda.device_array((npix, K), np.float32)
    gpu.to_pixel_major[((npix + 31) // 32, (K + 31) // 32), (32, 8)](
        cuda.to_device(raw), dst, K, layout, modpix, keep_nan, np.float32(scale))
    np.testing.assert_array_equal(dst.copy_to_host(), reference(raw, K, npix, layout, modpix, keep_nan, scale))


@pytest.mark.parametrize('mode', ['cake', 'dynamic'])
def test_layout1_equals_layout0(setup, mode):
    # the same train sent as (frame, module, pixel) or (module, frame, pixel) gives identical results
    op, f = setup['op'], setup['frames'][:4]
    nmod, modpix = 16, 6 * 96
    dec = gpu.GpuDecomposer(op, kmax=4, mode=mode)
    z0 = dec.run(np.ascontiguousarray(f.reshape(-1)), 4, layout=0).copy_to_host()
    f1 = np.ascontiguousarray(f.reshape(4, nmod, modpix).transpose(1, 0, 2).reshape(-1))
    z1 = dec.run(f1, 4, layout=1, modpix=modpix).copy_to_host()
    np.testing.assert_array_equal(z1, z0)


@pytest.mark.parametrize('mode', ['cake', 'folded'])
def test_float16_close_to_float32(setup, mode):
    op, f = setup['op'], setup['frames']
    S32, e32 = gpu.GpuDecomposer(op, kmax=4, mode=mode).decompose(f)
    S16, e16 = gpu.GpuDecomposer(op, kmax=4, mode=mode, dtype='float16').decompose(f)
    assert rel(S16, S32) < 1e-3 and rel(e16, e32) < 1e-3


def test_uint8_equals_float32_of_counts(setup):
    # uint8 counts q with scale s give exactly the float32 result for the images q * s
    op, s = setup['op'], np.float32(9.0554)
    f = setup['frames'] / np.nanmean(setup['frames']) * 20 * s           # about 20 photons per pixel
    q = gpu.to_transfer(f, 'uint8', s)
    S8, e8 = gpu.GpuDecomposer(op, kmax=4, mode='cake', dtype='uint8', scale=s).decompose(q)
    S32, e32 = gpu.GpuDecomposer(op, kmax=4, mode='cake').decompose(q.astype(np.float32) * s)
    np.testing.assert_array_equal(S8, S32); np.testing.assert_array_equal(e8, e32)


def test_to_transfer():
    x = np.array([np.nan, -3.0, 0.4, 4.6, 9.0554 * 3.4, 1e6, np.inf], np.float32)
    np.testing.assert_array_equal(gpu.to_transfer(x, 'uint8', 9.0554), [0, 0, 0, 1, 3, 255, 0])
    h = gpu.to_transfer(x, 'float16')
    assert h.dtype == np.float16 and np.isinf(h[5])                      # beyond 65504: treated as a bad pixel
    assert gpu.to_transfer(h, 'float16') is not None and gpu.to_transfer(x, 'float32').dtype == np.float32
