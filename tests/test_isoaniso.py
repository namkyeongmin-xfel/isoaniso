import numpy as np
import pytest
from isoaniso import Operator, cpu, gpu


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def test_operator_matches_pyfai(setup):
    # B @ image must equal pyFAI integrate2d sum_signal (same bins, same row order)
    ai, good, op, img = setup['ai'], setup['good'], setup['op'], setup['frames'][0].astype(float)
    img = np.where(np.isfinite(img), img, 0)
    r = ai.integrate2d(img, npt_rad=op.nq, npt_azim=op.nphi, radial_range=(0.5, 1.4), unit='q_A^-1',
                       mask=~good, polarization_factor=0.99, correctSolidAngle=True, method='full_csr',
                       azimuth_range=(-180 / (1 + np.finfo(np.float32).eps), 180 / (1 + np.finfo(np.float32).eps)))
    assert rel(op.B @ img.ravel(), np.asarray(r.sum_signal, float).ravel()) < 1e-6


def test_cpu_recovers_signal(setup):
    op, f = setup['op'], setup['frames']
    S, eta = cpu.decompose(f, op)
    ok = np.abs(op.R).sum(axis=(1, 2)) > 0
    q = op.q[ok]
    assert rel(S[0, 0, ok], setup['S0'](q)) < 1e-2                          # ISO
    assert rel(S[0, 1, ok], setup['S2'](q)) < 5e-2                          # ANISO (a 20 times weaker signal)
    assert np.allclose(eta / eta[0], 1 + 0.1 * np.arange(len(f)), rtol=1e-2)  # normalization follows intensity


def test_save_load(setup, tmp_path):
    op = setup['op']; op.save(tmp_path / 'op.npz')
    op2 = Operator.load(tmp_path / 'op.npz')
    S1, _ = cpu.decompose(setup['frames'], op); S2, _ = cpu.decompose(setup['frames'], op2)
    assert np.array_equal(S1, S2) and op2.meta == op.meta


@pytest.mark.parametrize('mode', ['cake', 'folded'])
def test_gpu_fp32_matches_cpu_fp64(setup, mode):
    if not gpu.available():
        pytest.skip('no GPU and no CUDA simulator')

    op, f = setup['op'], setup['frames']
    Sc, ec = cpu.decompose(f, op)
    Sg, eg = gpu.GpuDecomposer(op, kmax=4, mode=mode).decompose(f)        # kmax=4: also tests splitting into trains
    assert rel(Sg.astype(float), Sc) < 1e-5
    assert rel(eg.astype(float), ec) < 1e-5


def test_gpu_pair_accumulate(setup):
    if not gpu.available():
        pytest.skip('no GPU and no CUDA simulator')

    op, f = setup['op'], setup['frames'][:4]
    d = gpu.GpuDecomposer(op, kmax=4)
    d.run(np.ascontiguousarray(f.reshape(-1)), 4)
    d.accumulate_pairs([0, 2], [1, 3])
    S, eta = cpu.decompose(f, op)
    ref = cpu.pair_difference(S, eta, [0, 2], [1, 3]).sum(axis=0)
    # ON-OFF is a small difference of large terms: FP32 error is judged against the size of the terms
    scale = np.abs(S[:4] / eta[:4, None, None]).max()
    assert np.abs(d.live_curve() - ref).max() < 1e-5 * scale


def holes(f, frac=0.05, seed=2):
    # different random dead pixels in every frame, like per-cell bad pixels of AGIPD
    g = f.copy(); g[np.random.default_rng(seed).random(g.shape) < frac] = np.nan
    return g


def test_dynamic_mask_cpu(setup):
    op, f = setup['op'], holes(setup['frames'])
    ok = np.abs(op.R).sum(axis=(1, 2)) > 0
    Sd, _ = cpu.decompose(f, op, dynamic_mask=True)
    Ss, _ = cpu.decompose(f, op)                                            # static mask: NaN counted as 0
    true = setup['S0'](op.q[ok])
    assert rel(Sd[0, 0, ok], true) < 1e-2                                   # dynamic mask stays unbiased
    assert rel(Ss[0, 0, ok], true) > 2e-2                                  # static mask is pulled down by the holes
    Sc, _ = cpu.decompose(setup['frames'], op)                              # without holes both paths agree
    Sn, _ = cpu.decompose(setup['frames'], op, dynamic_mask=True)
    assert rel(Sn[:, :, ok], Sc[:, :, ok]) < 1e-8


def test_dynamic_mask_gpu(setup):
    if not gpu.available():
        pytest.skip('no GPU and no CUDA simulator')

    op, f = setup['op'], holes(setup['frames'])
    Sc, ec = cpu.decompose(f, op, dynamic_mask=True)
    Sg, eg = gpu.GpuDecomposer(op, kmax=4, mode='dynamic').decompose(f)
    v = np.isfinite(Sc)
    assert np.array_equal(v, np.isfinite(Sg))
    assert rel(Sg[v].astype(float), Sc[v]) < 1e-5
    assert rel(eg.astype(float), ec) < 1e-5


def test_module_transposed(setup):
    # 16 modules of 6 x 96 pixels; the transposed operator on transposed modules gives the same result
    op, f = setup['op'], setup['frames']
    opt = op.module_transposed(16, 6, 96)
    ft = f.reshape(len(f), 16, 6, 96).transpose(0, 1, 3, 2)
    S1, e1 = cpu.decompose(f, op); S2, e2 = cpu.decompose(ft, opt)
    assert rel(S2, S1) < 1e-12 and rel(e2, e1) < 1e-12
