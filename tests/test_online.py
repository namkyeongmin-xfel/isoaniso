"""
Online client end to end with a fake bridge source (no Karabo needed).
"""
import os, sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'online'))
from isoaniso import cpu, gpu


class FakeClient:
    # stacked (frame, module, slow, fast) like the EuXFEL bridge; DAQ state: idle, run 7 for 3 trains, idle
    def __init__(self, frames, transposed=False):
        self.f = frames.reshape(len(frames), 16, 6, 96)

        if transposed:
            self.f = self.f.transpose(0, 1, 3, 2)

        self.i = 0


    def next(self):
        self.i += 1
        state = 'acquiring' if 2 <= self.i <= 4 else 'on'
        pid = np.repeat(np.arange(len(self.f))[:, None] * 8, 16, axis=1)
        data = {'SPB_DET_AGIPD1M-1/DET/STACKED:xtdf': {'image.data': self.f.copy(), 'image.pulseId': pid},
                'SPB_DAQ_DATA/DM/RUN_CONTROL': {'runNumber': 7, 'state': state},
                'SPB_IRU_LIC/MDL/OPT_DLY_Z': {'actualPosition.value': 0.1 * self.i}}

        return data, {'x': {'timestamp.tid': 1000 + self.i}}


@pytest.mark.parametrize('transposed,dtype', [(False, 'float32'), (True, 'float32'), (False, 'float16')])
def test_bridge_client(setup, tmp_path, transposed, dtype):
    if not gpu.available():
        pytest.skip('no GPU and no CUDA simulator')

    if os.environ.get('NUMBA_ENABLE_CUDASIM') == '1' and not os.environ.get('ISOANISO_SLOW_TESTS'):
        pytest.skip('takes minutes in the CUDA simulator; set ISOANISO_SLOW_TESTS=1 to run')

    import h5py, bridge_client
    op, f = setup['op'], setup['frames'][:4]
    op.save(tmp_path / 'op.npz')
    a = bridge_client.parse(['--endpoint', 'fake', '--op', str(tmp_path / 'op.npz'), '--kmax', '4', '--modshape', '6', '96',
                             '--nrecv', '1', '--qdepth', '1', '--ntrains', '6', '--outdir', str(tmp_path), '--report-every', '1',
                             '--dtype', dtype])
    s = bridge_client.run(a, make_client=lambda ep: FakeClient(f, transposed))
    assert s['trains'] == 6
    S, eta = cpu.decompose(f, op, dynamic_mask=True)

    with h5py.File(tmp_path / 'r0007' / 'iso_aniso.h5') as h:
        assert list(h['trains/train_id'][()]) == [1002, 1003, 1004]       # only the acquiring trains are saved
        assert np.allclose(h['trains/delay'][()], [0.2, 0.3, 0.4])
        assert list(h['pulse_id'][:4]) == [0, 8, 16, 24]
        iso, aniso = h['iso'][:4], h['aniso'][:4]

    v = np.isfinite(S[:, 0])
    tol = 1e-5 if dtype == 'float32' else 1e-3                           # float16 transfer: rounding of the images
    assert np.linalg.norm(iso[v] - S[:, 0][v]) / np.linalg.norm(S[:, 0][v]) < tol
    assert np.linalg.norm(aniso[v] - S[:, 1][v]) / np.linalg.norm(S[:, 1][v]) < tol
