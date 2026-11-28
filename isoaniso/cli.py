"""
Command line tools.
  isoaniso build     --poni det.poni | --geom det.geom --distance 0.12 --energy 9.3   --mask good.npy -o op.npz
  isoaniso decompose --op op.npz --frames frames.npy -o result.h5 [--cpu]
"""
import argparse, json, time
import numpy as np
from . import geometry, cpu, gpu
from .operator import Operator, build_operator


def cmd_build(a):
    if a.poni:
        ai = geometry.from_poni(a.poni, energy_keV=a.energy)
    else:
        ai = geometry.from_crystfel(a.geom, a.distance, a.energy, detector=a.detector)

    shape = tuple(ai.detector.shape)
    good = geometry.load_mask(a.mask, shape, true_is_good=not a.mask_true_is_bad) if a.mask else np.ones(shape, bool)
    t = time.perf_counter()
    op = build_operator(ai, good, q_range=a.q, nq=a.nq, nphi=a.nphi, pump_azimuth=a.pump_azimuth,
                        polarization=a.polarization)
    op.meta.update(source=a.poni or a.geom, mask=a.mask)
    op.save(a.out)
    print(f'operator saved to {a.out} ({time.perf_counter() - t:.1f} s):', json.dumps(op.meta))


def cmd_decompose(a):
    op = Operator.load(a.op)
    frames = np.load(a.frames, mmap_mode='r')
    use_gpu = gpu.available() and not a.cpu
    t = time.perf_counter()

    if use_gpu:
        S, eta = gpu.GpuDecomposer(op, kmax=a.kmax, mode=a.mode).decompose(frames)
    else:
        S, eta = cpu.decompose(frames, op, dynamic_mask=(a.mode == 'dynamic'))

    dt = time.perf_counter() - t
    import h5py

    with h5py.File(a.out, 'w') as f:
        f['q'] = op.q; f['iso'] = S[:, 0]; f['aniso'] = S[:, 1]

        if eta is not None:
            f['eta'] = eta

        f.attrs['device'] = 'gpu' if use_gpu else 'cpu'
        f.attrs['operator_meta'] = json.dumps(op.meta)

    print(f'{len(S)} frames on {"GPU" if use_gpu else "CPU"} in {dt:.2f} s -> {a.out}')


def main(argv=None):
    p = argparse.ArgumentParser(prog='isoaniso')
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build', help='build the operator from a PONI or CrystFEL geometry')
    g = b.add_mutually_exclusive_group(required=True)
    g.add_argument('--poni'); g.add_argument('--geom')
    b.add_argument('--distance', type=float, help='m (needed with --geom)')
    b.add_argument('--energy', type=float, help='keV (needed with --geom, optional with --poni)')
    b.add_argument('--detector', default='AGIPD1M')
    b.add_argument('--mask', help='.npy/.npz/.h5, True = good pixel')
    b.add_argument('--mask-true-is-bad', action='store_true')
    b.add_argument('--q', type=float, nargs=2, default=(1.5, 3.5), metavar=('QMIN', 'QMAX'))
    b.add_argument('--nq', type=int, default=1024); b.add_argument('--nphi', type=int, default=360)
    b.add_argument('--pump-azimuth', type=float, default=90.0, help='deg, azimuth of the pump polarization on the detector')
    b.add_argument('--polarization', type=float, default=0.99, help='pyFAI polarization_factor of the X-rays')
    b.add_argument('-o', '--out', default='operator.npz')
    d = sub.add_parser('decompose', help='ISO/ANISO of frames stored in a .npy file (n, ...)')
    d.add_argument('--op', required=True); d.add_argument('--frames', required=True)
    d.add_argument('--cpu', action='store_true', help='force CPU'); d.add_argument('--kmax', type=int, default=352)
    d.add_argument('--mode', choices=['cake', 'folded', 'dynamic'], default='cake',
                   help='dynamic = per-frame NaN mask (use when bad pixels change from frame to frame)')
    d.add_argument('-o', '--out', default='result.h5')
    a = p.parse_args(argv)

    if a.cmd == 'build' and a.geom and (a.distance is None or a.energy is None):
        p.error('--geom needs --distance and --energy')

    {'build': cmd_build, 'decompose': cmd_decompose}[a.cmd](a)


if __name__ == '__main__':
    main()
