"""
Online ISO/ANISO from a Karabo bridge stream (EuXFEL), one GPU.

Threads:  N receivers (Karabo bridge REQ clients) -> bounded queue -> GPU loop -> writer thread (HDF5)
Receivers deserialize each train and copy it into a reusable (optionally pinned) host buffer, so receiving,
GPU work and saving overlap. The queue is bounded: if the GPU falls behind, receivers wait (no silent drops).

Saving:
  --outdir DIR : follows the DAQ run control. While a run is "acquiring", results go to DIR/r<run>/iso_aniso.h5
                 (one file per run, appended if it exists); nothing is saved between runs.
  --save FILE  : everything into one file.
Saved per frame: iso, aniso, eta, train_id, pulse_id; per train: train_id, first frame, frame count, delay stage.

Transfer type (--dtype): float32 (default), float16 or uint8 photon counts (--scale = value of one photon in the
units of the stream, e.g. 9.055 for AGIPD CORR data in keV). The GPU copy takes half or a quarter of the time;
float16 gives practically the same result as float32, and uint8 is meant for live monitoring of weak scattering
(few photons per pixel). If the stream does not already deliver this type, the receivers convert each train on the CPU.

Example:
  python online/bridge_client.py --endpoint tcp://exflong104-ib:55555 --op operator.npz --outdir /gpfs/.../usr/iso_aniso --pin
"""
import argparse, json, queue, re, sys, threading, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isoaniso import Operator, gpu

MOD = re.compile(r'/(?:CORR|DET)/(\d+)CH')
CONTROL_SOURCE = 'SPB_DAQ_DATA/DM/RUN_CONTROL'


def scalar(x):
    a = np.asarray(x)

    if a.size == 0:
        return None

    v = a.reshape(-1)[0]

    if isinstance(v, (bytes, np.bytes_)):
        v = v.decode()

    return v.item() if hasattr(v, 'item') else v


def find_image(data, modshape=(512, 128), nmod=16):
    """
    Detector images in a bridge message: one stacked source, or nmod module sources.
    Returns kind, images, pulse ids (or None), and whether the modules are transposed (fast, slow).
    """
    shapes = {tuple(modshape): False, tuple(modshape[::-1]): True}
    mods, pids = {}, None

    for src, d in data.items():
        v = d.get('image.data')

        if not isinstance(v, np.ndarray) or v.shape[-2:] not in shapes:
            continue

        if v.ndim == 4:
            return 'stacked', v, d.get('image.pulseId'), shapes[v.shape[-2:]]

        m = MOD.search(src)

        if m and v.ndim == 3:
            mods[int(m.group(1))] = v
            pids = d.get('image.pulseId', pids)

    if len(mods) == nmod:
        return 'modules', mods, pids, shapes[next(iter(mods.values())).shape[-2:]]

    raise KeyError('no detector image.data in sources ' + str(list(data)))


def pulse_ids(pid, K):
    """
    Pulse ids as one number per frame (the stacked source repeats them per module).
    """
    if pid is None:
        return np.full(K, -1, np.int64)

    p = np.asarray(pid)

    if p.ndim == 2:
        p = p[:, 0] if p.shape[0] == K else p[0]

    return p.reshape(-1)[:K].astype(np.int64)


def run_control(data):
    """
    (run number, state) from the DAQ run-control device, or (None, None) if not in the stream.
    """
    c = data.get(CONTROL_SOURCE)

    if c is None:
        return None, None

    run = next((scalar(c[k]) for k in ('runNumber', 'runNumber.value') if k in c), None)
    state = next((scalar(c[k]) for k in ('state', 'state.value') if k in c), None)

    return run, (str(state).strip().lower() if state is not None else None)


def alternate_pairs(Kp):
    """
    Placeholder pairing ON = frame 2i, OFF = frame 2i+1. Replace with the laser pulse pattern of the experiment.
    """
    i = np.arange(Kp // 2)
    return 2 * i, 2 * i + 1


class Writer(threading.Thread):
    """
    Appends results to HDF5; with outdir, opens/closes one file per acquiring run.
    """
    def __init__(self, a, q):
        super().__init__(daemon=True)
        self.a, self.q, self.nq = a, q, len(q)
        self.inbox = queue.Queue(maxsize=a.zring)
        self.f, self.run_no, self.trains, self.error = None, None, 0, ''


    def open(self, path):
        import h5py
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        f = h5py.File(path, 'a')
        nq = self.nq

        if 'q' not in f:
            f['q'] = self.q

            for name in ('iso', 'aniso'):
                f.create_dataset(name, shape=(0, nq), maxshape=(None, nq), chunks=(352, nq), dtype='f4')

            f.create_dataset('eta', shape=(0,), maxshape=(None,), chunks=(4096,), dtype='f4')

            for name in ('train_id', 'pulse_id'):
                f.create_dataset(name, shape=(0,), maxshape=(None,), chunks=(4096,), dtype='i8')

            g = f.create_group('trains')

            for name, dt in (('train_id', 'i8'), ('start', 'i8'), ('count', 'i8'), ('delay', 'f8')):
                g.create_dataset(name, shape=(0,), maxshape=(None,), chunks=(1024,), dtype=dt)
        elif not np.allclose(f['q'][()], self.q):
            raise RuntimeError(f'q grid in {path} differs from the operator')

        print('SAVE START', path, 'existing frames', f['iso'].shape[0], flush=True)
        self.f = f


    def close(self):
        if self.f is not None:
            print('SAVE END', self.f.filename, 'frames', self.f['iso'].shape[0], flush=True)
            self.f.close(); self.f = None; self.run_no = None


    def append(self, z, tid, pid, delay):
        f, n, nq = self.f, len(z), self.nq
        s = f['iso'].shape[0]

        for name, x in (('eta', z[:, 0]), ('iso', z[:, 1:1 + nq]), ('aniso', z[:, 1 + nq:1 + 2 * nq]),
                        ('train_id', np.full(n, tid)), ('pulse_id', pid)):
            ds = f[name]; ds.resize(s + n, axis=0); ds[s:s + n] = x
        g = f['trains']; j = g['train_id'].shape[0]

        for name, x in (('train_id', tid), ('start', s), ('count', n), ('delay', delay)):
            g[name].resize(j + 1, axis=0); g[name][j] = x

        self.trains += 1

        if self.trains % self.a.flush_every == 0:
            f.flush()


    def run(self):
        try:
            if self.a.save:
                self.open(self.a.save)

            while True:
                item = self.inbox.get()

                if item is None:
                    break

                z, ring_slot, release, tid, pid, delay, run_no, state = item

                if self.a.outdir and state is not None:
                    if state == 'acquiring' and run_no is not None and run_no != self.run_no:
                        self.close(); self.open(Path(self.a.outdir) / f'r{int(run_no):04d}' / 'iso_aniso.h5'); self.run_no = run_no
                    elif state != 'acquiring':
                        self.close()

                if self.f is not None:
                    self.append(z, tid, pid, delay)

                release(ring_slot)
        except Exception as e:
            self.error = f'{type(e).__name__}: {e}'
        finally:
            self.close()


def run(a, make_client=None):
    from numba import cuda
    op = Operator.load(a.op)
    nmod, (ns, nf) = a.nmod, a.modshape
    dt = gpu.DTYPES[a.dtype]
    decs = {False: gpu.GpuDecomposer(op, kmax=a.kmax, mode=a.mode, dtype=a.dtype, scale=a.scale)}   # transposed: on demand
    npix, stride = op.npix, decs[False].stride
    # host staging buffers, reused for every train
    pool = queue.Queue()

    for _ in range(a.qdepth + a.nrecv + 1):
        buf = cuda.pinned_array(a.kmax * npix, dt) if a.pin else np.empty(a.kmax * npix, dt)
        buf.fill(0)                                                      # touch pages before the first train
        pool.put(buf)

    # ring of pinned result buffers, so the GPU never waits for the disk
    zfree, zring = queue.Queue(), []

    for i in range(a.zring):
        zring.append(cuda.pinned_array((a.kmax, stride), np.float32)); zfree.put(i)
    w = Writer(a, op.q); w.start()
    stop, errors = threading.Event(), []
    q = queue.Queue(maxsize=a.qdepth)
    eps = a.endpoint.split(',')

    if make_client is None:
        from karabo_bridge import Client
        make_client = lambda ep: Client(ep, sock='REQ', timeout=a.timeout)


    def put(dst, x):
        if dt is np.float32 or x.dtype == dt:
            np.copyto(dst, x, casting='unsafe')
        else:
            dst[...] = gpu.to_transfer(x, a.dtype, a.scale)                 # CPU conversion (stream sends another type)


    def receiver(rid):
        try:
            c = make_client(eps[rid % len(eps)])

            while not stop.is_set():
                data, meta = c.next()
                tid = next((scalar(m['timestamp.tid']) for m in (meta or {}).values()
                            if isinstance(m, dict) and 'timestamp.tid' in m), -1)
                run_no, state = run_control(data)
                d = data.get(a.delay_source, {})
                delay = float(scalar(d[a.delay_key])) if a.delay_key in d else np.nan
                kind, obj, pid, transposed = find_image(data, (ns, nf), nmod)
                buf = pool.get()

                if kind == 'stacked':
                    if obj.shape[1] == nmod and obj.shape[0] != nmod:
                        layout, Kp = 0, obj.shape[0]                    # (frame, module, ...)
                    elif obj.shape[0] == nmod:
                        layout, Kp = 1, obj.shape[1]                    # (module, frame, ...)
                    else:
                        raise ValueError(f'unexpected image shape {obj.shape}')

                    assert Kp <= a.kmax, (Kp, a.kmax)
                    put(buf[:Kp * npix], obj.reshape(-1))
                else:
                    Kp, layout = next(iter(obj.values())).shape[0], 0
                    assert Kp <= a.kmax, (Kp, a.kmax)
                    v4 = buf[:Kp * npix].reshape(Kp, nmod, -1)

                    for m, x in obj.items():
                        put(v4[:, m], x.reshape(Kp, -1))

                item = (int(tid), buf, Kp, layout, transposed, pulse_ids(pid, Kp), delay, run_no, state)

                while not stop.is_set():
                    try:
                        q.put(item, timeout=0.5); break
                    except queue.Full:
                        pass                                             # backpressure: wait for the GPU
        except Exception as e:
            if not stop.is_set():
                errors.append(f'receiver {rid}: {type(e).__name__}: {e}')


    for i in range(a.nrecv):
        threading.Thread(target=receiver, args=(i,), daemon=True).start()

    t0, n, nframes = time.perf_counter(), 0, 0

    try:
        while a.ntrains <= 0 or n < a.ntrains:
            try:
                tid, buf, Kp, layout, transposed, pid, delay, run_no, state = q.get(timeout=1.0)
            except queue.Empty:
                if errors:
                    raise RuntimeError('; '.join(errors))

                continue

            if transposed not in decs:
                decs[transposed] = gpu.GpuDecomposer(op.module_transposed(nmod, ns, nf), kmax=a.kmax, mode=a.mode,
                                                     dtype=a.dtype, scale=a.scale)

            dec = decs[transposed]
            dec.run(buf, Kp, layout=layout, modpix=ns * nf)
            pool.put(buf)                                                # buffer can be refilled once copied to the GPU

            if a.live:
                on, off = alternate_pairs(Kp)

                if len(on):
                    dec.accumulate_pairs(on, off)

            slot = zfree.get()                                           # waits only if the writer falls behind
            dec.d_z[:Kp].copy_to_host(zring[slot][:Kp])
            cuda.synchronize()

            if w.error:
                raise RuntimeError('writer: ' + w.error)

            w.inbox.put((zring[slot][:Kp], slot, zfree.put, tid, pid, delay, run_no, state))
            n += 1; nframes += Kp

            if n % a.report_every == 0:
                print(f'{n} trains, {nframes / (time.perf_counter() - t0):.0f} frames/s, run {run_no} {state}', flush=True)

                if a.live:
                    np.save(a.live, dec.live_curve())                    # running ON-OFF sum for a live plot
    except KeyboardInterrupt:
        print('STOP', flush=True)
    finally:
        stop.set(); w.inbox.put(None); w.join()

    dt = time.perf_counter() - t0
    summary = dict(trains=n, frames=nframes, seconds=dt, trains_per_s=n / dt if dt else 0, saved_trains=w.trains)
    print(json.dumps(summary), flush=True)

    return summary


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--endpoint', required=True, help='bridge endpoint, or comma-separated list (round-robin over receivers)')
    p.add_argument('--op', required=True, help='operator .npz from "isoaniso build"')
    p.add_argument('--mode', choices=['dynamic', 'cake', 'folded'], default='dynamic',
                   help='dynamic = per-frame NaN mask (safe for corrected AGIPD data); cake/folded = static mask, faster')
    p.add_argument('--nrecv', type=int, default=2); p.add_argument('--qdepth', type=int, default=2)
    p.add_argument('--kmax', type=int, default=352, help='max frames per train')
    p.add_argument('--dtype', choices=['float32', 'float16', 'uint8'], default='float32',
                   help='type of the images copied to the GPU (float16/uint8: shorter transfer, see module doc)')
    p.add_argument('--scale', type=float, default=1.0, help='value of one count for --dtype uint8 (e.g. 9.055 keV)')
    p.add_argument('--nmod', type=int, default=16, help='detector modules (AGIPD1M = 16)')
    p.add_argument('--modshape', type=int, nargs=2, default=(512, 128), help='module shape (slow, fast) of the operator')
    p.add_argument('--pin', action='store_true', help='pinned host buffers (faster H2D)')
    p.add_argument('--ntrains', type=int, default=0, help='stop after N trains (0 = run until Ctrl-C)')
    p.add_argument('--outdir', default='', help='one HDF5 file per acquiring run (follows DAQ run control)')
    p.add_argument('--save', default='', help='single HDF5 file for all results')
    p.add_argument('--delay-source', default='SPB_IRU_LIC/MDL/OPT_DLY_Z')
    p.add_argument('--delay-key', default='actualPosition.value')
    p.add_argument('--live', default='', help='.npy file updated with the running ON-OFF curve')
    p.add_argument('--zring', type=int, default=8); p.add_argument('--flush-every', type=int, default=10)
    p.add_argument('--report-every', type=int, default=50); p.add_argument('--timeout', type=float, default=180.0)

    return p.parse_args(argv)


if __name__ == '__main__':
    run(parse())
