# isoaniso

Fast isotropic/anisotropic (ISO/ANISO, P0/P2) decomposition of 2D X-ray scattering images, fast enough for online
analysis at megahertz-repetition-rate XFELs (European XFEL, AGIPD).

For every frame the image is binned into a (q, φ) cake and, at each q, fitted with
I(q, φ) = S0(q) + S2(q) P2(cos θ), where θ is the angle between q and the pump-laser polarization.
S0 is the isotropic and S2 the anisotropic signal.

The binning and the fit are written as one sparse operator that is built once per geometry and mask and then reused.
On a GPU a whole train (up to 352 frames) is processed with one sparse matrix product, so a single GPU keeps up with
the full EuXFEL image rate.

## Install

```bash
conda env create -f environment.yml      # or: pip install -e .
conda activate isoaniso
```

The GPU path needs an NVIDIA GPU, CUDA and Numba. Without a GPU, the same functions run on the CPU (NumPy/SciPy, FP64).

## Quick start

```bash
python examples/quickstart.py            # synthetic detector, no data needed
```

With your own data:

```bash
# 1. build the operator once (PONI from pyFAI-calib2, or a CrystFEL .geom file)
isoaniso build --poni detector.poni --mask good.npy --q 1.5 3.5 --nq 1024 --nphi 360 -o operator.npz
isoaniso build --geom agipd.geom --distance 0.1235 --energy 9.3 --mask good.npy -o operator.npz
# 2. decompose frames stored as an (n, ...) .npy array
isoaniso decompose --op operator.npz --frames frames.npy -o result.h5
```

In Python:

```python
from isoaniso import geometry, build_operator, Operator, decompose
ai = geometry.from_poni('detector.poni')
op = build_operator(ai, good, q_range=(1.5, 3.5), nq=1024, nphi=360, pump_azimuth=90.0)
S, eta = decompose(frames, op)           # S[:, 0] = ISO(q), S[:, 1] = ANISO(q), eta = frame normalization
```

## Online use at EuXFEL

`online/bridge_client.py` reads corrected AGIPD trains from a Karabo bridge and processes them on one GPU.
Receiving, GPU work and saving run in parallel threads.

```bash
python online/bridge_client.py --endpoint tcp://<host>:<port> --op operator.npz --pin --outdir <usr>/iso_aniso
```

- With `--outdir` the client follows the DAQ run control: while a run is acquiring, results go to
  `<outdir>/r<run>/iso_aniso.h5`. Each file holds per-frame `iso`, `aniso`, `eta`, `train_id` and `pulse_id`, and
  per-train delay-stage positions (`trains/`). Use `--save file.h5` to write everything into one file instead.
- `--mode dynamic` (default) removes the NaN pixels of each frame from both the bin sums and the bin normalization,
  so per-cell bad pixels of corrected AGIPD data do not bias the result. `--mode cake` is faster when the static mask
  already covers all bad pixels.
- Modules delivered as (fast, slow) instead of (slow, fast) are detected and handled automatically.
- `--dtype float16` or `--dtype uint8 --scale <one photon>` sends the images to the GPU as half-precision values or
  as 8-bit photon counts, which halves or quarters the host-to-GPU copy, usually the longest step. See *Transfer types*.
- `--live live.npy` keeps a running ON-OFF curve. The pairing in `alternate_pairs()` is a placeholder
  (frame 2i = ON, 2i+1 = OFF). Replace it with the laser pulse pattern of your experiment.

## Parameters

| parameter | meaning |
|---|---|
| `q_range`, `nq`, `nphi` | radial range (1/Å) and number of q and φ bins of the cake |
| `pump_azimuth` | azimuth (deg, pyFAI χ convention) of the pump polarization on the detector |
| `polarization` | pyFAI `polarization_factor` of the X-ray beam |
| `good` | pixel mask, True = use the pixel |
| `mode` | `cake`: bin sums → normalized cake → fit. `folded`: fit applied to the bin sums with weights R/den (same result, one step fewer). `dynamic`: per-frame NaN mask, fit on the bins left in each frame |

## Precision

The GPU path uses FP32. The tests compare it with the FP64 CPU path (relative error < 1e-5).
In `cake`/`folded` modes NaN and inf pixels are set to zero, so they must be in the static mask; `dynamic` mode
excludes them frame by frame.

## Transfer types

The images can be copied to the GPU in three types; the GPU converts them to FP32 before any arithmetic.

| `dtype` | bytes/pixel | values | change of the result |
|---|---|---|---|
| `float32` (default) | 4 | as delivered | none |
| `float16` | 2 | relative rounding ≤ 4.9e-4, \|x\| ≤ 65504 (larger values become inf and are treated as bad pixels) | small, far below the shot noise of weak scatterers |
| `uint8` | 1 | photon counts `q = clip(rint(x / scale), 0, 255)`, the GPU uses `q * scale` | the rounding to whole photons; meant for live monitoring of weak scattering (a few tens of photons per pixel at most) |

For corrected AGIPD data in keV at 9.3 keV, `scale` is the measured one-photon value (e.g. 9.055).
`gpu.to_transfer(frames, dtype, scale)` gives the transfer form on the CPU; `GpuDecomposer(..., dtype=, scale=)` and
`bridge_client.py --dtype --scale` use it. With water data from EuXFEL, float16 changed the accumulated ANISO curve
by about 6e-4 of its statistical error and 8-bit counts by about 0.2.

## Tests

```bash
pytest tests
```

Without a GPU, the CUDA kernels run in Numba's CUDA simulator, so the GPU code is tested on any machine (slowly).
The online end-to-end test is skipped in the simulator unless `ISOANISO_SLOW_TESTS=1`.

## Layout

```
isoaniso/geometry.py   PONI / CrystFEL geometry -> pyFAI integrator, mask loading
isoaniso/operator.py   operator construction (B, den, R, normalization row), save/load
isoaniso/cpu.py        CPU reference (FP64)
isoaniso/gpu.py        CUDA kernels and GpuDecomposer (FP32 arithmetic, one train per call; FP32/FP16/uint8 transfer)
isoaniso/cli.py        command line tools
online/                Karabo bridge client for online analysis
examples/              quick start
tests/                 correctness tests (pyFAI agreement, signal recovery, GPU vs CPU)
```

## Citation

If you use this code, please cite the paper and the archived version of the software (see `CITATION.cff`).

## License

MIT, see `LICENSE`.
