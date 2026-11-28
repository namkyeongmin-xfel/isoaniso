"""
Detector geometry -> pyFAI AzimuthalIntegrator, from a PONI file or a CrystFEL .geom file.
"""
import numpy as np

HC_KEV_A = 12.398419843320026                                           # h*c in keV*A


def from_poni(path, energy_keV=None):
    """
    pyFAI PONI file (from pyFAI-calib2). energy_keV overrides the wavelength stored in the file.
    """
    import pyFAI
    ai = pyFAI.load(path)

    if energy_keV is not None:
        ai.wavelength = HC_KEV_A / energy_keV * 1e-10

    return ai


def from_crystfel(geom_file, distance_m, energy_keV, detector='AGIPD1M', offset=(0.0, 0.0)):
    """
    CrystFEL geometry (EuXFEL style) read with extra_geom.
    detector: name of the extra_geom class, e.g. 'AGIPD1M' -> AGIPD_1MGeometry.
    distance_m: sample-detector distance; offset: (x, y) shift of the whole detector in m.
    """
    import extra_geom

    try:
        from pyFAI.integrator.azimuthal import AzimuthalIntegrator
    except ImportError:                                                 # older pyFAI
        from pyFAI.azimuthalIntegrator import AzimuthalIntegrator

    names = {'AGIPD1M': 'AGIPD_1MGeometry', 'AGIPD500K': 'AGIPD_500K2GGeometry', 'LPD1M': 'LPD_1MGeometry',
             'DSSC1M': 'DSSC_1MGeometry', 'JUNGFRAU': 'JUNGFRAUGeometry'}
    cls = getattr(extra_geom, names.get(detector, detector))
    geom = cls.from_crystfel_geom(str(geom_file))

    if any(offset):
        geom = geom.offset(tuple(offset))

    return AzimuthalIntegrator(detector=geom.to_pyfai_detector(), dist=distance_m,
                               wavelength=HC_KEV_A / energy_keV * 1e-10)


def load_mask(path, shape=None, true_is_good=True):
    """
    Pixel mask from .npy/.npz/.h5. Returns a boolean array with True = good pixel.
    """
    path = str(path)

    if path.endswith('.npz'):
        z = np.load(path); m = z[z.files[0]]
    elif path.endswith(('.h5', '.hdf5')):
        import h5py

        with h5py.File(path, 'r') as f:
            key = next(k for k in ('good', 'mask', 'data') if k in f)
            m = f[key][()]
    else:
        m = np.load(path)

    m = np.asarray(m).astype(bool)

    if not true_is_good:
        m = ~m

    return m.reshape(shape) if shape is not None else m
