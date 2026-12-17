import minimint
import numpy as np
import os
import pytest
from minimint import utils as mm_utils


def test_small_install_v12():
    if os.environ.get('LOCAL_TESTING') is not None:
        pass
    else:
        minimint.download_and_prepare(feh_values=[-4, -3, -1, -.5, 0, .5],
                                      filters=['DECam', 'WISE'])
        minimint.download_and_prepare(feh_values=[-4, -3, -1, -.5, 0, .5],
                                      filters=['SkyMapper'],
                                      bc_only=True)


def test_run():
    ii = minimint.Interpolator(
        ['DECam_g', 'DECam_r', 'DECam_i', 'DECam_z', 'WISE_W1', 'SkyMapper_g'])
    ii(.9, 9, -3.3)
    ii(.9 + np.zeros(100), 9 + np.zeros(100), -3.3 + np.zeros(100))
    Nlarge = int(1.2e4)
    ii(.9 + np.zeros(Nlarge), 9 + np.zeros(Nlarge), -3.3 + np.zeros(Nlarge))


def test_filters():
    minimint.list_filters()


def test_grid_path_helper(tmp_path, monkeypatch):
    monkeypatch.setenv('MINIMINT_DATA_PATH', str(tmp_path))
    p = mm_utils.get_data_path_for_grid(mist_version='1.2', vvcrit=0.4)
    assert p.endswith(os.path.join('mist_v1.2', 'vvcrit0.4'))
    assert os.path.isdir(p)


def test_unsupported_version_rejected():
    with pytest.raises(ValueError):
        minimint.Interpolator(['DECam_g'], mist_version='9.9')


def test_mass_gap_filling():
    from minimint.mist_interpolator import grid1d_filler

    # Each contiguous gap has its own interpolation rule. The last three
    # missing points retain equal index steps despite unequal mass steps.
    masses = np.array([0.6, 0.65, 0.70, 0.71, 1.9, 1.95, 2.0, 2.1,
                       2.2, 2.5, 3.0, 4.0, 5.0])
    values = np.array([np.nan, 0, np.nan, 6, 10, np.nan, np.nan, 14,
                       np.nan, np.nan, np.nan, 22, np.nan])
    grid1d_filler(values, masses)
    expected = [np.nan, 0, 5, 6, 10, 11, 12, 14, 16, 18, 20, 22, np.nan]
    np.testing.assert_allclose(values, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize('afe_values', [[0.0], [0.0, 0.2]])
def test_prepare_mass_gaps(tmp_path, monkeypatch, afe_values):
    from minimint import mist_interpolator as mi

    # The 0.70 track is present at EEP 0 but ends before EEP 1.
    tab = dict(initial_mass=[0.65, 0.65, 0.70, 0.71, 0.71],
               EEP=[0, 1, 0, 0, 1], feh=[0.] * 5,
               star_age=10.**np.array([6., 6.1, 7., 6., 6.7]),
               log_L=[1., 1., 2., 3., 7.], log_Teff=[3.7] * 5,
               log_g=[4.] * 5, phase=[0.] * 5)
    tab = {k: np.tile(v, len(afe_values)) for k, v in tab.items()}
    tab['afe'] = np.repeat(afe_values, 5)
    monkeypatch.setattr(mi, 'read_grid', lambda _: tab)
    mi.prepare(str(tmp_path), outp_prefix=str(tmp_path), filters=(),
               mist_version='2.5' if len(afe_values) > 1 else '1.2')
    logl = np.load(tmp_path / mi.get_file('logl'))
    ages = np.load(tmp_path / mi.get_file('logage'))
    np.testing.assert_allclose(logl[..., 1, 0], 2.)
    np.testing.assert_allclose(logl[..., 1, 1], 6.)
    # Fill the log-age increment (0.6), preserving the actual starting age.
    np.testing.assert_allclose(ages[..., 1, 1], 7.6)


def test_v25_alpha_synthetic(tmp_path):
    from minimint.mist_interpolator import INTERP_NPZ, VALID_EEP_MAX_NPY, get_file
    from minimint.bolom import POINTS_NPY, FILT_NPY

    umass = np.array([0.8, 1.2, 1.6])
    ufeh = np.array([0.0, 0.5])
    uafe = np.array([0.4, 0.6])
    neep = 6

    shape = (len(ufeh), len(uafe), len(umass), neep)
    ii, jj, kk, ee = np.indices(shape)
    logage = 7.0 + 0.12 * ii + 0.08 * jj + 0.09 * kk + 0.15 * ee
    logteff = 3.6 + 0.02 * ii + 0.01 * jj + 0.03 * kk + 0.005 * ee
    logg = 4.7 - 0.05 * kk + 0.01 * ii + 0.01 * jj + 0.01 * ee
    logl = -0.1 + 0.2 * ii + 0.12 * jj + 0.2 * kk + 0.05 * ee
    phase = np.round(0.2 * ee).astype(np.int8)

    # Missing MIST 2.5 corner: feh=0.5, afe=0.6
    logage[1, 1, :, :] = np.nan
    logteff[1, 1, :, :] = np.nan
    logg[1, 1, :, :] = np.nan
    logl[1, 1, :, :] = np.nan
    phase = phase.astype(float)
    phase[1, 1, :, :] = np.nan
    # Mimic prepare()-time fill for the missing slab.
    logage[1, 1, :, :] = logage[1, 0, :, :]
    logteff[1, 1, :, :] = logteff[1, 0, :, :]
    logg[1, 1, :, :] = logg[1, 0, :, :]
    logl[1, 1, :, :] = logl[1, 0, :, :]
    phase[1, 1, :, :] = phase[1, 0, :, :]

    np.save(tmp_path / get_file('logage'), logage)
    np.save(tmp_path / get_file('logteff'), logteff)
    np.save(tmp_path / get_file('logg'), logg)
    np.save(tmp_path / get_file('logl'), logl)
    np.save(tmp_path / get_file('phase'),
            np.nan_to_num(phase, nan=-99).astype(np.int8))

    valid_eep_max = np.full((len(ufeh), len(uafe), len(umass)),
                            neep - 1,
                            dtype=np.int16)
    np.save(tmp_path / VALID_EEP_MAX_NPY, valid_eep_max)
    np.savez(tmp_path / INTERP_NPZ,
             umass=umass,
             ufeh=ufeh,
             uafe=uafe,
             neep=neep,
             grid_ndim=4,
             mist_version='2.5',
             vvcrit=0.4)

    u0 = np.array([3.50, 3.70, 3.90])
    u1 = np.array([3.50, 4.00, 5.00])
    u2 = np.array([0.0, 0.5])
    u3 = np.array([0.4, 0.6])
    u4 = np.array([0.0, 0.5, 1.0])
    g0, g1, g2, g3, g4 = np.meshgrid(u0, u1, u2, u3, u4, indexing='ij')
    vec = np.array(
        [g0.ravel(),
         g1.ravel(),
         g2.ravel(),
         g3.ravel(),
         g4.ravel()])
    bc = (0.5 * g0 + 0.2 * g1 + 0.3 * g2 + 0.4 * g3 + 0.1 * g4).ravel()
    np.save(tmp_path / POINTS_NPY, vec)
    np.save(tmp_path / (FILT_NPY % 'TEST_F'), bc)

    ii = minimint.Interpolator(['TEST_F'],
                               data_prefix=str(tmp_path),
                               interp_mode='cubic',
                               mist_version='2.5')
    out = ii(1.05, 7.7, 0.45, afe=0.55)
    assert np.isfinite(out['TEST_F'])
    assert np.isfinite(out['logl'])
    age = ii.isoInt.getLogAgeFromEEP(np.array([1.05]),
                                     np.array([2.4]),
                                     np.array([0.45]),
                                     afe=np.array([0.55]))
    assert np.isfinite(age[0])


def test_v25_tiny_download_prepare_and_run(tmp_path):

    def _has_finite_output(ii):
        for ifeh, feh in enumerate(ii.isoInt.ufeh):
            for iafe, afe in enumerate(ii.isoInt.uafe):
                for imass, mass in enumerate(ii.isoInt.umass):
                    max_eep = int(ii.isoInt.valid_eep_max[ifeh, iafe, imass])
                    if max_eep <= 1:
                        continue
                    for ieep in np.linspace(1,
                                            max_eep,
                                            num=min(8, max_eep),
                                            dtype=int):
                        logage = np.float64(ii.isoInt.logage_grid[ifeh, iafe,
                                                                  imass, ieep])
                        if not np.isfinite(logage):
                            continue
                        out = ii(np.float64(mass),
                                 logage,
                                 np.float64(feh),
                                 afe=np.float64(afe))
                        if (np.isfinite(out['DECam_g'])
                                and np.isfinite(out['DECam_r'])
                                and np.isfinite(out['logteff'])
                                and np.isfinite(out['logg'])
                                and np.isfinite(out['logl'])):
                            return True
        return False

    if os.environ.get('LOCAL_TESTING') is not None:
        data_prefix = os.environ.get('MINIMINT_DATA_PATH')
        try:
            ii_lin = minimint.Interpolator(['DECam_g', 'DECam_r'],
                                           data_prefix=data_prefix,
                                           mist_version='2.5',
                                           interp_mode='linear')
            ii_cub = minimint.Interpolator(['DECam_g', 'DECam_r'],
                                           data_prefix=data_prefix,
                                           mist_version='2.5',
                                           interp_mode='cubic')
        except FileNotFoundError:
            pytest.skip(
                'LOCAL_TESTING mode: reusing local data, but v2.5 grid is not available'
            )
    else:
        outdir = tmp_path / 'mist25_tiny'
        minimint.download_and_prepare(filters=['DECam'],
                                      outp_prefix=str(outdir),
                                      mist_version='2.5',
                                      vvcrit=0.4,
                                      feh_values=[0.0, 0.25, 0.5],
                                      afe_values=[0.2, 0.4, 0.6])
        minimint.download_and_prepare(filters=['WISE'],
                                      outp_prefix=str(outdir),
                                      mist_version='2.5',
                                      vvcrit=0.4,
                                      feh_values=[0.0, 0.25, 0.5],
                                      afe_values=[0.2, 0.4, 0.6],
                                      bc_only=True)
        ii_lin = minimint.Interpolator(['DECam_g', 'DECam_r'],
                                       data_prefix=str(outdir),
                                       mist_version='2.5',
                                       interp_mode='linear')
        ii_cub = minimint.Interpolator(['DECam_g', 'DECam_r'],
                                       data_prefix=str(outdir),
                                       mist_version='2.5',
                                       interp_mode='cubic')

    assert _has_finite_output(ii_lin)
    assert _has_finite_output(ii_cub)


def test_patch_known_bad_track_helper():
    from minimint.mist_interpolator import (_patch_known_bad_track,
                                            _is_substellar_lowmass_track)
    ufeh = np.array([-2.0, -1.5])
    uafe = np.array([0.0, 0.2, 0.4])
    umass = np.array([0.1, 0.15, 0.2])
    neep = 8
    g = np.zeros((len(ufeh), len(uafe), len(umass), neep)) + np.nan

    fi, ai0, ai2, ai4, mi = 0, 0, 1, 2, 0
    e = np.arange(neep, dtype=float)
    g[fi, ai0, mi, :] = 8.0 + 0.01 * e
    g[fi, ai4, mi, :] = 8.2 + 0.01 * e
    g[fi, ai2, mi, :] = np.nan
    # keep neighboring mass finite for fallback safety
    g[fi, ai2, mi + 1, :] = 8.1 + 0.01 * e

    changed = _patch_known_bad_track(g, ufeh, uafe, umass, 'logage')
    assert changed
    out = g[fi, ai2, mi, :]
    np.testing.assert_allclose(out, 8.1 + 0.01 * e, rtol=0, atol=1e-12)
    assert np.all(np.diff(out) >= 0)
    assert _is_substellar_lowmass_track('substellar', 0.1)
    assert not _is_substellar_lowmass_track('low-mass', 0.1)


def test_cubic_fallback_subset_indexing_regression():
    from minimint.mist_interpolator import TheoryInterpolator

    ti = TheoryInterpolator.__new__(TheoryInterpolator)
    ti.interp_mode = 'cubic'
    ti.grid_ndim = 3

    # 3 points in DD, but we'll evaluate only subset=[1,2].
    # Point 0 has very different linear coefficients so wrong local-index
    # mapping would contaminate results.
    DD = dict(
        wfeh_lin=np.array([[1.0, 0.0], [0.8, 0.2], [0.7, 0.3]]),
        ifehs_lin=np.array([[0, 1], [0, 1], [0, 1]], dtype=int),
        wmass_lin=np.array([[1.0, 0.0], [0.9, 0.1], [0.85, 0.15]]),
        imasses_lin=np.array([[0, 1], [0, 1], [0, 1]], dtype=int),
        wf=np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.7, 0.3, 0.0, 0.0],
            [0.6, 0.4, 0.0, 0.0],
        ]),
        ifehs=np.array([[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]], dtype=int),
        wm=np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.8, 0.2, 0.0, 0.0],
            [0.75, 0.25, 0.0, 0.0],
        ]),
        imasses=np.array([[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]],
                         dtype=int),
    )

    # Grid has one NaN in cubic footprint to force fallback.
    grid = np.zeros((4, 4, 1), dtype=float)
    grid[0, 0, 0] = 100.0
    grid[0, 1, 0] = 100.0
    grid[1, 0, 0] = 50.0
    grid[1, 1, 0] = 50.0
    grid[2, 2, 0] = np.nan

    subset = np.array([1, 2], dtype=int)
    ieep = np.array([0, 0], dtype=int)

    got = ti._eval_spatial_interp(grid,
                                  DD,
                                  ieep,
                                  subset=subset,
                                  use_cubic=True)
    exp = ti._eval_linear_interp(grid, DD, ieep, subset=subset)
    np.testing.assert_allclose(got, exp, rtol=0, atol=1e-12)


def test_example():

    filters = ['DECam_g', 'DECam_r', 'WISE_W1', 'WISE_W2']

    # Define interpolation object
    ii = minimint.Interpolator(filters)

    massgrid = 10**np.linspace(np.log10(0.1), np.log10(10), 10000)
    logagegrid = [7, 8, 9, 10]
    fehgrid = [-2, -1, 0]
    for feh in fehgrid:
        for lage in logagegrid:
            iso = ii(massgrid, lage, feh)
            x, y = (iso['DECam_g'] - iso['DECam_r'], iso['DECam_r'])
            mass = ii.getMaxMass(lage, feh)
            massMS = ii.getMaxMassMS(lage, feh)
            assert (massMS < mass)
            assert (np.isfinite(ii(mass, lage, feh)['DECam_g']))
            assert (not np.isfinite(ii(mass + 1e-6, lage, feh)['DECam_g']))

    for feh in fehgrid:
        for lage in logagegrid:
            iso = ii(massgrid, lage, feh)
            x, y = (iso['WISE_W1'] - iso['WISE_W1'], iso['WISE_W2'])
            del x, y

    # Compute the evolutionary track

    lagegrid = np.linspace(5, 10.1, 100000)

    mass = 1.04
    iso1 = ii(mass, lagegrid, -1)
    mass = 5.04
    iso2 = ii(mass, lagegrid, -1)
    (iso1['DECam_g'] - iso1['DECam_r'], iso1['DECam_r'])
    (iso2['DECam_g'] - iso2['DECam_r'], iso2['DECam_r'])

    lagegrid = np.linspace(5, 10., 50000)
    mass = 1.04
    iso1 = ii(mass, lagegrid, -1)
    (iso1['logteff'], iso1['logl'])

    # check high metallicity edge
    mass = 0.5
    logagegrid = [7, 8, 9, 10]
    for lage in logagegrid:
        for feh in [-3.85, .45]:
            iso = ii(mass, lage, feh)
            assert (np.isfinite(iso['DECam_g']))

    ii.isoInt.getLogAgeFromEEP(1, 140, -1, True)


@pytest.fixture(scope='module')
def cubic_interp():
    return minimint.Interpolator(['DECam_g'], interp_mode='cubic')


def test_cubic_age_eep_monotonic(cubic_interp):
    ii = cubic_interp
    eep = np.arange(0, ii.isoInt.neep - 1, 4, dtype=float)
    cases = [(0.9, -2.0), (1.1, -1.0), (1.5, -0.5)]
    for mass, feh in cases:
        ages = ii.isoInt.getLogAgeFromEEP(np.full_like(eep, mass), eep,
                                          np.full_like(eep, feh))
        good = np.isfinite(ages)
        # Age as a function of EEP must stay monotonic for binary search.
        diff = np.diff(ages[good])
        assert np.min(diff) >= -1e-10


def test_cubic_getmaxmass_boundary_consistency(cubic_interp):
    ii = cubic_interp
    cases = [(-3.5, 8.033333333333333), (-2.0, 9.0), (-1.0, 10.0), (0.0, 9.5)]
    for feh, lage in cases:
        mass = ii.getMaxMass(lage, feh)
        assert np.isfinite(ii(mass, lage, feh)['DECam_g'])
        if mass < ii.isoInt.umass[-1] - 1e-8:
            assert (not ii.isoInt._isvalid(mass + 1e-4, lage, feh))


def test_numba_dispatch_parity():
    rng = np.random.default_rng(12345)
    has_numba_orig = mm_utils.HAS_NUMBA
    try:
        # 2D kernel parity (2x2 path)
        n = 256
        grid2 = rng.normal(size=(7, 9, 11))
        ie = rng.integers(0, 11, size=n)
        i0 = rng.integers(0, 7, size=(n, 2))
        i1 = rng.integers(0, 9, size=(n, 2))
        w0 = rng.random((n, 2))
        w1 = rng.random((n, 2))
        w0 /= w0.sum(axis=1, keepdims=True)
        w1 /= w1.sum(axis=1, keepdims=True)

        mm_utils.HAS_NUMBA = False
        y_np = mm_utils._interpolator_2d(grid2, w0, i0, w1, i1, ie)
        mm_utils.HAS_NUMBA = True
        y_nb = mm_utils._interpolator_2d(grid2, w0, i0, w1, i1, ie)
        np.testing.assert_allclose(y_np, y_nb, rtol=1e-12, atol=1e-12)

        # 2D kernel parity (4x4 path)
        i0 = rng.integers(0, 7, size=(n, 4))
        i1 = rng.integers(0, 9, size=(n, 4))
        w0 = rng.random((n, 4))
        w1 = rng.random((n, 4))
        w0 /= w0.sum(axis=1, keepdims=True)
        w1 /= w1.sum(axis=1, keepdims=True)

        mm_utils.HAS_NUMBA = False
        y_np = mm_utils._interpolator_2d(grid2, w0, i0, w1, i1, ie)
        mm_utils.HAS_NUMBA = True
        y_nb = mm_utils._interpolator_2d(grid2, w0, i0, w1, i1, ie)
        np.testing.assert_allclose(y_np, y_nb, rtol=1e-12, atol=1e-12)

        # 4D kernel parity
        grid4 = rng.normal(size=(6, 7, 8, 5))
        i0 = rng.integers(0, 6, size=(n, 4))
        i1 = rng.integers(0, 7, size=(n, 4))
        i2 = rng.integers(0, 8, size=(n, 4))
        i3 = rng.integers(0, 5, size=(n, 4))
        w0 = rng.random((n, 4))
        w1 = rng.random((n, 4))
        w2 = rng.random((n, 4))
        w3 = rng.random((n, 4))
        w0 /= w0.sum(axis=1, keepdims=True)
        w1 /= w1.sum(axis=1, keepdims=True)
        w2 /= w2.sum(axis=1, keepdims=True)
        w3 /= w3.sum(axis=1, keepdims=True)

        mm_utils.HAS_NUMBA = False
        y_np = mm_utils._interpolator_4d(grid4, w0, i0, w1, i1, w2, i2, w3, i3)
        mm_utils.HAS_NUMBA = True
        y_nb = mm_utils._interpolator_4d(grid4, w0, i0, w1, i1, w2, i2, w3, i3)
        np.testing.assert_allclose(y_np, y_nb, rtol=1e-12, atol=1e-12)

        # 5D kernel parity
        grid5 = rng.normal(size=(6, 7, 8, 5, 4))
        i0 = rng.integers(0, 6, size=(n, 4))
        i1 = rng.integers(0, 7, size=(n, 4))
        i2 = rng.integers(0, 8, size=(n, 4))
        i3 = rng.integers(0, 5, size=(n, 4))
        i4 = rng.integers(0, 4, size=(n, 4))
        w0 = rng.random((n, 4))
        w1 = rng.random((n, 4))
        w2 = rng.random((n, 4))
        w3 = rng.random((n, 4))
        w4 = rng.random((n, 4))
        w0 /= w0.sum(axis=1, keepdims=True)
        w1 /= w1.sum(axis=1, keepdims=True)
        w2 /= w2.sum(axis=1, keepdims=True)
        w3 /= w3.sum(axis=1, keepdims=True)
        w4 /= w4.sum(axis=1, keepdims=True)

        mm_utils.HAS_NUMBA = False
        y_np = mm_utils._interpolator_5d(grid5, w0, i0, w1, i1, w2, i2, w3, i3,
                                         w4, i4)
        mm_utils.HAS_NUMBA = True
        y_nb = mm_utils._interpolator_5d(grid5, w0, i0, w1, i1, w2, i2, w3, i3,
                                         w4, i4)
        np.testing.assert_allclose(y_np, y_nb, rtol=1e-12, atol=1e-12)

        # 3D-eep kernel parity
        grid3e = rng.normal(size=(6, 7, 8, 11))
        ie = rng.integers(0, 11, size=n)
        i0 = rng.integers(0, 6, size=(n, 4))
        i1 = rng.integers(0, 7, size=(n, 4))
        i2 = rng.integers(0, 8, size=(n, 4))
        w0 = rng.random((n, 4))
        w1 = rng.random((n, 4))
        w2 = rng.random((n, 4))
        w0 /= w0.sum(axis=1, keepdims=True)
        w1 /= w1.sum(axis=1, keepdims=True)
        w2 /= w2.sum(axis=1, keepdims=True)

        mm_utils.HAS_NUMBA = False
        y_np = mm_utils._interpolator_3d_eep(grid3e, w0, i0, w1, i1, w2, i2,
                                             ie)
        mm_utils.HAS_NUMBA = True
        y_nb = mm_utils._interpolator_3d_eep(grid3e, w0, i0, w1, i1, w2, i2,
                                             ie)
        np.testing.assert_allclose(y_np, y_nb, rtol=1e-12, atol=1e-12)

        # Tricubic kernel parity
        grid3 = rng.normal(size=(6, 7, 13))
        ifehs = rng.integers(0, 6, size=(n, 4))
        imasses = rng.integers(0, 7, size=(n, 4))
        ieeps = rng.integers(0, 13, size=(n, 4))
        wf = rng.random((n, 4))
        wm = rng.random((n, 4))
        we = rng.random((n, 4))
        wf /= wf.sum(axis=1, keepdims=True)
        wm /= wm.sum(axis=1, keepdims=True)
        we /= we.sum(axis=1, keepdims=True)

        mm_utils.HAS_NUMBA = False
        y_np = mm_utils._interpolator_tricubic(grid3, wf, ifehs, wm, imasses,
                                               we, ieeps)
        mm_utils.HAS_NUMBA = True
        y_nb = mm_utils._interpolator_tricubic(grid3, wf, ifehs, wm, imasses,
                                               we, ieeps)
        np.testing.assert_allclose(y_np, y_nb, rtol=1e-12, atol=1e-12)

        # End-to-end parity (small sample)
        ii = minimint.Interpolator(['DECam_g', 'DECam_r'], interp_mode='cubic')
        m = np.linspace(0.1, 1.2, 400)
        a = np.full_like(m, 7.0)
        f = np.zeros_like(m)

        mm_utils.HAS_NUMBA = False
        out_np = ii(m, a, f)
        mm_utils.HAS_NUMBA = True
        out_nb = ii(m, a, f)

        for k in ['logg', 'logteff', 'logl', 'phase', 'DECam_g', 'DECam_r']:
            np.testing.assert_allclose(out_np[k],
                                       out_nb[k],
                                       rtol=1e-10,
                                       atol=1e-10,
                                       equal_nan=True)
    finally:
        mm_utils.HAS_NUMBA = has_numba_orig
