"""Solving the columns a block at a time gives the same answer, bit for bit.

n_col_block bounds the working memory of a solve: the gas optics, the clouds and the
transport scratch are that many columns wide instead of ncol, and each block is
gathered from the whole inputs and its fluxes put back. Every column is still solved
by the same arithmetic in the same order of g-points, so nothing may change, not even
in the last bit -- and in the ray tracers the scene a g-point is traced through is the
same scene, built a block at a time, so the photons take the same paths too.

The atmosphere is the RCEMIP sounding with every column made different from the
others, so that a column put back in the wrong place, or read from the wrong one,
shows. The block sizes divide the columns, do not divide them, and are 1.
"""
import os

import numpy as np
import pytest

DATA = os.path.join(os.path.dirname(__file__), '..', 'extern', 'rrtmgp-data')
CASES = os.path.join(os.path.dirname(__file__), '..', 'cases')

NX, NY, NLAY = 6, 5, 64
BLOCKS = (10, 7, 1)

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(DATA, 'rrtmgp-gas-lw-g256.nc')),
    reason='rrtmgp-data submodule not checked out')


@pytest.fixture(scope='module')
def case(rte3d, tmp_path_factory):
    """The perturbed atmosphere, and each band's k-distribution, gases and clouds."""
    import sys

    sys.path.insert(0, CASES)
    import make_input
    import run_case

    from rte3d.case import gpoint_bands, make_gas_concs, read_case
    from rte3d.kdist import read_cloud_optics, read_kdist

    path = make_input.make_input(
        str(tmp_path_factory.mktemp('blocking')/'input.nc'),
        nx=NX, ny=NY, nlay=NLAY, clouds=True)
    atm = read_case(path)

    rng = np.random.default_rng(3)
    ncol = atm['ncol']

    def vary(a, amplitude):
        return np.ascontiguousarray(a*(1.0 + amplitude*rng.uniform(-1.0, 1.0, a.shape)))

    atm['tlay'] = vary(atm['tlay'], 0.01)
    atm['tlev'] = vary(atm['tlev'], 0.01)
    atm['tsfc'] = vary(atm['tsfc'], 0.01)
    atm['gases']['h2o'] = vary(atm['gases']['h2o'], 0.2)
    atm['gases']['o3'] = vary(atm['gases']['o3'], 0.2)

    # Clouds in some columns and not in others, of varying water path.
    cloudy = rng.uniform(size=ncol) < 0.6
    atm['lwp'] = np.ascontiguousarray(atm['lwp']*cloudy*rng.uniform(0.5, 2.0, ncol))
    atm['iwp'] = np.ascontiguousarray(atm['iwp']*cloudy*rng.uniform(0.5, 2.0, ncol))

    files = dict(run_case.FILES)
    bands = {}
    for band in ('lw', 'sw'):
        files[f'gas_{band}'] = run_case.coefficients(f'gas_{band}', files)
        files[f'cloud_{band}'] = run_case.coefficients(f'cloud_{band}', files)

        f = read_kdist(files[f'gas_{band}'])
        gas_concs = make_gas_concs(rte3d, atm, f['gas_names'])
        bands[band] = dict(
            kdist=rte3d.load_kdist(f, gas_concs),
            gas_concs=gas_concs,
            gpt_band=gpoint_bands(f),
            cloud_optics=rte3d.load_cloud_optics(
                read_cloud_optics(files[f'cloud_{band}']), files['icergh']))

    return atm, bands


def clouds(b, atm):
    return dict(cloud_optics=b['cloud_optics'], clwp=atm['lwp'], ciwp=atm['iwp'],
                reliq=atm['rel'], dgice=atm['dei'])


def assert_same(ref, out):
    assert ref.keys() == out.keys()
    for name in ref:
        if name == 'solve_time':
            continue
        np.testing.assert_array_equal(np.asarray(out[name]), np.asarray(ref[name]),
                                      err_msg=name)


def lumped_grid(atm):
    """The case's grid cut to a box lower than the atmosphere, so that the layers above
    are lumped into its top cell."""
    grid = dict(atm['grid'])
    grid['nz'] = 40
    grid['z_lev'] = np.ascontiguousarray(grid['z_lev'][:41])
    grid['kn_z'] = 8
    return grid


@pytest.mark.parametrize('scattering, byband, jacobian, col_dry', [
    (False, False, False, False),
    (False, True, True, False),
    (True, True, False, False),
    (False, False, False, True),
])
def test_solve_lw(rte3d, case, scattering, byband, jacobian, col_dry):
    atm, bands = case
    b = bands['lw']
    ncol = atm['ncol']

    def solve(n_col_block):
        return rte3d.solve_lw(
            b['kdist'], b['gas_concs'], atm['top_at_1'],
            atm['play'], atm['plev'], atm['tlay'], atm['tlev'], atm['tsfc'],
            secants=np.full((1, ncol), 1.66), weights=np.array([1.0]),
            sfc_emis=np.full((1, 1), 0.98),
            col_dry=rte3d.compute_col_dry(atm['gases']['h2o'], atm['plev'])
                    if col_dry else None,
            scattering=scattering, byband=byband, jacobian=jacobian,
            n_col_block=n_col_block, **clouds(b, atm))

    ref = solve(0)
    for n in BLOCKS:
        assert_same(ref, solve(n))


@pytest.mark.parametrize('byband', [False, True])
def test_solve_sw(rte3d, case, byband):
    atm, bands = case
    b = bands['sw']
    ngpt, ncol = b['kdist'].ngpt, atm['ncol']

    solar = np.array(b['kdist'].solar_source, dtype=np.float64)
    toa = np.ascontiguousarray(solar[:, None]*np.ones((1, ncol)))

    def solve(mu0, n_col_block):
        return rte3d.solve_sw(
            b['kdist'], b['gas_concs'], atm['top_at_1'],
            atm['play'], atm['plev'], atm['tlay'],
            mu0=mu0, sfc_alb_dir=np.full((1, ncol), 0.07),
            sfc_alb_dif=np.full((1, 1), 0.07), inc_flux_dir=toa,
            byband=byband, n_col_block=n_col_block, **clouds(b, atm))

    mu0 = np.full((atm['nlay'], ncol), 0.6)
    ref = solve(mu0, 0)
    for n in BLOCKS:
        assert_same(ref, solve(mu0, n))

    # A single cosine for the whole domain, broadcast.
    assert_same(ref, solve(np.full((1, 1), 0.6), 7))


def test_solve_sw_rt(rte3d, case):
    atm, bands = case
    b = bands['sw']

    solar = np.array(b['kdist'].solar_source, dtype=np.float64)

    def solve(n_col_block):
        return rte3d.solve_sw_rt(
            b['kdist'], b['gas_concs'], atm['top_at_1'],
            atm['play'], atm['plev'], atm['tlay'],
            mu0=0.6, azi=0.3, sfc_alb_dir=np.full((1, atm['ncol']), 0.07),
            toa_src=solar, photons_per_pixel=16, seed=5,
            n_col_block=n_col_block, **lumped_grid(atm), **clouds(b, atm))

    ref = solve(0)
    for n in BLOCKS:
        assert_same(ref, solve(n))


@pytest.mark.parametrize('scattering, min_mfp_grid_ratio, lumped, n_lump_angles', [
    (False, 0.0, True, 0),
    (False, 1.0, True, 0),
    (False, 1.0, True, 4),
    (True, 1.0, True, 0),
    (False, 1.0, False, 0),
])
def test_solve_lw_rt(rte3d, case, scattering, min_mfp_grid_ratio, lumped, n_lump_angles):
    atm, bands = case
    b = bands['lw']
    ncol = atm['ncol']

    def solve(n_col_block):
        return rte3d.solve_lw_rt(
            b['kdist'], b['gas_concs'], atm['top_at_1'],
            atm['play'], atm['plev'], atm['tlay'], atm['tlev'], atm['tsfc'],
            sfc_emis=np.full((1, ncol), 0.98),
            secants=np.full((1, ncol), 1.66), weights=np.array([1.0]),
            min_mfp_grid_ratio=min_mfp_grid_ratio, scattering=scattering,
            photons_per_pixel=16, seed=5, n_col_block=n_col_block,
            n_lump_angles=n_lump_angles,
            **(lumped_grid(atm) if lumped else atm['grid']), **clouds(b, atm))

    ref = solve(0)
    for n in BLOCKS:
        assert_same(ref, solve(n))


def test_solve_sw_bw(rte3d, case):
    atm, bands = case
    b = bands['sw']

    solar = np.array(b['kdist'].solar_source, dtype=np.float64)
    camera = rte3d.Camera('rectangular', 6, 4, position=(50., 80., 9000.),
                          yaw=30., pitch=50., fov=70.)

    def solve(n_col_block):
        return rte3d.solve_sw_bw(
            b['kdist'], b['gas_concs'], atm['top_at_1'],
            atm['play'], atm['plev'], atm['tlay'],
            mu0=0.6, azi=0.3, sfc_alb_dir=np.full((1, atm['ncol']), 0.07),
            toa_src=solar, camera=camera, photons_per_pixel=8, seed=5,
            n_col_block=n_col_block, **lumped_grid(atm), **clouds(b, atm))

    ref = solve(0)
    for n in BLOCKS:
        assert_same(ref, solve(n))


@pytest.mark.parametrize('scattering, lumped, n_lump_angles', [
    (False, True, 0),
    (False, True, 4),
    (True, True, 0),
    (False, False, 0),
])
def test_solve_lw_bw(rte3d, case, scattering, lumped, n_lump_angles):
    atm, bands = case
    b = bands['lw']
    ncol = atm['ncol']
    camera = rte3d.Camera('toa', 5, 4, pitch=70., yaw=-20.)

    def solve(n_col_block):
        return rte3d.solve_lw_bw(
            b['kdist'], b['gas_concs'], atm['top_at_1'],
            atm['play'], atm['plev'], atm['tlay'], atm['tlev'], atm['tsfc'],
            sfc_emis=np.full((1, ncol), 0.98),
            secants=np.full((1, ncol), 1.66), weights=np.array([1.0]),
            scattering=scattering, camera=camera,
            photons_per_pixel=8, seed=5, n_col_block=n_col_block,
            n_lump_angles=n_lump_angles,
            **(lumped_grid(atm) if lumped else atm['grid']), **clouds(b, atm))

    ref = solve(0)
    for n in BLOCKS:
        assert_same(ref, solve(n))


def test_solve_sw_bw_xyz(rte3d, case):
    atm, bands = case
    b = bands['sw']

    from rte3d.kdist import read_kdist
    import run_case
    lims = read_kdist(run_case.coefficients('gas_sw', dict(run_case.FILES)))['band_lims_wavenum']

    solar = np.array(b['kdist'].solar_source, dtype=np.float64)
    camera = rte3d.Camera('fisheye', 4, 4, position=(50., 80., 200.), pitch=-90., fov=160.)

    def solve(n_col_block):
        return rte3d.solve_sw_bw_xyz(
            b['kdist'], b['gas_concs'], atm['top_at_1'],
            atm['play'], atm['plev'], atm['tlay'],
            mu0=0.6, azi=0.3, sfc_alb_dir=np.full((1, atm['ncol']), 0.07),
            toa_src=solar, band_lims_wavenum=lims, camera=camera,
            photons_per_pixel=4, seed=5, n_sub=2,
            n_col_block=n_col_block, **lumped_grid(atm), **clouds(b, atm))

    ref = solve(0)
    for n in BLOCKS:
        assert_same(ref, solve(n))
