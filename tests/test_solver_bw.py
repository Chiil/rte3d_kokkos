"""The backward tracers driven over the whole spectrum by Solver::solve_lw_bw.

The tracers themselves are tested against closed forms in test_raytracer_bw_*.py,
and test_blocking.py checks that solving a block of columns at a time changes nothing.
What is left is the driver: that it hands each g-point's gas optics and Planck sources
to the tracer as the plane-parallel solver gets them. In a horizontally uniform clear
sky, with nothing lumped, the radiance a camera sees straight down is the radiance the
plane-parallel no-scattering solver computes for that one angle -- given a single
secant of one and a unit weight, rte3d's solve_lw returns pi times it as a flux.

The air is isothermal, over a warmer surface. The two solvers differ in how a layer's
source varies through it: the plane-parallel one makes it linear in optical depth
between the level temperatures, where the tracers, forward and backward alike, take
the layer's own source throughout. Where the temperature falls with height that shows
an opaque layer from above as warmer than the linear source does, which on this
sounding puts the image half a percent above the plane-parallel radiance. With the air
isothermal the two source forms are the same, and the surface's emission comes
through by transmittance alone, which both get exactly.
"""
import os

import numpy as np
import pytest

DATA = os.path.join(os.path.dirname(__file__), '..', 'extern', 'rrtmgp-data')
CASES = os.path.join(os.path.dirname(__file__), '..', 'cases')

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(DATA, 'rrtmgp-gas-lw-g256.nc')),
    reason='rrtmgp-data submodule not checked out')


def test_the_nadir_image_is_the_plane_parallel_radiance(rte3d, tmp_path):
    import sys

    sys.path.insert(0, CASES)
    import make_input
    import run_case

    from rte3d.case import make_gas_concs, read_case
    from rte3d.kdist import read_kdist

    atm = read_case(make_input.make_input(str(tmp_path/'input.nc'), nx=4, ny=4, nlay=64))
    ncol = atm['ncol']
    atm['tlay'] = np.full_like(atm['tlay'], 250.0)
    atm['tlev'] = np.full_like(atm['tlev'], 250.0)
    atm['tsfc'] = np.full_like(atm['tsfc'], 290.0)

    f = read_kdist(run_case.coefficients('gas_lw', dict(run_case.FILES)))
    gas_concs = make_gas_concs(rte3d, atm, f['gas_names'])
    kdist = rte3d.load_kdist(f, gas_concs)

    common = (kdist, gas_concs, atm['top_at_1'],
              atm['play'], atm['plev'], atm['tlay'], atm['tlev'], atm['tsfc'])
    sfc_emis = np.full((1, ncol), 0.98)
    secants = np.ones((1, ncol))
    weights = np.array([1.0])

    pp = rte3d.solve_lw(*common, secants=secants, weights=weights, sfc_emis=sfc_emis)
    toa = 0 if atm['top_at_1'] else -1
    radiance_pp = pp['flux_up'][toa].mean()/np.pi

    bw = rte3d.solve_lw_bw(*common, sfc_emis=sfc_emis, secants=secants, weights=weights,
                           camera=rte3d.Camera('toa', 4, 4, pitch=90.),
                           photons_per_pixel=256, **atm['grid'])

    assert bw['lw_radiance'].shape == (4, 4)
    assert abs(bw['lw_radiance'].mean()/radiance_pp - 1.0) < 5e-3


def test_a_band_subset_is_the_sum_of_its_bands(rte3d, tmp_path):
    """bands limits the image to some bands: one band at a time, the images add up to
    the image of them all together, ray for ray, since a g-point's rays do not depend
    on which others are traced."""
    import sys

    sys.path.insert(0, CASES)
    import make_input
    import run_case

    from rte3d.case import make_gas_concs, read_case
    from rte3d.kdist import read_kdist

    atm = read_case(make_input.make_input(str(tmp_path/'input.nc'), nx=4, ny=4, nlay=32))
    ncol = atm['ncol']

    f = read_kdist(run_case.coefficients('gas_lw', dict(run_case.FILES)))
    gas_concs = make_gas_concs(rte3d, atm, f['gas_names'])
    kdist = rte3d.load_kdist(f, gas_concs)

    def image(bands):
        return rte3d.solve_lw_bw(
            kdist, gas_concs, atm['top_at_1'], atm['play'], atm['plev'], atm['tlay'],
            atm['tlev'], atm['tsfc'], sfc_emis=np.full((1, ncol), 0.98),
            secants=np.ones((1, ncol)), weights=np.array([1.0]),
            camera=rte3d.Camera('toa', 3, 2, pitch=70.), photons_per_pixel=16,
            seed=3, bands=bands, **atm['grid'])['lw_radiance']

    together = image([5, 6, 7])
    apart = image([5]) + image([6]) + image([7])
    rtol = 1e-5 if rte3d.runtime().precision == 'single' else 1e-12
    np.testing.assert_allclose(together, apart, rtol=rtol)

    # And the window is a part of the whole spectrum.
    assert np.all(together < image([]))

    with pytest.raises(Exception, match='not one of the'):
        image([99])


def test_the_window_bands(rte3d):
    """8 to 14 micron, the window a thermal camera looks through, takes the three
    longwave bands from 820 to 1180 cm-1; 700-820 and 1180-1390 reach outside it."""
    from rte3d.case import window_bands
    from rte3d.kdist import read_kdist

    lims = read_kdist(os.path.join(DATA, 'rrtmgp-gas-lw-g128.nc'))['band_lims_wavenum']

    assert window_bands(lims, [8.0, 14.0]) == ([5, 6, 7], (820.0, 1180.0))
    assert window_bands(lims, [14.0, 8.0]) == ([5, 6, 7], (820.0, 1180.0))

    with pytest.raises(ValueError, match='No band'):
        window_bands(lims, [10.0, 10.1])
