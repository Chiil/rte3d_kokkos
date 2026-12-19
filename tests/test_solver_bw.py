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
