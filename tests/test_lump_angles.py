"""The air lumped into the ray tracer's top cell, solved with angles of its own.

The longwave tracers first solve the air above the box plane-parallel and hand its top
cell what that air sends down and up. The tracer then spreads that over every
direction, so what reaches the box should be the angle-integrated flux of that air.
With the single diffusivity angle of the fallback it is the single-angle flux instead,
which biases everything beneath (cases/tod_lumping). n_lump_angles gives the lumped
air a Gauss quadrature of its own and leaves the fallback alone.
"""
import os
import sys

import numpy as np
import pytest

DATA = os.path.join(os.path.dirname(__file__), '..', 'extern', 'rrtmgp-data')
CASES = os.path.join(os.path.dirname(__file__), '..', 'cases')

NX, NY, NLAY, NZ = 4, 4, 256, 12
DX = 500.0
DIFFUSIVITY = 1.0/0.6096748751

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(DATA, 'rrtmgp-gas-lw-g256.nc')),
    reason='rrtmgp-data submodule not checked out')


def gauss(n):
    x, w = np.polynomial.legendre.leggauss(n)
    mu = 0.5*(x + 1.0)
    return 1.0/mu, mu*w/(mu*w).sum()


@pytest.fixture(scope='module')
def case(rte3d, tmp_path_factory):
    sys.path.insert(0, CASES)
    import make_input
    import run_case

    from rte3d.case import make_gas_concs, read_case
    from rte3d.kdist import read_kdist

    path = make_input.make_input(
        str(tmp_path_factory.mktemp('lump_angles')/'input.nc'), nx=NX, ny=NY, nlay=NLAY)
    atm = read_case(path)

    f = read_kdist(run_case.coefficients('gas_lw', dict(run_case.FILES)))
    gas_concs = make_gas_concs(rte3d, atm, f['gas_names'])

    return atm, rte3d.load_kdist(f, gas_concs), gas_concs


def tod_dn_1d(rte3d, atm, kdist, gas_concs, nmus):
    """The plane-parallel downward flux into the box's top resolved layer."""
    ncol = atm['ncol']
    s, w = (np.array([DIFFUSIVITY]), np.array([1.0])) if nmus == 1 else gauss(nmus)
    out = rte3d.solve_lw(
        kdist, gas_concs, atm['top_at_1'],
        atm['play'], atm['plev'], atm['tlay'], atm['tlev'], atm['tsfc'],
        secants=np.ascontiguousarray(np.repeat(s[:, None], ncol, axis=1)), weights=w,
        sfc_emis=np.ones((1, ncol)))
    lev = NLAY - (NZ - 1) if atm['top_at_1'] else NZ - 1

    return out['flux_dn'][lev].mean()


def solve_rt(rte3d, atm, kdist, gas_concs, nz, n_lump_angles, ppp, seed):
    ncol = atm['ncol']
    grid = dict(atm['grid'])
    grid['nz'] = nz
    grid['z_lev'] = np.ascontiguousarray(grid['z_lev'][:nz+1])
    grid['kn_z'] = min(grid.get('kn_z', nz), nz)
    # Wide columns: at the case's own 100 m, min_mfp_grid_ratio traces g-points whose
    # mean free path is shorter than a layer, and the resolved box's coarse cells then
    # move it by as much as the lump does, which would hide what is tested here.
    grid['dx'] = grid['dy'] = DX
    return rte3d.solve_lw_rt(
        kdist, gas_concs, atm['top_at_1'],
        atm['play'], atm['plev'], atm['tlay'], atm['tlev'], atm['tsfc'],
        sfc_emis=np.ones((1, ncol)),
        secants=np.full((1, ncol), DIFFUSIVITY), weights=np.array([1.0]),
        min_mfp_grid_ratio=1.0, photons_per_pixel=ppp, seed=seed,
        n_lump_angles=n_lump_angles, **grid)


def test_without_angles_of_its_own_the_lump_sends_the_single_angle_flux(rte3d, case):
    """Traced and untraced g-points alike then see the fallback's diffusivity angle,
    so the flux into the box is the single-angle plane-parallel one. The tolerance is
    half the difference with four angles, four standard deviations of the noise."""
    atm, kdist, gas_concs = case

    single = tod_dn_1d(rte3d, atm, kdist, gas_concs, 1)
    multi = tod_dn_1d(rte3d, atm, kdist, gas_concs, 4)
    rt = solve_rt(rte3d, atm, kdist, gas_concs, NZ, 0, 32768, 11)['rt_lw_flux_tod_dn'].mean()

    assert rt == pytest.approx(single, abs=0.5*abs(multi - single))


def test_angles_of_its_own_take_the_lumping_bias_out_of_the_box(rte3d, case):
    """What the layers beneath the lump absorb, against a box that resolves the whole
    atmosphere. A single angle leaves ~0.95 W/m2 there and four Gauss angles ~0.15,
    with a noise of 0.07 in each difference: the thresholds are 6 sigma from both."""
    atm, kdist, gas_concs = case
    dz = np.diff(atm['grid']['z_lev'])[:NZ - 1, None]

    def absorbed(nz, n_lump_angles, seed):
        out = solve_rt(rte3d, atm, kdist, gas_concs, nz, n_lump_angles, 16384, seed)
        return (out['rt_lw_flux_abs'][:NZ - 1]*dz).sum(axis=0).mean()

    full = absorbed(NLAY, 0, 21)
    single = absorbed(NZ, 0, 22)
    gauss4 = absorbed(NZ, 4, 23)

    assert abs(single - full) > 0.5
    assert abs(gauss4 - full) < 0.5
