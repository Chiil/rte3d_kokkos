"""The RRTMGP all-sky case, without aerosols.

A cloudy counterpart to RFMIP, and the first case to exercise cloud optics and the
by-band increments end to end. It is also stored surface-first -- top_at_1 is False --
where RFMIP is top-first, so between them the two cases cover both branches of every
solver and of the gas optics.

The reference files carry both the inputs and the fluxes RRTMGP produced from them.
"""
import os

import numpy as np
import pytest

from compare import assert_close, assert_flux_close, FLUX_THRESHOLD_SP

DATA = os.path.join(os.path.dirname(__file__), '..', 'extern', 'rrtmgp-data')
REFERENCE = os.path.join(DATA, 'examples', 'all-sky', 'reference')

LW_REF = os.path.join(REFERENCE, 'rrtmgp-allsky-lw-no-aerosols.nc')
SW_REF = os.path.join(REFERENCE, 'rrtmgp-allsky-sw-no-aerosols.nc')

requires_data = pytest.mark.skipif(
    not os.path.exists(LW_REF), reason='rrtmgp-data submodule not checked out')

# rte3d reproduces this case to round-off, so the tolerance is far tighter than
# RFMIP's 5.8e-2 W/m2: these reference files were generated with the coefficient data
# that ships alongside them, where the RFMIP ones date from 2018.
#
# Expressed relative to the flux scale rather than as an absolute number in W/m2,
# because the residual is compiler-dependent: clang reaches 7e-11 W/m2 in the
# shortwave and gcc 9e-9, the difference being their log and exp in the last bits,
# amplified by the transport recurrence. Against a 1170 W/m2 flux both are around
# 1e-11 relative. One part in 1e10 covers either with margin and is still six orders
# tighter than RFMIP's threshold.
TOLERANCE = 1e-10


def _setup(rte3d, gas_file, cloud_file, ref_file):
    from rte3d.kdist import read_kdist, read_cloud_optics
    from rte3d.allsky import read_allsky, make_gas_concs, ICERGH

    atm = read_allsky(ref_file)
    gas_concs = make_gas_concs(rte3d, atm)

    kdist = rte3d.load_kdist(read_kdist(os.path.join(DATA, gas_file)), gas_concs)
    cloud_optics = rte3d.load_cloud_optics(
        read_cloud_optics(os.path.join(DATA, cloud_file)), ICERGH)

    return kdist, cloud_optics, gas_concs, atm


@requires_data
def test_allsky_longwave(rte3d):
    from rte3d.allsky import solve_lw

    kdist, cloud_optics, gas_concs, atm = _setup(
        rte3d, 'rrtmgp-gas-lw-g256.nc', 'rrtmgp-clouds-lw-bnd.nc', LW_REF)

    up, dn = solve_lw(rte3d, kdist, cloud_optics, gas_concs, atm)

    assert_flux_close(up, atm['lw_flux_up'], rte3d, rtol=TOLERANCE)
    assert_flux_close(dn, atm['lw_flux_dn'], rte3d, rtol=TOLERANCE)

    # Layer 0 is the surface here, so the outgoing flux is the last level.
    assert 100.0 < up[-1].mean() < 300.0


@requires_data
def test_allsky_shortwave(rte3d):
    from rte3d.allsky import solve_sw, MU0

    kdist, cloud_optics, gas_concs, atm = _setup(
        rte3d, 'rrtmgp-gas-sw-g224.nc', 'rrtmgp-clouds-sw-bnd.nc', SW_REF)

    up, dn, direct = solve_sw(rte3d, kdist, cloud_optics, gas_concs, atm)

    assert_flux_close(up, atm['sw_flux_up'], rte3d, rtol=TOLERANCE)
    assert_flux_close(dn, atm['sw_flux_dn'], rte3d, rtol=TOLERANCE)
    assert_flux_close(direct, atm['sw_flux_dir'], rte3d, rtol=TOLERANCE)

    # Incoming solar at the top is the total solar irradiance times the zenith cosine.
    assert_flux_close(dn[-1], kdist.solar_source.sum()*MU0, rte3d, rtol=1e-12)


@requires_data
def test_clouds_change_the_fluxes(rte3d):
    """Every third column in this case is cloud-free, which makes the cloudy and clear
    columns directly comparable. Clouds must reflect more and transmit less."""
    from rte3d.allsky import solve_sw

    kdist, cloud_optics, gas_concs, atm = _setup(
        rte3d, 'rrtmgp-gas-sw-g224.nc', 'rrtmgp-clouds-sw-bnd.nc', SW_REF)

    up, dn, _ = solve_sw(rte3d, kdist, cloud_optics, gas_concs, atm)

    cloudy = atm['lwp'].sum(axis=0) > 0.0
    assert cloudy.any() and not cloudy.all(), 'expected a mix of cloudy and clear columns'

    assert up[-1][cloudy].mean() > 2.0*up[-1][~cloudy].mean(), 'clouds must reflect'
    assert dn[0][cloudy].mean() < 0.5*dn[0][~cloudy].mean(), 'clouds must shade the surface'


@requires_data
def test_ice_roughness_matters(rte3d):
    """The all-sky driver selects the middle ice roughness type rather than the first.

    That is easy to overlook and moves the shortwave fluxes by several W/m2, which is
    a hundred times RFMIP's acceptance threshold, so it is worth pinning.
    """
    from rte3d.kdist import read_kdist, read_cloud_optics
    from rte3d.allsky import read_allsky, make_gas_concs, solve_sw, ICERGH

    atm = read_allsky(SW_REF)
    gas_concs = make_gas_concs(rte3d, atm)
    kdist = rte3d.load_kdist(read_kdist(os.path.join(DATA, 'rrtmgp-gas-sw-g224.nc')), gas_concs)
    cloud_file = read_cloud_optics(os.path.join(DATA, 'rrtmgp-clouds-sw-bnd.nc'))

    errors = []
    for icergh in range(3):
        cloud_optics = rte3d.load_cloud_optics(cloud_file, icergh)
        _, dn, _ = solve_sw(rte3d, kdist, cloud_optics, gas_concs, atm)
        errors.append(np.abs(dn - atm['sw_flux_dn']).max())

    scale = np.abs(atm['sw_flux_dn']).max()
    # errors[] is already a residual in W/m2; single precision cannot reach the
    # round-off agreement, so accept it against the reference's absolute W/m2 threshold.
    matched = FLUX_THRESHOLD_SP if rte3d.runtime().precision == 'single' else TOLERANCE*scale
    assert errors[ICERGH] < matched
    for icergh in (0, 2):
        assert errors[icergh] > 1.0, f'roughness {icergh} should differ visibly'


def _solve_lw_with(rte3d, kdist, cloud_optics, gas_concs, atm, sfc_emis):
    ncol = atm['play'].shape[1]
    out = rte3d.solve_lw(
        kdist, gas_concs, False,
        atm['play'], atm['plev'], atm['tlay'], atm['tlev'], atm['tsfc'],
        secants=np.full((1, ncol), 1.0/0.6096748751), weights=np.array([1.0]),
        sfc_emis=sfc_emis,
        cloud_optics=cloud_optics, clwp=atm['lwp'], ciwp=atm['iwp'],
        reliq=atm['rel'], dgice=atm['dei'])

    return out['flux_up'], out['flux_dn']


def _solve_sw_with(rte3d, kdist, cloud_optics, gas_concs, atm, sfc_alb, inc_flux_dir):
    nlay = atm['play'].shape[0]
    ncol = atm['play'].shape[1]
    out = rte3d.solve_sw(
        kdist, gas_concs, False,
        atm['play'], atm['plev'], atm['tlay'],
        mu0=np.full((nlay, ncol), 0.86),
        sfc_alb_dir=sfc_alb, sfc_alb_dif=sfc_alb, inc_flux_dir=inc_flux_dir,
        cloud_optics=cloud_optics, clwp=atm['lwp'], ciwp=atm['iwp'],
        reliq=atm['rel'], dgice=atm['dei'], delta_cloud=True)

    return out['flux_up'], out['flux_dn'], out['flux_dir']


@requires_data
def test_boundary_conditions_broadcast_longwave(rte3d):
    """A boundary condition with an extent of 1 is the same value along that dimension.

    A host model with a uniform surface then passes a few numbers instead of ngpt*ncol
    of them. Broadcast or spelled out, the solver sees the same values, so the fluxes
    agree bit for bit; and a spatially varying field still varies.
    """
    kdist, cloud_optics, gas_concs, atm = _setup(
        rte3d, 'rrtmgp-gas-lw-g256.nc', 'rrtmgp-clouds-lw-bnd.nc', LW_REF)
    ngpt, ncol = kdist.ngpt, atm['play'].shape[1]

    # One emissivity per column, and one per g-point.
    by_col = np.linspace(0.9, 1.0, ncol)[None, :]
    by_gpt = np.linspace(0.95, 0.99, ngpt)[:, None]

    for small in (by_col, by_gpt, np.full((1, 1), 0.98)):
        full = np.ascontiguousarray(np.broadcast_to(small, (ngpt, ncol)))
        expected = _solve_lw_with(rte3d, kdist, cloud_optics, gas_concs, atm, full)
        actual = _solve_lw_with(rte3d, kdist, cloud_optics, gas_concs, atm, small)

        for a, e in zip(actual, expected):
            np.testing.assert_array_equal(a, e)

    # The column variation reaches the fluxes: the upward surface flux follows it.
    up, _ = _solve_lw_with(rte3d, kdist, cloud_optics, gas_concs, atm, by_col)
    up_uniform, _ = _solve_lw_with(
        rte3d, kdist, cloud_optics, gas_concs, atm, np.full((1, 1), 0.95))
    assert not np.array_equal(up[0], up_uniform[0])

    with pytest.raises(ValueError, match='sfc_emis'):
        _solve_lw_with(rte3d, kdist, cloud_optics, gas_concs, atm, np.full((2, ncol), 0.98))


@requires_data
def test_boundary_conditions_broadcast_shortwave(rte3d):
    """As for the longwave: albedo and incident flux, each in every broadcast shape."""
    kdist, cloud_optics, gas_concs, atm = _setup(
        rte3d, 'rrtmgp-gas-sw-g224.nc', 'rrtmgp-clouds-sw-bnd.nc', SW_REF)
    ngpt, ncol = kdist.ngpt, atm['play'].shape[1]

    alb_by_col = np.linspace(0.05, 0.3, ncol)[None, :]
    toa_by_gpt = kdist.solar_source[:, None].astype(np.float64)

    def full(a):
        return np.ascontiguousarray(np.broadcast_to(a, (ngpt, ncol)))

    expected = _solve_sw_with(
        rte3d, kdist, cloud_optics, gas_concs, atm, full(alb_by_col), full(toa_by_gpt))

    for alb, toa in ((alb_by_col, toa_by_gpt), (full(alb_by_col), toa_by_gpt),
                     (alb_by_col, full(toa_by_gpt))):
        actual = _solve_sw_with(rte3d, kdist, cloud_optics, gas_concs, atm, alb, toa)
        for a, e in zip(actual, expected):
            np.testing.assert_array_equal(a, e)

    # A single number for both.
    expected = _solve_sw_with(
        rte3d, kdist, cloud_optics, gas_concs, atm,
        np.full((ngpt, ncol), 0.06), np.full((ngpt, ncol), 5.0))
    actual = _solve_sw_with(
        rte3d, kdist, cloud_optics, gas_concs, atm,
        np.full((1, 1), 0.06), np.full((1, 1), 5.0))
    for a, e in zip(actual, expected):
        np.testing.assert_array_equal(a, e)

    with pytest.raises(ValueError, match='inc_flux_dir'):
        _solve_sw_with(rte3d, kdist, cloud_optics, gas_concs, atm,
                       alb_by_col, np.full((ngpt, 2), 1.0))
