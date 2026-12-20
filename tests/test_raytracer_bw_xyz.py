"""True colour from the backward tracer: Raytracer_bw::Xyz and Solver::solve_sw_bw_xyz.

The spectral helpers are checked against direct numerical integration, the choice of
bands against the three the reference picks by number, and the Rayleigh scattering of
the wavelength intervals against RRTMGP's own for the same air. The solve itself is
checked where it is exact: under air with almost no molecules in it a Lambertian floor
has X, Y and Z of alpha mu0/pi times each interval's colour weight and share of the
band's sunlight, summed over the intervals.
"""
import os

import numpy as np
import pytest

DATA = os.path.join(os.path.dirname(__file__), '..', 'extern', 'rrtmgp-data')
CASES = os.path.join(os.path.dirname(__file__), '..', 'cases')
GAS_SW = os.path.join(DATA, 'rrtmgp-gas-sw-g224.nc')

requires_data = pytest.mark.skipif(
    not os.path.exists(GAS_SW), reason='rrtmgp-data submodule not checked out')


def midpoint(f, a, b, n=200000):
    x = a + (np.arange(n) + 0.5)*(b - a)/n
    return f(x).sum()*(b - a)/n


def test_planck_integral(rte3d):
    planck = np.vectorize(rte3d.xyz.planck_sun)
    for wv1, wv2 in ((441.5, 502.7), (625.0, 778.2), (344.8, 377.1)):
        ref = midpoint(lambda wv: planck(wv*1e-9), wv1, wv2, 20000)*1e-9
        assert rte3d.xyz.planck_sun_integral(wv1, wv2) == pytest.approx(ref, rel=1e-5)


def test_planck_peaks_where_wien_puts_it(rte3d):
    wv = np.linspace(400e-9, 600e-9, 20001)
    b = np.array([rte3d.xyz.planck_sun(w) for w in wv])
    assert wv[b.argmax()] == pytest.approx(2.897771955e-3/5778., rel=1e-4)


def test_colour_irradiance(rte3d):
    planck = np.vectorize(rte3d.xyz.planck_sun)
    cie = np.vectorize(lambda wv, j: rte3d.xyz.cie(wv)[j])
    for wv1, wv2 in ((441.5, 502.7), (502.7, 563.8), (625.0, 676.1)):
        got = rte3d.xyz.irradiance(wv1, wv2)
        for j in range(3):
            ref = midpoint(lambda wv: cie(wv, j)*planck(wv*1e-9), wv1, wv2, 20000)*1e-9
            assert got[j] == pytest.approx(ref, rel=1e-5, abs=1e-12*max(got))


def test_cie_fits(rte3d):
    """The fits peak near the tabulated functions' peaks: y at 555 nm with 1, x at 600
    nm with about 1.06, z at 445 nm with about 1.78."""
    wv = np.arange(360.0, 830.0, 0.1)
    xyz = np.array([rte3d.xyz.cie(w) for w in wv])
    assert wv[xyz[:, 1].argmax()] == pytest.approx(556.0, abs=3.0)
    assert xyz[:, 1].max() == pytest.approx(1.0, abs=0.03)
    assert wv[xyz[:, 0].argmax()] == pytest.approx(599.0, abs=3.0)
    assert wv[xyz[:, 2].argmax()] == pytest.approx(446.0, abs=4.0)


def test_rayleigh_follows_bodhaine(rte3d):
    """Bodhaine et al. (1999) give 4.513e-27 cm2 at 550 nm for air with 360 ppm CO2;
    the reference's King factor of 1.055 stands in for theirs, which is close to it
    there. The cross-section falls with the fourth power of wavelength, a little more."""
    assert rte3d.xyz.rayleigh_mean(549.99, 550.01) == pytest.approx(4.513e-27, rel=0.02)
    ratio = rte3d.xyz.rayleigh_mean(399.99, 400.01)/rte3d.xyz.rayleigh_mean(799.99, 800.01)
    assert 16.0 < ratio < 18.5


@requires_data
def test_the_bands_that_carry_colour(rte3d):
    from rte3d.kdist import read_kdist

    lims = read_kdist(GAS_SW)['band_lims_wavenum']

    ivs = rte3d.xyz.intervals(lims, 3)
    assert sorted({iv['band'] for iv in ivs}) == [9, 10, 11]
    assert len(ivs) == 9

    for band in (9, 10, 11):
        shares = [iv['planck_share'] for iv in ivs if iv['band'] == band]
        assert sum(shares) == pytest.approx(1.0, rel=1e-5)

    # One interval per band keeps RRTMGP's Rayleigh.
    assert all(iv['rayleigh'] == 0.0 for iv in rte3d.xyz.intervals(lims, 1))


def make_case(rte3d, tmp_path):
    import sys

    sys.path.insert(0, CASES)
    import make_input
    import run_case

    from rte3d.case import make_gas_concs, read_case
    from rte3d.kdist import read_kdist

    atm = read_case(make_input.make_input(str(tmp_path/'input.nc'), nx=4, ny=4, nlay=32))
    f = read_kdist(run_case.coefficients('gas_sw', dict(run_case.FILES)))
    gas_concs = make_gas_concs(rte3d, atm, f['gas_names'])
    kdist = rte3d.load_kdist(f, gas_concs)

    return atm, f, gas_concs, kdist


@requires_data
def test_interval_rayleigh_matches_rrtmgp(rte3d, tmp_path):
    """Over a band's intervals, weighted by their share of the sunlight, the intervals'
    Rayleigh optical depth of a column is RRTMGP's for the band, weighted by its solar
    source, to a few percent: the two are fits to the same physics. They agree to
    0.6 and 2.3 percent in the red and green bands and differ by 4.6 percent in the
    one from 345 to 441 nm, where the 5778 K black body that shares the band out puts
    more of it at the shortest, most scattering wavelengths than the real sun does."""
    atm, f, gas_concs, kdist = make_case(rte3d, tmp_path)

    vmr_h2o = np.broadcast_to(atm['gases']['h2o'], atm['play'].shape)
    col_dry = rte3d.compute_col_dry(np.ascontiguousarray(vmr_h2o), atm['plev'])
    tau, ssa = rte3d.gas_optics_sw(kdist, gas_concs, atm['play'], atm['plev'], atm['tlay'],
                                   col_dry=col_dry)
    tau_ray_gpt = (tau*ssa).sum(axis=1)[:, 0]

    solar = np.array(kdist.solar_source)
    from rte3d.case import gpoint_bands
    gpt_band = np.asarray(gpoint_bands(f))
    air = (col_dry*(1.0 + vmr_h2o)).sum(axis=0)[0]

    sigma = {}
    for iv in rte3d.xyz.intervals(f['band_lims_wavenum'], 3):
        sigma[iv['band']] = sigma.get(iv['band'], 0.0) + iv['planck_share']*iv['rayleigh']

    for band, s in sigma.items():
        in_band = gpt_band == band
        rrtmgp = (solar[in_band]*tau_ray_gpt[in_band]).sum()/solar[in_band].sum()
        assert s*air == pytest.approx(rrtmgp, rel=0.06), band


@requires_data
@pytest.mark.parametrize('n_sub', [1, 3])
def test_a_lambertian_floor_under_empty_air(rte3d, tmp_path, n_sub):
    atm, f, gas_concs, kdist = make_case(rte3d, tmp_path)
    ncol = atm['ncol']

    mu0, albedo = 0.7, 0.3
    solar = np.array(kdist.solar_source, dtype=np.float64)

    out = rte3d.solve_sw_bw_xyz(
        kdist, gas_concs, atm['top_at_1'], atm['play'], atm['plev'], atm['tlay'],
        mu0=mu0, azi=0.4, sfc_alb_dir=np.full((1, ncol), albedo), toa_src=solar,
        band_lims_wavenum=f['band_lims_wavenum'],
        camera=rte3d.Camera('toa', 3, 2, pitch=90.), photons_per_pixel=16,
        col_dry=np.ones_like(atm['play']), n_sub=n_sub, q_estimate=0.0, **atm['grid'])

    ivs = rte3d.xyz.intervals(f['band_lims_wavenum'], n_sub)
    expected = albedo*mu0/np.pi*np.sum(
        [np.array(iv['xyz'])*iv['planck_share'] for iv in ivs], axis=0)

    xyz = out['xyz']
    assert xyz.shape == (3, 2, 3)
    for j in range(3):
        np.testing.assert_allclose(xyz[j], expected[j], rtol=1e-4)
