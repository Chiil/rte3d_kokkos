#!/usr/bin/env python
"""How much does truncating the column at a top of domain (TOD) below the top of the
atmosphere (TOA) cost, and how does it depend on what is done with the air above it?

    python cases/tod_lumping/tod_lumping.py [--tod 3000] [--no-rt] [--plot]

One RCEMIP column of 256 layers of 273 m up to 70 km, clear and with a liquid cloud
below the TOD, is solved in five ways:

    ref       the whole column, layer by layer, to the TOA.
    lumpN     the air above the TOD lumped into N layers, as rte3d's ray tracers lump
              it into the box's top cell. The gas optics are those of the full column;
              the shortwave sums the optical depth of every layer in a group and takes
              the single-scattering albedo and asymmetry weighted by it. The longwave
              does exactly what the tracers do: the lumped air is solved on its own
              over a black floor, and what it sends down out of its bottom enters the
              column below; what comes up out of the column is attenuated by the
              summed optical depth.
    naiveN    the air above the TOD replaced by N real layers, with the mass-weighted
              pressure, temperature and water vapour and ozone of what they replace,
              which then go through the gas optics. Not what rte3d does: the case
              against which one would doubt the lumping.
    inc       the column below the TOD alone, with the downward fluxes per g-point at
              the TOD -- direct and diffuse in the shortwave -- taken from a clear-sky
              ref solve. Exact for a clear sky by construction; with a cloud below, the
              shortwave misses what the air above sends back of the cloud's reflection.

All of the 1D solves are the two-stream shortwave and the single-angle no-scattering
longwave, so the differences come from the treatment of the air above the TOD alone.

With the ray tracer (default on; --no-rt to skip), the same comparison runs on a
small horizontally uniform domain: a box of all 256 layers, so nothing lumped,
against a box of the layers below the TOD plus the lumped top cell. That is the
actual code path microhh uses; the 1D lumpN only mimics it.
"""
import argparse
import os
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import DATA, require_plotting  # noqa: E402

import rte3d  # noqa: E402
from rte3d.kdist import read_cloud_optics, read_kdist  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INPUT = os.path.join(
    os.path.dirname(os.path.dirname(HERE)), 'rte-rrtmgp-cpp', 'rcemip', 'rcemip_input.nc')

SCALAR_GASES = ('co2', 'ch4', 'n2o', 'n2', 'o2')
DIFFUSIVITY = 1.0/0.6096748751
GRAV = 9.81
CP = 1004.
DAY = 86400.

RELIQ = 10.0    # um
DGICE = 50.0    # um, irrelevant: no ice
CLOUD_BOT, CLOUD_TOP = 1000.0, 2000.0   # m
CASES = (('clear', 0.0), ('lwp50', 50.0), ('lwp200', 200.0))   # LWP in g/m2


# ---------------------------------------------------------------------------- input
def read_column(path, ncol=1):
    """The first column of the RCEMIP profile, tiled to ncol. Layer 0 at the surface."""
    d = xr.open_dataset(path)

    def get(name):
        v = d[name].values.reshape(d[name].shape[0], -1)[:, :1].astype(np.float64)
        return np.ascontiguousarray(np.tile(v, (1, ncol)))

    atm = {n: get(f) for n, f in (('play', 'p_lay'), ('plev', 'p_lev'), ('tlay', 't_lay'),
                                  ('tlev', 't_lev'), ('h2o', 'vmr_h2o'), ('o3', 'vmr_o3'))}
    atm['z_lev'] = d['z_lev'].values.astype(np.float64)
    atm['z_lay'] = d['z_lay'].values.astype(np.float64)
    atm['tsfc'] = np.full(ncol, float(d['t_sfc'].values.flat[0]))
    atm['sfc_emis'] = float(d['emis_sfc'].values.flat[0])
    atm['sfc_alb'] = float(d['sfc_alb_dir'].values.flat[0])
    atm['scalars'] = {g: float(d[f'vmr_{g}'].values.flat[0]) for g in SCALAR_GASES}

    return atm


def make_cloud(atm, lwp):
    """lwp (g/m2) spread evenly over the layers with centres between CLOUD_BOT and TOP."""
    nlay, ncol = atm['play'].shape
    clwp = np.zeros((nlay, ncol))
    k = np.where((atm['z_lay'] > CLOUD_BOT) & (atm['z_lay'] < CLOUD_TOP))[0]
    clwp[k, :] = lwp/len(k)

    return dict(clwp=clwp, ciwp=np.zeros_like(clwp),
                reliq=np.full_like(clwp, RELIQ), dgice=np.full_like(clwp, DGICE))


def gas_concs(atm, h2o, o3):
    g = rte3d.Gas_concs()
    g.set_vmr('h2o', np.ascontiguousarray(h2o))
    g.set_vmr('o3', np.ascontiguousarray(o3))
    for name, value in atm['scalars'].items():
        g.set_vmr(name, value)
    g.set_vmr('co', 0.0)

    return g


def sub(arr, k0, k1):
    return np.ascontiguousarray(arr[k0:k1])


def groups_above(atm, kt, n):
    """Split the layers kt.. into n contiguous groups of about equal mass.

    Returns a list of (k0, k1) layer ranges.
    """
    dp = atm['plev'][kt:-1, 0] - atm['plev'][kt+1:, 0]
    frac = (np.cumsum(dp) - 0.5*dp)/dp.sum()
    idx = np.minimum((frac*n).astype(int), n-1)
    out = []
    for i in range(n):
        k = np.where(idx == i)[0]
        out.append((kt + k[0], kt + k[-1] + 1))

    return out


def naive_column(atm, kt, n):
    """The column below the TOD and n mass-weighted layers above it."""
    grp = groups_above(atm, kt, n)
    dp = atm['plev'][:-1] - atm['plev'][1:]

    def avg(name, k0, k1):
        return (atm[name][k0:k1]*dp[k0:k1]).sum(axis=0)/dp[k0:k1].sum(axis=0)

    out = {}
    for name in ('play', 'tlay', 'h2o', 'o3'):
        out[name] = np.ascontiguousarray(np.vstack(
            [atm[name][:kt]] + [avg(name, k0, k1)[None, :] for k0, k1 in grp]))
    lev = list(range(kt+1)) + [k1 for _, k1 in grp]
    out['plev'] = np.ascontiguousarray(atm['plev'][lev])
    out['tlev'] = np.ascontiguousarray(atm['tlev'][lev])
    out['scalars'] = atm['scalars']

    return out


def pad_cloud(cloud, nlay):
    """The cloud fields below the TOD, extended with clear layers to nlay."""
    out = {}
    for name, v in cloud.items():
        fill = RELIQ if name == 'reliq' else (DGICE if name == 'dgice' else 0.0)
        extra = np.full((nlay - v.shape[0], v.shape[1]), fill) if nlay > v.shape[0] else v[:0]
        out[name] = np.ascontiguousarray(np.vstack([v[:nlay], extra]))

    return out


# ---------------------------------------------------------------------------- optics
def gpt_band(kdist):
    lims = kdist.arrays()['band_lims_gpt']
    out = np.empty(kdist.ngpt, dtype=int)
    for ib, (g0, g1) in enumerate(lims):
        out[g0:g1+1] = ib

    return out


def optics_sw(kdist, co, col, cloud):
    """Gas and delta-scaled cloud, combined: (tau, ssa, g), each (ngpt, nlay, ncol)."""
    g_c = gas_concs(col, col['h2o'], col['o3'])
    tau, ssa = rte3d.gas_optics_sw(kdist, g_c, col['play'], col['plev'], col['tlay'])
    asy = np.zeros_like(tau)
    if cloud['clwp'].max() > 0:
        tc, sc, gc = rte3d.cloud_optics(co, cloud['clwp'], cloud['ciwp'],
                                        cloud['reliq'], cloud['dgice'], True)
        b = gpt_band(kdist)
        tc, sc, gc = tc[b], sc[b], gc[b]
        f = gc*gc
        tc, sc, gc = tc*(1 - sc*f), sc*(1 - f)/np.maximum(1 - sc*f, 1e-300), (gc - f)/(1 - f)
        ts_gas = tau*ssa
        ts_cld = tc*sc
        tau = tau + tc
        ts = ts_gas + ts_cld
        asy = np.where(ts > 0, ts_cld*gc/np.maximum(ts, 1e-300), 0.0)
        ssa = np.where(tau > 0, ts/np.maximum(tau, 1e-300), 0.0)

    return np.ascontiguousarray(tau), np.ascontiguousarray(ssa), np.ascontiguousarray(asy)


def optics_lw(kdist, co, col, cloud, tsfc):
    """Gas optics and Planck sources, plus the cloud's absorption optical depth."""
    g_c = gas_concs(col, col['h2o'], col['o3'])
    o = rte3d.gas_optics_lw(kdist, g_c, col['play'], col['plev'], col['tlay'], col['tlev'], tsfc)
    if cloud['clwp'].max() > 0:
        tc = rte3d.cloud_optics(co, cloud['clwp'], cloud['ciwp'],
                                cloud['reliq'], cloud['dgice'], False)
        o['tau'] = np.ascontiguousarray(o['tau'] + tc[gpt_band(kdist)])

    return o


def lump_sw(tau, ssa, asy, kt, grp):
    """Below the TOD as it is; each group above summed into one homogeneous layer."""
    t, s, g = [tau[:, :kt]], [ssa[:, :kt]], [asy[:, :kt]]
    for k0, k1 in grp:
        tt = tau[:, k0:k1].sum(axis=1, keepdims=True)
        ts = (tau[:, k0:k1]*ssa[:, k0:k1]).sum(axis=1, keepdims=True)
        tsg = (tau[:, k0:k1]*ssa[:, k0:k1]*asy[:, k0:k1]).sum(axis=1, keepdims=True)
        t.append(tt)
        s.append(np.where(tt > 0, ts/np.maximum(tt, 1e-300), 0.0))
        g.append(np.where(ts > 0, tsg/np.maximum(ts, 1e-300), 0.0))

    return [np.ascontiguousarray(np.concatenate(x, axis=1)) for x in (t, s, g)]


# ---------------------------------------------------------------------------- solvers
def sw_2stream(tau, ssa, asy, mu0, alb, inc_dir, inc_dif=None):
    ngpt, nlay, ncol = tau.shape
    up, dn, dr = rte3d.sw_solver_2stream(
        False, tau, ssa, asy, np.full((nlay, ncol), mu0),
        np.full((ngpt, ncol), alb), np.full((ngpt, ncol), alb),
        np.ascontiguousarray(inc_dir), inc_flux_dif=inc_dif)

    return up, dn, dr


def lw_noscat(tau, lay_source, lev_source, sfc_emis, sfc_source, inc):
    ngpt, _, ncol = tau.shape
    up, dn, _ = rte3d.lw_solver_noscat(
        False, np.full((1, ngpt, ncol), DIFFUSIVITY), np.array([1.0]),
        np.ascontiguousarray(tau), np.ascontiguousarray(lay_source),
        np.ascontiguousarray(lev_source), np.full((ngpt, ncol), sfc_emis),
        np.ascontiguousarray(sfc_source), np.ascontiguousarray(inc))

    return up, dn


def heating(up, dn, plev, kt):
    """K/day in the layers below the TOD, from broadband (nlev, ncol) fluxes."""
    net = dn - up
    return GRAV/CP*DAY*(net[1:kt+1] - net[:kt])/(plev[:kt] - plev[1:kt+1])


# ---------------------------------------------------------------------------- 1D runs
SW_KEYS = ('sfc_dir', 'sfc_dif', 'sfc_up', 'tod_dn', 'tod_up', 'toa_up', 'dhr_max', 'dhr_top')
LW_KEYS = ('sfc_dn', 'sfc_up', 'tod_dn', 'tod_up', 'toa_up', 'dhr_max', 'dhr_top')


def summarise_sw(up, dn, dr, kt, toa_up=None):
    up, dn, dr = up.sum(axis=0), dn.sum(axis=0), dr.sum(axis=0)
    return dict(sfc_dir=dr[0, 0], sfc_dif=dn[0, 0] - dr[0, 0], sfc_up=up[0, 0],
                tod_dn=dn[kt, 0], tod_up=up[kt, 0],
                toa_up=up[-1, 0] if toa_up is None else toa_up), (up, dn)


def summarise_lw(up, dn, kt, toa_up=None):
    up, dn = up.sum(axis=0), dn.sum(axis=0)
    return dict(sfc_dn=dn[0, 0], sfc_up=up[0, 0], tod_dn=dn[kt, 0], tod_up=up[kt, 0],
                toa_up=up[-1, 0] if toa_up is None else toa_up), (up, dn)


def run_sw(kdist, co, atm, cloud, kt, mu0, tsi, nlumps, clear_ref):
    """Every method for one cloud case and one zenith angle. clear_ref holds the clear
    sky per-g-point fluxes at the TOD for the inc method; None on the clear run."""
    toa = (kdist.solar_source*tsi/kdist.solar_source.sum())[:, None]
    alb = atm['sfc_alb']
    nlay = atm['play'].shape[0]
    res, hr = {}, {}

    tau, ssa, asy = optics_sw(kdist, co, atm, cloud)
    up, dn, dr = sw_2stream(tau, ssa, asy, mu0, alb, toa)
    res['ref'], bb = summarise_sw(up, dn, dr, kt)
    hr['ref'] = heating(*bb, atm['plev'], kt)
    tod_g = dict(dir=dr[:, kt]/mu0, dif=dn[:, kt] - dr[:, kt])

    # A self-check: the staged path against the fused solve.
    g_c = gas_concs(atm, atm['h2o'], atm['o3'])
    fused = rte3d.solve_sw(
        kdist, g_c, False, atm['play'], atm['plev'], atm['tlay'],
        mu0=np.full((nlay, 1), mu0), sfc_alb_dir=np.full((1, 1), alb),
        sfc_alb_dif=np.full((1, 1), alb), inc_flux_dir=np.ascontiguousarray(toa),
        cloud_optics=co if cloud['clwp'].max() > 0 else None,
        **({k: v for k, v in cloud.items()} if cloud['clwp'].max() > 0 else {}))
    check = max(np.abs(fused['flux_dn'] - bb[1]).max(), np.abs(fused['flux_up'] - bb[0]).max())

    for n in nlumps:
        grp = groups_above(atm, kt, n)
        t, s, g = lump_sw(tau, ssa, asy, kt, grp)
        up, dn, dr = sw_2stream(t, s, g, mu0, alb, toa)
        res[f'lump{n}'], bb = summarise_sw(up, dn, dr, kt)
        hr[f'lump{n}'] = heating(*bb, atm['plev'], kt)

    for n in nlumps:
        col = naive_column(atm, kt, n)
        cl = pad_cloud(cloud, kt + n)
        t, s, g = optics_sw(kdist, co, col, cl)
        up, dn, dr = sw_2stream(t, s, g, mu0, alb, toa)
        res[f'naive{n}'], bb = summarise_sw(up, dn, dr, kt)
        hr[f'naive{n}'] = heating(*bb, col['plev'], kt)

    inc = tod_g if clear_ref is None else clear_ref
    below = {k: sub(atm[k], 0, kt + (k in ('plev', 'tlev'))) for k in
             ('play', 'plev', 'tlay', 'tlev', 'h2o', 'o3')}
    below['scalars'] = atm['scalars']
    t, s, g = optics_sw(kdist, co, below, {k: sub(v, 0, kt) for k, v in cloud.items()})
    up, dn, dr = sw_2stream(t, s, g, mu0, alb, inc['dir'], np.ascontiguousarray(inc['dif']))
    res['inc'], bb = summarise_sw(up, dn, dr, kt, toa_up=np.nan)
    hr['inc'] = heating(*bb, below['plev'], kt)

    return res, hr, tod_g, check


def run_lw(kdist, co, atm, cloud, kt, nlumps, clear_inc):
    tsfc, emis = atm['tsfc'], atm['sfc_emis']
    nlay = atm['play'].shape[0]
    res, hr = {}, {}

    o = optics_lw(kdist, co, atm, cloud, tsfc)
    up, dn = lw_noscat(o['tau'], o['lay_source'], o['lev_source'], emis, o['sfc_source'],
                       np.zeros((kdist.ngpt, 1)))
    res['ref'], bb = summarise_lw(up, dn, kt)
    hr['ref'] = heating(*bb, atm['plev'], kt)
    tod_dn_g = dn[:, kt]

    g_c = gas_concs(atm, atm['h2o'], atm['o3'])
    fused = rte3d.solve_lw(
        kdist, g_c, False, atm['play'], atm['plev'], atm['tlay'], atm['tlev'], tsfc,
        secants=np.full((1, 1), DIFFUSIVITY), weights=np.array([1.0]),
        sfc_emis=np.full((1, 1), emis),
        cloud_optics=co if cloud['clwp'].max() > 0 else None,
        **({k: v for k, v in cloud.items()} if cloud['clwp'].max() > 0 else {}))
    check = max(np.abs(fused['flux_dn'] - bb[1]).max(), np.abs(fused['flux_up'] - bb[0]).max())

    # The rte3d lumped cell. The air above, alone over a black floor that emits nothing:
    # its downward flux out of the bottom enters the column below, and the column's
    # upward flux at the TOD leaves through the summed optical depth, plus what the
    # lumped air itself emits upward.
    ngpt = kdist.ngpt
    up_a, dn_a = lw_noscat(o['tau'][:, kt:], o['lay_source'][:, kt:], o['lev_source'][:, kt:],
                           1.0, np.zeros((ngpt, 1)), np.zeros((ngpt, 1)))
    up_b, dn_b = lw_noscat(o['tau'][:, :kt], o['lay_source'][:, :kt], o['lev_source'][:, :kt+1],
                           emis, o['sfc_source'], dn_a[:, 0])
    trans = np.exp(-DIFFUSIVITY*o['tau'][:, kt:].sum(axis=1))
    toa_up = (up_b[:, kt]*trans + up_a[:, -1]).sum()
    res['lump'], bb = summarise_lw(up_b, dn_b, kt, toa_up=toa_up)
    hr['lump'] = heating(*bb, atm['plev'][:kt+1], kt)

    for n in nlumps:
        col = naive_column(atm, kt, n)
        oc = optics_lw(kdist, co, col, pad_cloud(cloud, kt + n), tsfc)
        up, dn = lw_noscat(oc['tau'], oc['lay_source'], oc['lev_source'], emis,
                           oc['sfc_source'], np.zeros((ngpt, 1)))
        res[f'naive{n}'], bb = summarise_lw(up, dn, kt)
        hr[f'naive{n}'] = heating(*bb, col['plev'], kt)

    inc = tod_dn_g if clear_inc is None else clear_inc
    up, dn = lw_noscat(o['tau'][:, :kt], o['lay_source'][:, :kt], o['lev_source'][:, :kt+1],
                       emis, o['sfc_source'], inc)
    res['inc'], bb = summarise_lw(up, dn, kt, toa_up=np.nan)
    hr['inc'] = heating(*bb, atm['plev'][:kt+1], kt)

    return res, hr, tod_dn_g, check


def finish(res, hr, keys):
    """Add the heating-rate errors below the TOD to every method's summary."""
    for m in res:
        d = hr[m][:, 0] - hr['ref'][:, 0]
        res[m]['dhr_max'] = np.abs(d).max()
        res[m]['dhr_top'] = d[-1]

    return res


def print_table(title, res, keys):
    print(f'\n{title}')
    print(f'  {"":8s}' + ''.join(f'{k:>10s}' for k in keys))
    ref = res['ref']
    for m, r in res.items():
        if m == 'ref':
            row = ''.join(f'{r[k]:10.2f}' if not k.startswith('dhr') else f'{"":>10s}'
                          for k in keys)
        else:
            row = ''.join(
                f'{"-":>10s}' if np.isnan(r[k]) else
                (f'{r[k]:10.4f}' if k.startswith('dhr') else f'{r[k] - ref[k]:+10.3f}')
                for k in keys)
        print(f'  {m:8s}{row}')


# ---------------------------------------------------------------------------- ray tracer
def run_rt(kdists, cos, atm1, kt, mu0, tsi, ppp, nseed, nside, dx, nmus, nlump_angles):
    """Full box against lumped box on a uniform nside x nside domain, per cloud case."""
    ncol = nside*nside
    atm = read_column(atm1['path'], ncol)
    nlay = atm['play'].shape[0]
    z = atm['z_lev']
    g_c = gas_concs(atm, atm['h2o'], atm['o3'])
    ksw, klw = kdists
    cosw, colw = cos
    toa_src = ksw.solar_source*tsi/ksw.solar_source.sum()

    # The angles of the longwave's plane-parallel solves: the g-points left untraced and
    # the lumped air above the box. One is the diffusivity angle microhh uses; more are
    # Gauss points in mu, which is what the traced g-points effectively integrate over.
    if nmus == 1:
        secants, weights = np.array([DIFFUSIVITY]), np.array([1.0])
    else:
        x, w = np.polynomial.legendre.leggauss(nmus)
        mu = 0.5*(x + 1)
        secants, weights = 1/mu, mu*w/(mu*w).sum()
    secants = np.ascontiguousarray(np.repeat(secants[:, None], ncol, axis=1))

    out = {}
    for name, lwp in CASES:
        cloud = make_cloud(atm, lwp)
        ckw = {} if lwp == 0 else dict(cloud)
        for box, nz in (('full', nlay), ('lumped', kt + 1)):
            zl = np.ascontiguousarray(z[:nz+1])
            sw, lw = [], []
            for s in range(nseed):
                r = rte3d.solve_sw_rt(
                    ksw, g_c, False, atm['play'], atm['plev'], atm['tlay'],
                    mu0=mu0, azi=0.0, sfc_alb_dir=np.full((1, ncol), atm['sfc_alb']),
                    toa_src=toa_src, nx=nside, ny=nside, nz=nz, dx=dx, dy=dx, z_lev=zl,
                    photons_per_pixel=ppp, seed=1000*s + nz,
                    cloud_optics=cosw if lwp > 0 else None, **ckw)
                dz = np.diff(zl)[:kt, None]
                # W/m2 absorbed in the top resolved layer to K/day.
                to_hr = GRAV/CP*DAY/(atm['plev'][kt-1, 0] - atm['plev'][kt, 0])
                absb = ((r['rt_flux_abs_dir'] + r['rt_flux_abs_dif'])[:kt]*dz)
                sw.append([r['rt_flux_sfc_dir'].mean(), r['rt_flux_sfc_dif'].mean(),
                           r['rt_flux_sfc_up'].mean(), r['rt_flux_toa_up'].mean(),
                           absb.sum(axis=0).mean(), absb[-1].mean()*to_hr])

                r = rte3d.solve_lw_rt(
                    klw, g_c, False, atm['play'], atm['plev'], atm['tlay'], atm['tlev'],
                    atm['tsfc'], sfc_emis=np.full((1, ncol), atm['sfc_emis']),
                    secants=secants, weights=weights,
                    min_mfp_grid_ratio=1.0, nx=nside, ny=nside, nz=nz, dx=dx, dy=dx,
                    z_lev=zl, photons_per_pixel=ppp, seed=1000*s + nz + 7,
                    n_lump_angles=nlump_angles,
                    cloud_optics=colw if lwp > 0 else None, **ckw)
                absb = r['rt_lw_flux_abs'][:kt]*dz
                lw.append([r['rt_lw_flux_sfc_dn'].mean(), r['rt_lw_flux_sfc_up'].mean(),
                           r['rt_lw_flux_toa_up'].mean(),
                           absb.sum(axis=0).mean(), absb[-1].mean()*to_hr])
            out[(name, box)] = (np.array(sw), np.array(lw))

    sw_keys = ('sfc_dir', 'sfc_dif', 'sfc_up', 'toa_up', 'abs<TOD', 'hr_top')
    lw_keys = ('sfc_dn', 'sfc_up', 'toa_up', 'abs<TOD', 'hr_top')
    for band, keys, i in (('SW', sw_keys, 0), ('LW', lw_keys, 1)):
        extra = (f', mu0 = {mu0}' if band == 'SW' else
                 f', {nmus} angle(s) plane-parallel, lumped air '
                 + (f'{nlump_angles} Gauss angles' if nlump_angles else 'the same'))
        print(f'\nRay tracer {band}{extra}: '
              f'{nside}x{nside} columns, {ppp} photons per pixel, {nseed} seeds. '
              'lumped - full, with 2 sigma of that difference over the seeds. '
              'abs<TOD is W/m2 absorbed below the TOD, hr_top the heating rate (K/day) of the top resolved layer.')
        print(f'  {"":16s}' + ''.join(f'{k:>18s}' for k in keys))
        for name, _ in CASES:
            f, l = out[(name, 'full')][i], out[(name, 'lumped')][i]
            print(f'  {name + " full":16s}' + ''.join(f'{v:18.3f}' for v in f.mean(axis=0)))
            diff = l.mean(axis=0) - f.mean(axis=0)
            err = 2*np.sqrt(l.var(axis=0, ddof=1)/nseed + f.var(axis=0, ddof=1)/nseed)
            print(f'  {name + " lumped":16s}' +
                  ''.join(f'{d:+9.3f} +-{e:6.3f}' for d, e in zip(diff, err)))

    return out


# ---------------------------------------------------------------------------- main
def plot(hr_sw, hr_lw, atm, kt, mu0_plot, path):
    require_plotting()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    z = atm['z_lay'][:kt]/1000
    fig, axes = plt.subplots(2, len(CASES), figsize=(4*len(CASES), 8), sharey=True)
    for j, (name, _) in enumerate(CASES):
        for i, (band, hr) in enumerate((('SW', hr_sw[(name, mu0_plot)]), ('LW', hr_lw[name]))):
            ax = axes[i, j]
            for m, v in hr.items():
                if m != 'ref':
                    ax.plot(v[:, 0] - hr['ref'][:, 0], z, label=m)
            ax.axvline(0, color='k', lw=0.5)
            ax.set_title(f'{band} {name}' + (f', mu0={mu0_plot}' if band == 'SW' else ''))
            ax.set_xlabel('heating rate - ref (K/day)')
        axes[i, 0].set_ylabel('z (km)')
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f'\nWrote {path}')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input', default=DEFAULT_INPUT, help='rcemip_input.nc')
    p.add_argument('--tod', type=float, default=3000.0,
                   help='height of the top of domain in m, snapped to the nearest level '
                        '(default: %(default)s)')
    p.add_argument('--mu0', type=float, nargs='+', default=[1.0, 0.5, 0.2],
                   help='cosines of the solar zenith angle (default: %(default)s)')
    p.add_argument('--tsi', type=float, default=1361.0,
                   help='total solar irradiance, W/m2 (default: %(default)s)')
    p.add_argument('--nlump', type=int, nargs='+', default=[1, 2, 4, 8],
                   help='numbers of layers to lump the air above the TOD into '
                        '(default: %(default)s)')
    p.add_argument('--no-rt', action='store_true', help='skip the ray tracer')
    p.add_argument('--rt-mu0', type=float, default=0.5,
                   help='mu0 of the ray tracer runs (default: %(default)s)')
    p.add_argument('--rt-photons', type=int, default=4096,
                   help='ray tracer photons per pixel (default: %(default)s)')
    p.add_argument('--rt-seeds', type=int, default=8,
                   help='independent ray tracer runs per box, for the noise '
                        '(default: %(default)s)')
    p.add_argument('--rt-nside', type=int, default=4,
                   help='ray tracer domain of nside x nside columns (default: %(default)s)')
    p.add_argument('--rt-nmus', type=int, default=1,
                   help='angles of the ray tracer\'s longwave plane-parallel solves, which '
                        'include the lumped air: 1 is the diffusivity angle, as microhh '
                        'uses, more are Gauss points (default: %(default)s)')
    p.add_argument('--rt-lump-angles', type=int, default=0,
                   help='Gauss angles of the lumped air alone (n_lump_angles); 0 uses '
                        'those of --rt-nmus (default: %(default)s)')
    p.add_argument('--plot', action='store_true',
                   help='write tod_lumping_heating.png: heating-rate errors below the TOD')
    args = p.parse_args()

    atm = read_column(args.input)
    atm['path'] = args.input
    kt = int(np.argmin(np.abs(atm['z_lev'] - args.tod)))
    nlay = atm['play'].shape[0]

    g0 = gas_concs(atm, atm['h2o'], atm['o3'])
    ksw = rte3d.load_kdist(read_kdist(os.path.join(DATA, 'rrtmgp-gas-sw-g224.nc')), g0)
    klw = rte3d.load_kdist(read_kdist(os.path.join(DATA, 'rrtmgp-gas-lw-g256.nc')), g0)
    cosw = rte3d.load_cloud_optics(read_cloud_optics(os.path.join(DATA, 'rrtmgp-clouds-sw-bnd.nc')))
    colw = rte3d.load_cloud_optics(read_cloud_optics(os.path.join(DATA, 'rrtmgp-clouds-lw-bnd.nc')))

    runtime = rte3d.runtime()
    print(f'RCEMIP column, {nlay} layers to {atm["z_lev"][-1]/1000:.0f} km. '
          f'TOD at level {kt}, z = {atm["z_lev"][kt]:.0f} m, p = {atm["plev"][kt, 0]/100:.1f} hPa; '
          f'{nlay - kt} layers above it. [{runtime.backend}, {runtime.precision}]')
    print(f'Cloud: liquid, re = {RELIQ} um, in the layers between {CLOUD_BOT:.0f} and '
          f'{CLOUD_TOP:.0f} m. TSI = {args.tsi} W/m2, albedo {atm["sfc_alb"]}, '
          f'emissivity {atm["sfc_emis"]}.')
    print('ref rows are absolute (W/m2); the others are the difference with ref. dhr_max is '
          'the largest |heating-rate error| below the TOD and dhr_top the error in the '
          'layer just below it, both K/day.')

    checks = []
    hr_sw, hr_lw, tables = {}, {}, {}
    for mu0 in args.mu0:
        clear_g = None
        for name, lwp in CASES:
            cloud = make_cloud(atm, lwp)
            res, hr, tod_g, chk = run_sw(ksw, cosw, atm, cloud, kt, mu0, args.tsi,
                                         args.nlump, clear_g)
            if lwp == 0:
                clear_g = tod_g
            checks.append(chk)
            hr_sw[(name, mu0)] = hr
            tables[('sw', name, mu0)] = finish(res, hr, SW_KEYS)
            print_table(f'SW {name}, mu0 = {mu0}', tables[('sw', name, mu0)], SW_KEYS)

    clear_g = None
    for name, lwp in CASES:
        cloud = make_cloud(atm, lwp)
        res, hr, tod_g, chk = run_lw(klw, colw, atm, cloud, kt, args.nlump, clear_g)
        if lwp == 0:
            clear_g = tod_g
        checks.append(chk)
        hr_lw[name] = hr
        tables[('lw', name)] = finish(res, hr, LW_KEYS)
        print_table(f'LW {name}', tables[('lw', name)], LW_KEYS)

    print(f'\nSelf-check, staged ref against the fused solve: max |flux difference| = '
          f'{max(checks):.2e} W/m2')

    if args.plot:
        mu0_plot = 0.5 if 0.5 in args.mu0 else args.mu0[0]
        plot(hr_sw, hr_lw, atm, kt, mu0_plot, os.path.join(HERE, 'tod_lumping_heating.png'))

    if not args.no_rt:
        run_rt((ksw, klw), (cosw, colw), atm, kt, args.rt_mu0, args.tsi,
               args.rt_photons, args.rt_seeds, args.rt_nside, 500.0, args.rt_nmus,
               args.rt_lump_angles)

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
