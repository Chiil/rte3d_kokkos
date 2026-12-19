"""Read and solve an arbitrary case supplied as a NetCDF file.

The file layout is the one the test executable of rte-rrtmgp-cpp reads, so cases
written for it run here unchanged:

    dimensions   x, y, lay, lev            (or col, lay, lev for a flat column list)
    profiles     p_lay, p_lev, t_lay, t_lev            (lay|lev, y, x)
    gases        vmr_<name>                            scalar, (lay), or (lay, y, x)
    clouds       lwp, iwp, rel, dei                    (lay, y, x)
    longwave     t_sfc (y, x), emis_sfc (y, x, band_lw)
    shortwave    mu0 (y, x), sfc_alb_dir, sfc_alb_dif  (y, x, band_sw)
                 tsi (y, x) or tsi_scaling             (scalar)
    optional     col_dry                               (lay, y, x)
                 sfc_type                              (y, x), ray tracer only

Columns are flattened as x fastest, which is what `(lay, y, x)` already is in memory,
so the reshape is free and the output can be folded back the same way.

Ice size is `dei`, an effective *diameter*, as RRTMGP's current coefficient files
document it; `rei` is accepted as a fallback name for the same quantity and passed
through unchanged. Aerosols are not read: rte3d has no aerosol optics yet.
"""
import numpy as np
import xarray as xr

# The single-angle longwave quadrature, gauss_Ds and gauss_wts in mo_rte_lw.F90.
LW_SECANT = 1.0/0.6096748751


def read_case(path):
    """Read one case file into the arrays rte3d takes.

    Everything is (nlay, ncol) or (nlev, ncol); the boundary conditions are (ncol,) or
    (nbnd, ncol). Only what the file provides is present in the result, so a clear-sky
    or longwave-only case is simply a file with fewer variables.
    """
    d = xr.open_dataset(path)

    gridded = 'col' not in d.sizes
    if gridded:
        nx = int(d.sizes.get('x', 1))
        ny = int(d.sizes.get('y', 1))
    else:
        nx, ny = int(d.sizes['col']), 1
    ncol = nx*ny

    def field(name):
        """A (lay|lev, y, x) field as (nlay|nlev, ncol)."""
        return np.ascontiguousarray(d[name].values.astype(np.float64).reshape(-1, ncol))

    def surface(name):
        return np.ascontiguousarray(d[name].values.astype(np.float64).reshape(ncol))

    def by_band(name):
        """A (y, x, band) field as (nbnd, ncol). The file has the band fastest."""
        v = d[name].values.astype(np.float64).reshape(ncol, -1)
        return np.ascontiguousarray(v.T)

    # How a column index folds back to the file's own horizontal layout, so the
    # output can be written the way the input was read.
    atm = dict(nx=nx, ny=ny, ncol=ncol,
               dims=('y', 'x') if gridded else ('col',),
               shape=(ny, nx) if gridded else (ncol,),
               play=field('p_lay'), plev=field('p_lev'),
               tlay=field('t_lay'), tlev=field('t_lev'))

    atm['nlay'] = atm['play'].shape[0]
    atm['nlev'] = atm['plev'].shape[0]

    # Which end of the profile is the top. Both orientations are supported throughout,
    # so this is read from the data rather than assumed.
    atm['top_at_1'] = bool(atm['play'][0, 0] < atm['play'][-1, 0])

    if 'col_dry' in d:
        atm['col_dry'] = field('col_dry')

    atm['gases'] = {}
    for name, var in d.variables.items():
        if not name.startswith('vmr_'):
            continue
        gas = name[len('vmr_'):]
        values = var.values.astype(np.float64)
        if values.ndim == 0:
            atm['gases'][gas] = float(values)
        elif values.ndim == 1:
            atm['gases'][gas] = np.ascontiguousarray(values)
        else:
            atm['gases'][gas] = field(name)

    ice = 'dei' if 'dei' in d else 'rei'
    if 'lwp' in d:
        atm.update(lwp=field('lwp'), iwp=field('iwp'),
                   rel=field('rel'), dei=field(ice))

    if 't_sfc' in d:
        atm['tsfc'] = surface('t_sfc')
    if 'emis_sfc' in d:
        atm['sfc_emis'] = by_band('emis_sfc')

    if 'mu0' in d:
        atm['mu0'] = surface('mu0')
    if 'azi' in d:
        atm['azi'] = surface('azi')
    if 'sfc_alb_dir' in d:
        atm['sfc_alb_dir'] = by_band('sfc_alb_dir')
        atm['sfc_alb_dif'] = by_band(
            'sfc_alb_dif' if 'sfc_alb_dif' in d else 'sfc_alb_dir')

    # How the surface reflects in the shortwave ray tracer: 0 Lambertian, 1 specular
    # water, 2 specular water with a Lambertian albedo below. All Lambertian if absent.
    if 'sfc_type' in d:
        atm['sfc_type'] = np.ascontiguousarray(d['sfc_type'].values.astype(np.int32).reshape(ncol))

    # The incoming solar flux is given either as an absolute irradiance per column or
    # as a factor on the k-distribution's own; both end up as a per-column factor once
    # the k-distribution is known.
    if 'tsi' in d:
        atm['tsi'] = surface('tsi')
    elif 'tsi_scaling' in d:
        atm['tsi_scaling'] = np.full(ncol, float(d['tsi_scaling'].values))

    atm['grid'] = read_grid(d, atm, nx, ny)

    return atm


def read_grid(d, atm, nx, ny):
    """The Cartesian grid the ray tracer needs, or None if the file does not carry it.

    The tracer works on a box of equally spaced cells in x and y, over face heights zh
    that may be spaced as they like, which the two-stream solver never asks about, so a
    file may leave it out. The vertical is the `z` dimension: those cells are resolved
    in three dimensions and everything above them is lumped into one more cell on top,
    as deep as the one below it, which is how rte-rrtmgp-cpp reads the same files.

    ngrid_x/y/z give the null-collision grid; a file without them gets the default.
    """
    if 'xh' not in d or 'zh' not in d:
        return None

    def spacing(name, default):
        if name not in d:
            return default

        edges = d[name].values.astype(np.float64)
        return float(edges[1] - edges[0])

    nz_in = int(d.sizes['z'])
    dx = spacing('xh', 1.0)

    z_lev = d['zh'].values.astype(np.float64)[:nz_in + 1]
    lumped = nz_in < atm['nlay']
    if lumped:
        z_lev = np.append(z_lev, 2.0*z_lev[-1] - z_lev[-2])

    return dict(nx=nx, ny=ny,
                nz=nz_in + 1 if lumped else nz_in,
                dx=dx, dy=spacing('yh', dx), z_lev=z_lev,
                kn_x=int(d['ngrid_x'].values) if 'ngrid_x' in d else 0,
                kn_y=int(d['ngrid_y'].values) if 'ngrid_y' in d else 0,
                kn_z=int(d['ngrid_z'].values) if 'ngrid_z' in d else 0)


def make_gas_concs(rte3d, atm, gas_names=None):
    """The gases the file provides, optionally filtered to those a k-distribution knows.

    A k-distribution rejects gases it has no coefficients for, and the longwave and
    shortwave ones do not carry the same list, so pass the list from the file dict.
    """
    g = rte3d.Gas_concs()
    for name, value in atm['gases'].items():
        if gas_names is None or name in gas_names:
            g.set_vmr(name, value)

    return g


def gpoint_bands(f):
    """0-based band index for every g-point, from a k-distribution file dict.

    The file's band2gpt is 1-based and inclusive on both ends, as stored.
    """
    band2gpt = f['band2gpt']
    out = np.empty(int(band2gpt.max()), dtype=np.intp)
    for band, (first, last) in enumerate(band2gpt):
        out[first-1:last] = band

    return out


def expand_bands(per_band, gpt_band):
    """(nbnd, ncol) boundary condition -> the (ngpt, ncol) the solvers take.

    The band count is checked here: a file whose surface fields are resolved on the
    other band's grid indexes cleanly and would otherwise be used as it stands.
    """
    nbnd = int(gpt_band[-1]) + 1
    if per_band.shape[0] != nbnd:
        raise ValueError(
            f'A surface field is given on {per_band.shape[0]} bands where this '
            f'k-distribution has {nbnd}.')

    return np.ascontiguousarray(per_band[gpt_band])


def cloud_args(cloud_optics, atm):
    """The clouds as the solvers take them: the coefficient tables and the case's water
    paths and particle sizes. The solvers compute the optical properties themselves, on
    the device, so they never pass through numpy.

    The coefficient file has to be a -bnd one, since the properties are by band.
    """
    if cloud_optics is None:
        return {}

    return dict(cloud_optics=cloud_optics, clwp=atm['lwp'], ciwp=atm['iwp'],
                reliq=atm['rel'], dgice=atm['dei'])


def solve_lw(rte3d, kdist, gas_concs, atm, gpt_band,
             cloud_optics=None, byband=False, scattering=False, delta_cloud=False):
    """Longwave fluxes for the case. Returns the solver's dict as it stands.

    Without scattering the solver is the multi-angle no-scattering one and clouds enter
    as an optical depth alone. With it the two-stream solver takes over and clouds keep
    their single-scattering albedo and asymmetry, which is what lw-scattering selects
    in rte-rrtmgp-cpp's ini files; delta scaling then applies to them, as it does there.

    Besides the fluxes, the dict holds solve_time: the solver's own device time, which
    leaves out the copies to and from numpy, as rte-rrtmgp-cpp's timer does.
    """

    return rte3d.solve_lw(
        kdist, gas_concs, atm['top_at_1'],
        atm['play'], atm['plev'], atm['tlay'], atm['tlev'], atm['tsfc'],
        secants=np.full((1, atm['ncol']), LW_SECANT),
        weights=np.array([1.0]),
        sfc_emis=expand_bands(atm['sfc_emis'], gpt_band),
        col_dry=atm.get('col_dry'), byband=byband, scattering=scattering,
        delta_cloud=delta_cloud, **cloud_args(cloud_optics, atm))


def solve_sw(rte3d, kdist, gas_concs, atm, gpt_band,
             cloud_optics=None, byband=False, delta_cloud=True):
    """Shortwave fluxes for the case.

    Night-time columns -- those with mu0 at or below zero -- are solved with mu0 = 1
    and zeroed afterwards, as the reference drivers do; their fluxes are meaningless
    rather than wrong. solve_time is as for solve_lw.
    """
    ngpt, ncol, nlay = kdist.ngpt, atm['ncol'], atm['nlay']

    daytime = atm['mu0'] > 0.0
    mu0 = np.where(daytime, atm['mu0'], 1.0)

    solar = np.array(kdist.solar_source, dtype=np.float64)
    toa = np.broadcast_to(solar[:, None], (ngpt, ncol))*scaling(kdist, atm)[None, :]

    out = rte3d.solve_sw(
        kdist, gas_concs, atm['top_at_1'],
        atm['play'], atm['plev'], atm['tlay'],
        mu0=np.ascontiguousarray(np.broadcast_to(mu0[None, :], (nlay, ncol))),
        sfc_alb_dir=expand_bands(atm['sfc_alb_dir'], gpt_band),
        sfc_alb_dif=expand_bands(atm['sfc_alb_dif'], gpt_band),
        inc_flux_dir=np.ascontiguousarray(toa),
        col_dry=atm.get('col_dry'), byband=byband, delta_cloud=delta_cloud,
        **cloud_args(cloud_optics, atm))

    for name, flux in out.items():
        if name.startswith('flux'):
            flux[..., ~daytime] = 0.0

    return out


def solve_lw_rt(rte3d, kdist, gas_concs, atm, gpt_band, cloud_optics=None,
                photons_per_pixel=256, independent_column=False, scattering=False,
                min_mfp_grid_ratio=0.0, delta_cloud=False):
    """Longwave fluxes for the case, from the Monte Carlo ray tracer.

    The counterpart of solve_sw_rt, and it returns the same shape of answer: the
    surface and top-of-domain fluxes, (ncol) each, and rt_flux_net, the net absorbed
    flux per unit height, (nz, ncol). The longwave has no direct beam and no separate
    absorption of one, so there is one three-dimensional field rather than two, and it
    is signed -- negative where a cell emits more than it absorbs.

    Clouds are absorption-only unless scattering is asked for, which is what
    lw-scattering does in rte-rrtmgp-cpp's ini files. delta_cloud then decides whether
    they are delta-scaled, exactly as it does for solve_lw, so that the two transports
    see the same clouds.

    min_mfp_grid_ratio skips the g-points whose gas is opaque within a grid cell and
    solves those with the plane-parallel no-scattering solver instead: there is no
    horizontal transport left to resolve, so tracing them buys nothing but noise. Zero
    traces the whole spectrum; rte-rrtmgp-cpp's own default is 1.

    The atmosphere above the box is lumped into the box's top cell, as it is in the
    shortwave. That cell emits down and up what a plane-parallel solve of the air it
    stands in for says it does, so it sends into the box what that air sends.
    """
    if atm.get('grid') is None:
        raise SystemExit(
            'The ray tracer needs the Cartesian grid: give x, xh, y, yh, z and zh in '
            'the input file. cases/make_input.py writes them.')

    return rte3d.solve_lw_rt(
        kdist, gas_concs, atm['top_at_1'],
        atm['play'], atm['plev'], atm['tlay'], atm['tlev'], atm['tsfc'],
        sfc_emis=expand_bands(atm['sfc_emis'], gpt_band),
        secants=np.full((1, atm['ncol']), LW_SECANT),
        weights=np.array([1.0]),
        min_mfp_grid_ratio=min_mfp_grid_ratio,
        scattering=scattering,
        photons_per_pixel=photons_per_pixel,
        independent_column=independent_column, delta_cloud=delta_cloud,
        col_dry=atm.get('col_dry'), **atm['grid'], **cloud_args(cloud_optics, atm))


def solve_sw_rt(rte3d, kdist, gas_concs, atm, gpt_band, cloud_optics=None,
                delta_cloud=True, photons_per_pixel=256, independent_column=False):
    """Shortwave fluxes for the case, from the Monte Carlo ray tracer.

    The tracer follows photons through the whole domain at once, so unlike the
    two-stream solver it takes one sun for all of it: mu0, the azimuth and the solar
    irradiance are read from the first column. What comes back is the surface and
    top-of-domain fluxes, (ncol) each, and the absorbed flux per unit height,
    (nz, ncol) -- not a profile per column, since there is no such thing here.
    """
    if atm.get('grid') is None:
        raise SystemExit(
            'The ray tracer needs the Cartesian grid: give x, xh, y, yh, z and zh in '
            'the input file. cases/make_input.py writes them.')

    solar = np.array(kdist.solar_source, dtype=np.float64)
    toa_src = solar*scaling(kdist, atm)[0]

    return rte3d.solve_sw_rt(
        kdist, gas_concs, atm['top_at_1'],
        atm['play'], atm['plev'], atm['tlay'],
        mu0=float(atm['mu0'][0]),
        azi=float(atm['azi'][0]) if 'azi' in atm else 0.0,
        sfc_alb_dir=expand_bands(atm['sfc_alb_dir'], gpt_band),
        sfc_type=atm.get('sfc_type'),
        toa_src=toa_src,
        photons_per_pixel=photons_per_pixel,
        independent_column=independent_column,
        delta_cloud=delta_cloud,
        col_dry=atm.get('col_dry'), **atm['grid'], **cloud_args(cloud_optics, atm))


def require_grid(atm):
    if atm.get('grid') is None:
        raise SystemExit(
            'The ray tracer needs the Cartesian grid: give x, xh, y, yh, z and zh in '
            'the input file. cases/make_input.py writes them.')


def make_camera(rte3d, settings):
    """A camera from a settings dict, as run_case.py reads it from [camera]."""
    return rte3d.Camera(
        settings['type'], settings['nx'], settings['ny'],
        position=tuple(float(v) for v in settings['position']),
        yaw=settings['yaw'], pitch=settings['pitch'], roll=settings['roll'],
        fov=settings['fov'])


def solve_lw_bw(rte3d, kdist, gas_concs, atm, gpt_band, camera, cloud_optics=None,
                photons_per_pixel=64, scattering=False, delta_cloud=False, bands=()):
    """A longwave radiance image of the case from camera, by the backward tracer.

    The scene is solve_lw_rt's: the same gas optics, clouds and lumped top cell.
    Returns lw_radiance, (camera.ny, camera.nx) in W/m2/sr, summed over the spectrum,
    or over the 0-based bands given; window_bands picks those of a wavelength range.
    """
    require_grid(atm)

    return rte3d.solve_lw_bw(
        kdist, gas_concs, atm['top_at_1'],
        atm['play'], atm['plev'], atm['tlay'], atm['tlev'], atm['tsfc'],
        sfc_emis=expand_bands(atm['sfc_emis'], gpt_band),
        secants=np.full((1, atm['ncol']), LW_SECANT),
        weights=np.array([1.0]),
        camera=camera, scattering=scattering,
        photons_per_pixel=photons_per_pixel, delta_cloud=delta_cloud,
        bands=[int(b) for b in bands],
        col_dry=atm.get('col_dry'), **atm['grid'], **cloud_args(cloud_optics, atm))


def window_bands(band_lims_wavenum, wavelengths):
    """The 0-based bands lying wholly inside a wavelength range in micron, and the
    wavenumbers they span [cm-1]. For 8 to 14 micron, the window a thermal camera
    looks through, that is 820 to 1180 cm-1 in RRTMGP's longwave bands."""
    lo, hi = sorted(float(w) for w in wavelengths)
    if lo <= 0.0:
        raise ValueError('The window\'s wavelengths have to be positive')

    wn_lo, wn_hi = 1e4/hi, 1e4/lo
    lims = np.sort(np.asarray(band_lims_wavenum, dtype=np.float64), axis=1)
    bands = [i for i, (a, b) in enumerate(lims) if a >= wn_lo and b <= wn_hi]
    if not bands:
        raise ValueError(f'No band lies wholly between {lo:g} and {hi:g} micron')

    return bands, (float(lims[bands, 0].min()), float(lims[bands, 1].max()))


def solve_sw_bw(rte3d, kdist, gas_concs, atm, gpt_band, camera, cloud_optics=None,
                delta_cloud=True, photons_per_pixel=64):
    """A shortwave radiance image of the case from camera, by the backward tracer.

    One sun for the whole domain, read from the first column, as for solve_sw_rt.
    Returns sw_radiance, (camera.ny, camera.nx) in W/m2/sr, summed over the spectrum.
    """
    require_grid(atm)

    solar = np.array(kdist.solar_source, dtype=np.float64)
    toa_src = solar*scaling(kdist, atm)[0]

    return rte3d.solve_sw_bw(
        kdist, gas_concs, atm['top_at_1'],
        atm['play'], atm['plev'], atm['tlay'],
        mu0=float(atm['mu0'][0]),
        azi=float(atm['azi'][0]) if 'azi' in atm else 0.0,
        sfc_alb_dir=expand_bands(atm['sfc_alb_dir'], gpt_band),
        sfc_type=atm.get('sfc_type'),
        toa_src=toa_src, camera=camera,
        photons_per_pixel=photons_per_pixel, delta_cloud=delta_cloud,
        col_dry=atm.get('col_dry'), **atm['grid'], **cloud_args(cloud_optics, atm))


def solve_sw_bw_xyz(rte3d, kdist, gas_concs, atm, gpt_band, camera, band_lims_wavenum,
                    cloud_optics=None, delta_cloud=True, photons_per_pixel=64, n_sub=3):
    """True colour of the case from camera: X, Y and Z images by the backward tracer.

    The scene is solve_sw_bw's. band_lims_wavenum is the k-distribution file's, as
    read_kdist gives it. Returns xyz, (3, camera.ny, camera.nx).
    """
    require_grid(atm)

    solar = np.array(kdist.solar_source, dtype=np.float64)
    toa_src = solar*scaling(kdist, atm)[0]

    return rte3d.solve_sw_bw_xyz(
        kdist, gas_concs, atm['top_at_1'],
        atm['play'], atm['plev'], atm['tlay'],
        mu0=float(atm['mu0'][0]),
        azi=float(atm['azi'][0]) if 'azi' in atm else 0.0,
        sfc_alb_dir=expand_bands(atm['sfc_alb_dir'], gpt_band),
        sfc_type=atm.get('sfc_type'),
        toa_src=toa_src, band_lims_wavenum=band_lims_wavenum, camera=camera,
        photons_per_pixel=photons_per_pixel, delta_cloud=delta_cloud, n_sub=n_sub,
        col_dry=atm.get('col_dry'), **atm['grid'], **cloud_args(cloud_optics, atm))


def scaling(kdist, atm):
    """Per-column factor on the k-distribution's own solar source.

    A case that gives `tsi` sets the absolute irradiance and the factor follows from
    the k-distribution's total; one that gives `tsi_scaling` sets the factor directly;
    a case that gives neither uses the k-distribution unscaled.
    """
    if 'tsi' in atm:
        return atm['tsi']/np.array(kdist.solar_source, dtype=np.float64).sum()
    if 'tsi_scaling' in atm:
        return atm['tsi_scaling']

    return np.ones(atm['ncol'])
