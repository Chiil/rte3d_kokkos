"""The longwave backward (camera) ray tracer.

There is no Fortran oracle for this one either, so the tests are the physics. The
backward walk has closed forms that are sharper than the forward tracer's: a ray that
crosses a non-scattering isothermal slab sees B*(1 - exp(-tau/mu)) along its own
direction, which pins one angle at a time rather than the angular integral. Radiative
equilibrium, where every ray sees the same radiance whatever it meets, holds exactly
for a non-scattering scene and in the mean for a scattering one. And the angular
integral of the radiance leaving the top is the outgoing flux the forward tracer
scores, which ties the two tracers together.
"""
import numpy as np
import pytest

NX = NY = 8
NZ = 16
NCOL = NX*NY
DX = DY = DZ = 100.0
Z_LEV = np.arange(NZ + 1)*DZ

B = 100.0


def exact_rtol(rte3d):
    """Tolerance for an image the walk computes exactly, up to round-off."""
    return 1e-5 if rte3d.runtime().precision == 'single' else 1e-10


def stretched(nz=NZ, depth=NZ*DZ, ratio=1.2):
    dz = ratio**np.arange(nz)
    return np.append(0.0, np.cumsum(dz))*depth/dz.sum()


def uniform(value, nlay=NZ):
    return np.full((nlay, NCOL), float(value))


def toa_camera(rte3d, mu=1.0, n=NX, yaw=0.0):
    """Parallel rays down from the top of the box at cosine mu off the vertical."""
    return rte3d.Camera('toa', n, n, pitch=np.degrees(np.arcsin(mu)), yaw=yaw)


def trace(rte3d, camera, tau, lev_source, sfc_source=0.0, sfc_emis=1.0, ppp=1024,
          z_lev=Z_LEV, ssa=None, **kwargs):
    nlay = tau.shape[0]
    return rte3d.trace_rays_bw_lw(
        tau, uniform(0.0, nlay) if ssa is None else ssa, lev_source,
        np.full(NCOL, float(sfc_source)), np.full(NCOL, float(sfc_emis)),
        nx=NX, ny=NY, nz=len(z_lev) - 1, dx=DX, dy=DY, z_lev=z_lev,
        camera=camera, photons_per_pixel=ppp, **kwargs)


def binomial_tol(p, n, scale, nsigma=5.0):
    """Five standard deviations of a mean of n draws that score scale with chance p."""
    return nsigma*scale*np.sqrt(max(p*(1.0 - p), 1e-12)/n)


def pixel_sigma(img):
    """The standard deviation of an image's mean, from the spread of its pixels, which
    draw independent streams."""
    return img.std(ddof=1)/np.sqrt(img.size)


def mean_tol(img, p, ppp, scale, nsigma=5.0):
    """Five standard deviations of the mean of an image of ppp rays per pixel.

    Binomial if every ray scores scale with chance p, which holds where a collision
    absorbs all a ray has. Where the extinction is below k_null_min, 1e-3 per metre,
    the null-collision grid still holds that much, a collision absorbs only part, and
    Russian roulette on the rest lets one ray score several times: unbiased, but far
    noisier, eighteen times the variance for a slab of 6.25e-4 per metre seen at a
    cosine of 0.25. The image's own pixel spread covers both; the binomial value is a
    floor, against an image that happens to come out smooth.
    """
    return max(binomial_tol(p, img.size*ppp, scale, nsigma), nsigma*pixel_sigma(img))


def exp_int(order, x, n=200000):
    """E_n(x) = int_0^1 mu^(n-2)*exp(-x/mu) dmu, by the midpoint rule."""
    mu = (np.arange(n) + 0.5)/n
    return float((mu**(order - 2)*np.exp(-x/mu)).sum()/n)


def test_a_transparent_atmosphere_shows_the_surface(rte3d):
    for mu in (1.0, 0.5):
        img = trace(rte3d, toa_camera(rte3d, mu), uniform(1e-12), uniform(B, NZ + 1), sfc_source=42.0)
        assert img.shape == (NY, NX)
        np.testing.assert_allclose(img, 42.0, rtol=1e-6)


@pytest.mark.parametrize('tau_tot', [0.1, 1.0, 4.0])
@pytest.mark.parametrize('mu', [1.0, 0.6, 0.25])
def test_a_slab_over_a_black_floor_is_beer_lambert_along_the_ray(rte3d, tau_tot, mu):
    ppp = 2048
    img = trace(rte3d, toa_camera(rte3d, mu), uniform(tau_tot/NZ), uniform(B, NZ + 1), ppp=ppp)

    p = 1.0 - np.exp(-tau_tot/mu)
    assert abs(img.mean() - B*p) < mean_tol(img, p, ppp, B)


CAMERAS = ['toa', 'fisheye_up', 'fisheye_side', 'rectangular']


def camera(rte3d, name):
    return {
        'toa': lambda: toa_camera(rte3d, 0.7),
        'fisheye_up': lambda: rte3d.Camera('fisheye', 8, 8, position=(300., 400., 500.),
                                           pitch=-90., fov=180.),
        'fisheye_side': lambda: rte3d.Camera('fisheye', 8, 8, position=(300., 400., 500.),
                                             pitch=0., fov=360.),
        'rectangular': lambda: rte3d.Camera('rectangular', 12, 8, position=(10., 20., 1200.),
                                            yaw=30., pitch=20., fov=60.),
    }[name]()


@pytest.mark.parametrize('name', CAMERAS)
def test_a_uniform_box_in_equilibrium_looks_the_same_everywhere(rte3d, name):
    # Black floor at the air's temperature, and the sky above at it too: every ray
    # collects exactly B, whatever it crosses and wherever it ends. Exactly, because
    # in a uniform box every collision absorbs all there is; a partial one leaves the
    # rest of the weight to Russian roulette, which is right only in the mean.
    img = trace(rte3d, camera(rte3d, name), uniform(0.2), uniform(B, NZ + 1),
                sfc_source=B, inc_dif=np.pi*B, ppp=64)
    np.testing.assert_allclose(img, B, rtol=exact_rtol(rte3d))


@pytest.mark.parametrize('name', CAMERAS)
def test_a_cloudy_box_in_equilibrium_looks_the_same_everywhere_in_the_mean(rte3d, name):
    # The same with an opaque cloud in it. Next to the cloud, the null-collision blocks
    # carry its extinction, the collisions there absorb only part of the weight, and
    # the roulette on what is left makes each pixel right only in the mean.
    tau = uniform(0.2)
    tau[3:6, 10:30] = 2.0
    img = trace(rte3d, camera(rte3d, name), tau, uniform(B, NZ + 1),
                sfc_source=B, inc_dif=np.pi*B, ppp=512)
    assert abs(img.mean()/B - 1.0) < 5e-3


@pytest.mark.parametrize('mu', [1.0, 0.6])
def test_a_linear_source_along_the_ray_is_collected_where_it_is(rte3d, mu):
    # A slab whose source is linear in height, over a black floor: along a ray at
    # cosine mu the radiance is int_0^(T/mu) B(mu*t)*exp(-t) dt, with B linear in the
    # optical depth from the top, b_top + s*x, which is
    # b_top*(1 - exp(-T/mu)) + s*mu*(1 - exp(-T/mu)*(1 + T/mu)). Cells of optical
    # depth 0.5 thick, so that a source constant within each cell would be off by
    # more than the noise; that answer is computed too, to show the test can tell.
    tau_tot, ppp = 8.0, 65536
    b_bot, b_top = 200.0, 40.0
    src = np.linspace(b_bot, b_top, NZ + 1)
    img = trace(rte3d, toa_camera(rte3d, mu), uniform(tau_tot/NZ),
                src[:, None]*np.ones((1, NCOL)), ppp=ppp)

    t = tau_tot/mu
    s = (b_bot - b_top)/tau_tot
    expected = b_top*(1.0 - np.exp(-t)) + s*mu*(1.0 - np.exp(-t)*(1.0 + t))

    # The cells' own means, uniform within each, from the top down.
    mean = 0.5*(src[:-1] + src[1:])[::-1]
    edges = np.arange(NZ + 1)*tau_tot/NZ/mu
    constant = (mean*(np.exp(-edges[:-1]) - np.exp(-edges[1:]))).sum()

    tol = 5*img.std()/np.sqrt(img.size)
    assert abs(img.mean() - expected) < tol
    assert abs(constant - expected) > 3*tol


def test_scattering_equilibrium_holds_in_the_mean(rte3d):
    # A scattering cloud does not change what an isothermal scene in equilibrium looks
    # like; the walk gets it right in the mean, through Russian roulette. The image
    # mean scatters by 0.1% over seeds at this photon count, so the tolerance is
    # five standard deviations.
    tau_cld = uniform(0.0)
    tau_cld[4:10, :] = 3.0
    img = trace(rte3d, toa_camera(rte3d, 0.8), uniform(0.02), uniform(B, NZ + 1),
                sfc_source=B, inc_dif=np.pi*B, ppp=8192,
                tau_cld=tau_cld, ssa_cld=uniform(0.9), asy_cld=uniform(0.85))
    assert abs(img.mean()/B - 1.0) < 5e-3


def test_both_vertical_orientations_give_the_same_answer(rte3d):
    rng = np.random.default_rng(3)
    tau = rng.uniform(0.01, 0.3, (NZ, NCOL))
    src = rng.uniform(50, 150, (NZ + 1, NCOL))
    cam = toa_camera(rte3d, 0.6, yaw=20.)

    up = trace(rte3d, cam, tau, src, sfc_source=120.0, seed=5)
    dn = trace(rte3d, cam, tau[::-1].copy(), src[::-1].copy(), sfc_source=120.0,
               seed=5, top_at_1=True)
    np.testing.assert_allclose(up, dn, rtol=exact_rtol(rte3d))


def test_the_seed_changes_the_noise_but_not_the_mean(rte3d):
    tau_cld = uniform(0.0)
    tau_cld[4:10, :] = 2.0
    kwargs = dict(tau_cld=tau_cld, ssa_cld=uniform(0.9), asy_cld=uniform(0.8), ppp=512)
    cam = toa_camera(rte3d, 0.9)
    src = np.linspace(150, 90, NZ + 1)[:, None]*np.ones((1, NCOL))

    a = trace(rte3d, cam, uniform(0.05), src, sfc_source=160.0, seed=1, **kwargs)
    a_again = trace(rte3d, cam, uniform(0.05), src, sfc_source=160.0, seed=1, **kwargs)
    b = trace(rte3d, cam, uniform(0.05), src, sfc_source=160.0, seed=2, **kwargs)

    # The two means differ by their noise alone: five standard deviations of the
    # difference, from the pixel spread. A fixed one percent was two of them here.
    np.testing.assert_array_equal(a, a_again)
    assert not np.array_equal(a, b)
    assert abs(a.mean() - b.mean()) < 5.0*np.hypot(pixel_sigma(a), pixel_sigma(b))


def test_stretched_grid_is_beer_lambert_along_the_ray(rte3d):
    z_lev = stretched()
    tau_tot, mu, ppp = 1.5, 0.7, 2048
    img = trace(rte3d, toa_camera(rte3d, mu), uniform(tau_tot/NZ), uniform(B, NZ + 1),
                z_lev=z_lev, ppp=ppp)
    p = 1.0 - np.exp(-tau_tot/mu)
    assert abs(img.mean() - B*p) < mean_tol(img, p, ppp, B)


def test_layers_above_the_box_are_lumped_into_its_top_cell(rte3d):
    # Twenty-four layers into a sixteen-cell box: the top cell holds nine of them, and
    # an isothermal slab of the whole column is still Beer-Lambert along the ray.
    nlay, tau_tot, mu, ppp = 24, 2.0, 0.8, 2048
    img = trace(rte3d, toa_camera(rte3d, mu), uniform(tau_tot/nlay, nlay),
                uniform(B, nlay + 1), ppp=ppp)
    p = 1.0 - np.exp(-tau_tot/mu)
    assert abs(img.mean() - B*p) < mean_tol(img, p, ppp, B)


def test_the_split_lumped_cell_shows_each_direction_its_own_source(rte3d):
    # Transparent box, black cold floor, and all the absorption in the lumped layers.
    # With lump_dn and lump_up, each direction the cell emits in has a source linear in
    # height, fitted to two moments of what the lumped layers send out of the face it
    # leaves through and scaled to send lump_dn or lump_up. The layers here are linear
    # in optical depth, so each fit is their own source, scaled. The fluxes are put off
    # theirs by five percent, so that the two directions differ: a vertical ray into
    # the cell sees the source of the face it enters through, weighted down the slab,
    # b_near*(1 - exp(-tau)) + (b_far - b_near)*(1 - exp(-tau)*(1 + tau))/tau.
    nlay, ppp = 20, 4096
    tau = uniform(1e-12, nlay)
    tau[NZ - 1:, :] = 0.25
    tau_sum = 0.25*(nlay - NZ + 1)
    src_1d = np.linspace(130.0, 40.0, nlay + 1)
    src = src_1d[:, None]*np.ones((nlay + 1, NCOL))
    b_bot, b_top = src_1d[NZ - 1], src_1d[-1]

    # The layers' own fluxes, out of a slab linear in optical depth between b_bot and
    # b_top: pi*(a*b_near + c*(b_far - b_near)) out of each face.
    e3, e4 = exp_int(3, tau_sum), exp_int(4, tau_sum)
    a = 1.0 - 2.0*e3
    c = 2.0*(1.0/3.0 - e4 - tau_sum*e3)/tau_sum
    lump_dn = 1.05*np.pi*(a*b_bot + c*(b_top - b_bot))
    lump_up = 0.95*np.pi*(a*b_top + c*(b_bot - b_top))

    # Each direction's pair: the downward emission's 1.05 times the layers' sources,
    # the upward's 0.95 times.
    bot_dn, top_dn = 1.05*b_bot, 1.05*b_top
    bot_up, top_up = 0.95*b_bot, 0.95*b_top

    def seen(b_near, b_far):
        return (b_near*(1.0 - np.exp(-tau_sum))
                + (b_far - b_near)*(1.0 - np.exp(-tau_sum)*(1.0 + tau_sum))/tau_sum)

    common = dict(lump_dn=np.full(NCOL, lump_dn), lump_up=np.full(NCOL, lump_up), ppp=ppp)
    p = 1.0 - np.exp(-tau_sum)
    b_max = max(bot_dn, top_dn, bot_up, top_up)

    # Looking down into it sees the upward emission, entering through the top.
    look_down = trace(rte3d, toa_camera(rte3d, 1.0), tau, src, **common)
    assert abs(look_down.mean() - seen(top_up, bot_up)) < mean_tol(look_down, p, ppp, b_max)

    # Looking up, the downward emission, entering through the bottom.
    up_cam = rte3d.Camera('rectangular', 8, 8, position=(400., 400., 10.), pitch=-90., fov=1.)
    look_up = trace(rte3d, up_cam, tau, src, **common)
    assert abs(look_up.mean() - seen(bot_dn, top_dn)) < mean_tol(look_up, p, ppp, b_max)


def test_a_camera_above_the_box_sees_what_the_toa_camera_sees(rte3d):
    tau, ppp, mu = uniform(0.08), 2048, 1.0
    p = 1.0 - np.exp(-0.08*NZ/mu)
    above = rte3d.Camera('rectangular', 8, 8, position=(400., 400., 20000.), pitch=90., fov=0.5)
    img = trace(rte3d, above, tau, uniform(B, NZ + 1), ppp=ppp)
    assert abs(img.mean() - B*p) < mean_tol(img, p, ppp, B)


def test_a_camera_above_the_box_looking_up_sees_only_space(rte3d):
    cam = rte3d.Camera('fisheye', 4, 4, position=(0., 0., 5000.), pitch=-90., fov=170.)
    img = trace(rte3d, cam, uniform(0.5), uniform(B, NZ + 1), inc_dif=7.0, ppp=16)
    np.testing.assert_allclose(img, 7.0/np.pi, rtol=exact_rtol(rte3d))


def test_the_outgoing_radiance_integrates_to_the_forward_tracers_flux(rte3d):
    # A horizontally uniform, scattering, non-isothermal column: the radiance leaving
    # the top depends only on mu, and 2*pi times its mu-weighted integral is the
    # outgoing flux the forward tracer scores.
    tau_cld = uniform(0.0)
    tau_cld[5:9, :] = 1.5
    tau_gas = uniform(0.04)
    src = np.linspace(140, 80, NZ + 1)[:, None]*np.ones((1, NCOL))
    cld = dict(tau_cld=tau_cld, ssa_cld=uniform(0.7), asy_cld=uniform(0.8))

    fwd = rte3d.trace_rays_lw(
        tau_gas, uniform(0.0), src, np.full(NCOL, 150.0), np.full(NCOL, 1.0),
        nx=NX, ny=NY, nz=NZ, dx=DX, dy=DY, z_lev=Z_LEV, photons_per_pixel=16384, **cld)
    flux_fwd = fwd['toa_up'].mean()

    x, w = np.polynomial.legendre.leggauss(8)
    mus, wts = 0.5*(x + 1.0), 0.5*w
    rad = np.array([trace(rte3d, toa_camera(rte3d, mu), tau_gas, src, sfc_source=150.0,
                          ppp=1024, **cld).mean() for mu in mus])
    flux_bw = 2*np.pi*np.sum(wts*mus*rad)

    assert abs(flux_bw/flux_fwd - 1.0) < 5e-3


def test_a_bad_camera_is_refused(rte3d):
    with pytest.raises(Exception, match='Unknown camera type'):
        rte3d.Camera('pinhole', 4, 4)
    with pytest.raises(Exception, match='field of view'):
        rte3d.Camera('rectangular', 4, 4, position=(0., 0., 10.), fov=0.)
    with pytest.raises(Exception, match='below the surface'):
        rte3d.Camera('fisheye', 4, 4, position=(0., 0., -1.), fov=180.)
