"""The shortwave backward (camera) ray tracer.

No Fortran oracle here either, so the tests are the physics: radiances in closed form
where they exist -- a Lambertian floor under clear air, the sun's disk, a mirror, a
an absorbing Rayleigh layer in single scattering -- an equilibrium the walk has to reproduce
whatever the scene, and the forward tracer's outgoing flux, which is the angular
integral of the radiance the camera sees.
"""
import numpy as np
import pytest

NX = NY = 8
NZ = 16
NCOL = NX*NY
DX = DY = DZ = 100.0
Z_LEV = np.arange(NZ + 1)*DZ

# The solar disk, as the tracer and the reference have it.
SUN_SOLID_ANGLE = 6.799910294339209e-05


def exact_rtol(rte3d):
    return 1e-5 if rte3d.runtime().precision == 'single' else 1e-10


def uniform(value, nlay=NZ):
    return np.full((nlay, NCOL), float(value))


def to_sun(mu0, azi):
    """The unit vector towards the sun, azimuth from north, clockwise."""
    s = np.sqrt(1.0 - mu0**2)
    return np.array([s*np.sin(azi), s*np.cos(azi), mu0])


def toa_camera(rte3d, direction, n=NX):
    """Parallel rays down from the top of the box, along direction."""
    d = np.asarray(direction, float)/np.linalg.norm(direction)
    pitch = np.degrees(np.arcsin(-d[2]))
    yaw = np.degrees(np.arctan2(d[1], d[0]))
    return rte3d.Camera('toa', n, n, pitch=pitch, yaw=yaw)


def nadir(rte3d):
    return rte3d.Camera('toa', NX, NY, pitch=90.0)


def trace(rte3d, camera, tau, ssa, alb=0.0, mu0=0.6, azi=0.0, inc_dir=None, inc_dif=0.0,
          ppp=1024, z_lev=Z_LEV, **kwargs):
    return rte3d.trace_rays_bw_sw(
        tau, ssa, np.full(NCOL, float(alb)),
        nx=NX, ny=NY, nz=len(z_lev) - 1, dx=DX, dy=DY, z_lev=z_lev,
        camera=camera, mu0=mu0, azi=azi,
        inc_dir=mu0*1000.0 if inc_dir is None else inc_dir, inc_dif=inc_dif,
        photons_per_pixel=ppp, **kwargs)


def fresnel(cos_i, n=1.34):
    sin2_t = (1.0 - cos_i**2)/n**2
    cos_t = np.sqrt(max(0.0, 1.0 - sin2_t))
    rs = (cos_i - n*cos_t)/(cos_i + n*cos_t)
    rp = (n*cos_i - cos_t)/(n*cos_i + cos_t)
    return 0.5*(rs**2 + rp**2)


@pytest.mark.parametrize('mu0', [1.0, 0.5])
def test_a_lambertian_floor_under_clear_air(rte3d, mu0):
    # The floor sends albedo*inc_dir/pi up in every direction, and only the local
    # estimate at the floor contributes: the ray carries on afterwards, but out of the
    # top it scores nothing, the estimate having counted the sun already. Without the
    # roulette on the estimates every ray scores exactly that.
    alb = 0.3
    for cam in (nadir(rte3d), toa_camera(rte3d, [0.5, 0.3, -0.6])):
        img = trace(rte3d, cam, uniform(1e-12), uniform(0.0), alb=alb, mu0=mu0, ppp=64,
                    q_estimate=0.0)
        np.testing.assert_allclose(img, alb*mu0*1000.0/np.pi, rtol=1e-6)


def test_the_roulette_on_the_estimates_changes_the_noise_but_not_the_mean(rte3d):
    # An estimate of the sun or the sky that could add less than q_estimate times
    # the radiance of a white surface survives at that with the chance it had: an
    # image keeps its mean but is no longer exact. Over the floor in clear air each
    # ray makes one estimate, albedo*mu0*1000/pi, which survives at 0.5*1000/pi
    # with the chance 0.6: binomial.
    alb, mu0, ppp = 0.3, 1.0, 1024
    exact = alb*mu0*1000.0/np.pi
    c_r = 0.5*1000.0/np.pi
    p = exact/c_r
    img = trace(rte3d, nadir(rte3d), uniform(1e-12), uniform(0.0), alb=alb, mu0=mu0, ppp=ppp)
    assert not np.allclose(img, exact, rtol=1e-6)
    assert abs(img.mean() - exact) < 5.0*c_r*np.sqrt(p*(1.0 - p)/(img.size*ppp))

    # Under a scattering cloud the image with the roulette has the mean of the one
    # without, to five standard deviations of their difference from the pixel
    # spread, the pixels drawing streams of their own.
    tau_cld = uniform(0.0)
    tau_cld[4:9, :] = 2.0
    kwargs = dict(tau_cld=tau_cld, ssa_cld=uniform(0.999), asy_cld=uniform(0.85),
                  alb=0.1, mu0=0.6, azi=0.7, ppp=256)
    cam = toa_camera(rte3d, [0.4, 0.2, -0.8])
    a = trace(rte3d, cam, uniform(0.02), uniform(0.5), q_estimate=0.0, seed=1, **kwargs)
    b = trace(rte3d, cam, uniform(0.02), uniform(0.5), seed=2, **kwargs)
    sigma = np.hypot(a.std(ddof=1), b.std(ddof=1))/np.sqrt(a.size)
    assert abs(a.mean() - b.mean()) < 5.0*sigma


def test_no_ray_is_lost_running_parallel_to_a_face(rte3d):
    # Straight down under a sun straight overhead, the camera's rays and the rays to
    # the sun have horizontal components of exactly zero, and in a tall box in single
    # precision one of them now and then lands exactly on a block face, where the
    # distance to it was 0/0. That ended the transmittance at zero and lost the
    # floor's light from one ray in a few thousand.
    # Many short runs rather than one long one, so that a lost ray costs its pixel a
    # clear 1/256 and a single-precision sum of thousands of rays does not drift.
    z_lev = np.linspace(0.0, 70000.0, NZ + 1)
    cam = rte3d.Camera('toa', 3, 2, pitch=90.0)
    for seed in range(32):
        img = rte3d.trace_rays_bw_sw(
            uniform(1e-12), uniform(0.0), np.full(NCOL, 0.3),
            nx=NX, ny=NY, nz=NZ, dx=DX, dy=DY, z_lev=z_lev, kn_x=1, kn_y=1, kn_z=4,
            camera=cam, mu0=1.0, inc_dir=1.0, photons_per_pixel=256, seed=seed,
            q_estimate=0.0)
        np.testing.assert_allclose(img, 0.3/np.pi, rtol=exact_rtol(rte3d))


def test_the_camera_sees_the_sun_through_the_air(rte3d):
    # A narrow camera on the ground pointed at the sun: every ray lands in the disk,
    # and sees its radiance, the beam irradiance over the disk's solid angle, times
    # the transmittance along the slant path.
    mu0, azi, tau_tot = 0.5, np.radians(40.0), 0.3
    d = to_sun(mu0, azi)
    yaw = np.degrees(np.arctan2(d[1], d[0]))
    pitch = -np.degrees(np.arcsin(d[2]))
    cam = rte3d.Camera('rectangular', 4, 4, position=(400., 400., 1.), yaw=yaw, pitch=pitch, fov=0.1)

    img = trace(rte3d, cam, uniform(tau_tot/NZ), uniform(0.0), mu0=mu0, azi=azi, ppp=512)
    expected = 1000.0/SUN_SOLID_ANGLE*np.exp(-tau_tot/mu0)
    assert abs(img.mean()/expected - 1.0) < 1e-2


def test_a_camera_above_the_box_sees_the_sun_and_the_sky_unattenuated(rte3d):
    mu0 = 0.8
    d = to_sun(mu0, 0.0)
    cam = rte3d.Camera('rectangular', 2, 2, position=(0., 0., 5000.),
                       yaw=np.degrees(np.arctan2(d[1], d[0])),
                       pitch=-np.degrees(np.arcsin(d[2])), fov=0.1)
    img = trace(rte3d, cam, uniform(0.1), uniform(0.0), mu0=mu0, inc_dif=50.0, ppp=16)
    np.testing.assert_allclose(img, 1000.0/SUN_SOLID_ANGLE + 50.0/np.pi, rtol=exact_rtol(rte3d))


@pytest.mark.parametrize('mu0', [0.9, 0.3])
def test_a_mirror_shows_the_sun_by_its_fresnel_reflectance(rte3d, mu0):
    # Clear air over flat water, the camera looking down along the sun's mirror image.
    d = to_sun(mu0, 0.0)
    cam = toa_camera(rte3d, [d[0], d[1], -d[2]])
    img = trace(rte3d, cam, uniform(1e-12), uniform(0.0), mu0=mu0, ppp=16,
                sfc_type=np.full(NCOL, 1, dtype=np.int32))
    expected = fresnel(mu0)*1000.0/SUN_SOLID_ANGLE
    np.testing.assert_allclose(img, expected, rtol=1e-4)


def test_water_adds_a_lambertian_floor_to_what_fresnel_lets_through(rte3d):
    # Looking straight down at water lit from an angle: no glint, only the Lambertian
    # part of type 2, which reflects albedo times what the Fresnel reflection of the
    # camera's own ray leaves.
    mu0, alb = 0.6, 0.2
    img = trace(rte3d, nadir(rte3d), uniform(1e-12), uniform(0.0), alb=alb, mu0=mu0, ppp=16,
                sfc_type=np.full(NCOL, 2, dtype=np.int32), q_estimate=0.0)
    expected = (1.0 - fresnel(1.0))*alb*mu0*1000.0/np.pi
    np.testing.assert_allclose(img, expected, rtol=1e-6)


@pytest.mark.parametrize('mu0, view', [(0.8, [0.0, 0.0, -1.0]), (0.5, [0.6, 0.0, -0.8])])
def test_an_absorbing_rayleigh_layer_scatters_once(rte3d, mu0, view):
    # Single scattering off a layer over a black floor:
    # L = ssa*E*P(theta)*mu0/(mu0 + mu)*(1 - exp(-tau*(1/mu + 1/mu0))), with P
    # normalized to one over the sphere. Multiple scattering is what the formula
    # leaves out, and it falls off as ssa squared: at an ssa of 0.02 it is a few
    # tenths of a percent, where in a thin conservative layer it would be several
    # percent at any optical depth the photon count can resolve -- it grows as
    # tau*log(1/tau) there, from the paths that graze the layer.
    ssa, tau_tot, ppp = 0.02, 1.0, 65536
    cam = toa_camera(rte3d, view)
    d = np.asarray(view)/np.linalg.norm(view)
    mu = -d[2]
    cos_theta = d @ to_sun(mu0, 0.0)
    phase = 3.0/(16.0*np.pi)*(1.0 + cos_theta**2)

    img = trace(rte3d, cam, uniform(tau_tot/NZ), uniform(ssa), mu0=mu0, ppp=ppp)
    expected = ssa*1000.0*phase*mu0/(mu0 + mu)*(1.0 - np.exp(-tau_tot*(1.0/mu + 1.0/mu0)))
    assert abs(img.mean()/expected - 1.0) < 2e-2


def test_a_conservative_scene_under_an_isotropic_sky_has_its_radiance_everywhere(rte3d):
    # No sun, a white floor and nothing that absorbs: the radiance field is the sky's
    # in every direction and everywhere, however the cloud scatters it. The walk
    # reaches it through the local estimates of the sky alone. Those are heavy-tailed
    # where the cloud's forward peak lines up with the drawn sky direction, so the
    # photon count is generous for the tolerance.
    tau_cld = uniform(0.0)
    tau_cld[4:9, 8:40] = 3.0
    sky = 80.0
    cams = [nadir(rte3d), toa_camera(rte3d, [0.4, -0.2, -0.5]),
            rte3d.Camera('fisheye', 8, 8, position=(300., 300., 200.), pitch=-90., fov=180.)]
    for cam in cams:
        img = trace(rte3d, cam, uniform(0.02), uniform(1.0), alb=1.0, inc_dir=0.0,
                    inc_dif=np.pi*sky, ppp=16384,
                    tau_cld=tau_cld, ssa_cld=uniform(1.0), asy_cld=uniform(0.85))
        assert abs(img.mean()/sky - 1.0) < 2e-2


def test_both_vertical_orientations_give_the_same_answer(rte3d):
    rng = np.random.default_rng(4)
    tau = rng.uniform(0.01, 0.3, (NZ, NCOL))
    ssa = rng.uniform(0.5, 1.0, (NZ, NCOL))
    cam = toa_camera(rte3d, [0.3, 0.2, -0.9])

    up = trace(rte3d, cam, tau, ssa, alb=0.2, seed=3)
    dn = trace(rte3d, cam, tau[::-1].copy(), ssa[::-1].copy(), alb=0.2, seed=3, top_at_1=True)
    np.testing.assert_allclose(up, dn, rtol=exact_rtol(rte3d))


def test_the_seed_changes_the_noise_but_not_the_mean(rte3d):
    tau_cld = uniform(0.0)
    tau_cld[4:10, :] = 4.0
    kwargs = dict(tau_cld=tau_cld, ssa_cld=uniform(0.999), asy_cld=uniform(0.85),
                  alb=0.1, inc_dif=100.0, ppp=4096)
    cam = nadir(rte3d)

    a = trace(rte3d, cam, uniform(0.01), uniform(0.9), seed=1, **kwargs)
    a_again = trace(rte3d, cam, uniform(0.01), uniform(0.9), seed=1, **kwargs)
    b = trace(rte3d, cam, uniform(0.01), uniform(0.9), seed=2, **kwargs)

    np.testing.assert_array_equal(a, a_again)
    assert not np.array_equal(a, b)
    assert abs(a.mean() - b.mean()) < 0.03*a.mean()


def test_the_outgoing_radiance_integrates_to_the_forward_tracers_flux(rte3d):
    # A horizontally uniform scene: a scattering cloud layer, Rayleigh gas and a grey
    # Lambertian floor. 2*pi times the azimuth mean of the mu-weighted integral of the
    # radiance leaving the top is the upward flux the forward tracer scores there.
    mu0, azi, alb = 0.7, 0.0, 0.2
    tau_cld = uniform(0.0)
    tau_cld[5:9, :] = 2.0
    cld = dict(tau_cld=tau_cld, ssa_cld=uniform(0.99), asy_cld=uniform(0.8))
    tau_gas, ssa_gas = uniform(0.01), uniform(0.8)

    fwd = rte3d.trace_rays(
        tau_gas, ssa_gas, np.full(NCOL, alb), nx=NX, ny=NY, nz=NZ, dx=DX, dy=DY,
        z_lev=Z_LEV, mu0=mu0, azi=azi, inc_dir=mu0*1000.0, photons_per_pixel=8192, **cld)
    flux_fwd = fwd['toa_up'].mean()

    x, w = np.polynomial.legendre.leggauss(6)
    mus, wts = 0.5*(x + 1.0), 0.5*w
    phis = (np.arange(8) + 0.5)*2*np.pi/8
    flux_bw = 0.0
    for mu, wt in zip(mus, wts):
        s = np.sqrt(1.0 - mu**2)
        rad = np.mean([trace(rte3d, toa_camera(rte3d, [s*np.cos(p), s*np.sin(p), -mu], n=4),
                             tau_gas, ssa_gas, alb=alb, mu0=mu0, azi=azi, ppp=1024, **cld).mean()
                       for p in phis])
        flux_bw += 2*np.pi*wt*mu*rad

    assert abs(flux_bw/flux_fwd - 1.0) < 1e-2


def test_the_sun_must_be_up(rte3d):
    with pytest.raises(Exception, match='above the horizon'):
        trace(rte3d, nadir(rte3d), uniform(0.1), uniform(0.0), mu0=0.0, inc_dir=0.0)
