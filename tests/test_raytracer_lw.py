"""Step 4b: the longwave Monte Carlo ray tracer.

There is no Fortran oracle for this one -- the reference has no ray tracer -- so the
tests are the physics instead. Unlike the shortwave tracer, though, the longwave one
has a case with an answer in closed form over the whole range of optical depths: an
isothermal slab over a black cold surface radiates pi*B*(1 - 2*E3(tau)) upward, where
E3 is the third exponential integral. That is the exact angular integral the tracer is
performing, and it pins the transport far more tightly than any conservation law can.

The rest are the laws the tracer must obey -- the energy budget, radiative equilibrium,
conservative scattering -- and a comparison against the plane-parallel solver, which
solves the same problem by quadrature.

Everything here is Monte Carlo, so the tolerances are set by the photon count rather
than by round-off, except where a quantity is scored exactly. Those are held to the
precision the module was built in.
"""
import numpy as np
import pytest

# Small enough to keep the suite quick on a CPU, large enough that the domain mean of
# a scored flux is good to a few tenths of a percent.
NX = NY = 8
NZ = 16
NCOL = NX*NY
DX = DY = DZ = 100.0
PHOTONS = 4096

# The Planck source, as a radiance: the tracer applies the pi that turns it into a flux,
# exactly as Rte_lw::solver_2stream does to the same sfc_source.
B = 100.0

# The quadrature RTE-RRTMGP uses for three angles -- Clough et al. 1992, Table 2, which
# is where mo_rte_lw.F90 takes gauss_Ds and gauss_wts from. The weights are doubled
# because rte3d scales an angle by pi*weight where the reference uses 2*pi*weight.
GAUSS_D = np.array([1.09719858, 1.69338507, 4.70941630])
GAUSS_WTS = 2*np.array([0.2009319137, 0.2292411064, 0.0698269799])


def exact_rtol(rte3d):
    """Tolerance for a quantity the tracer computes exactly, up to accumulation.

    The photon counts are summed in fixed point, so the order the threads add them in
    does not matter; what is left is each score's rounding to the counters' 2^-32 and
    the conversion of the total back to the precision the module was built in.
    """
    return 1e-4 if rte3d.runtime().precision == 'single' else 1e-9


# The face heights of the standard test box, equally spaced.
Z_LEV = np.arange(NZ + 1)*DZ


def stretched(nz=NZ, depth=NZ*DZ, ratio=1.2):
    """Face heights over the same depth, each cell ratio times as deep as the one below."""
    dz = ratio**np.arange(nz)
    return np.append(0.0, np.cumsum(dz))*depth/dz.sum()


def grid(z_lev=Z_LEV, **kwargs):
    """The keyword arguments describing the standard test box."""
    return dict(nx=NX, ny=NY, nz=len(z_lev) - 1, dx=DX, dy=DY, z_lev=z_lev, **kwargs)


def uniform(value, nlay=NZ):
    return np.full((nlay, NCOL), value)


def trace(rte3d, tau, lev_source, sfc_source, sfc_emis, ppp=PHOTONS, ssa=None, **kwargs):
    """One trace of a non-scattering gas, which is what a longwave g-point usually is."""
    nlay = tau.shape[0]
    return rte3d.trace_rays_lw(
        tau, uniform(0.0, nlay) if ssa is None else ssa,
        lev_source, sfc_source, sfc_emis,
        photons_per_pixel=ppp, **grid(**kwargs))


def exp_int_3(x, n=200000):
    """E3(x) = int_0^1 mu*exp(-x/mu) dmu, by the midpoint rule.

    Written out rather than taken from scipy, which rte3d does not depend on. The
    integrand is smooth on (0, 1] and vanishes at the origin, so the midpoint rule
    converges quickly; at this many points it is good to far better than the Monte
    Carlo noise it is compared against.
    """
    return exp_int(3, x, n)


def exp_int(order, x, n=200000):
    """E_n(x) = int_0^1 mu^(n-2)*exp(-x/mu) dmu, by the midpoint rule, as above."""
    mu = (np.arange(n) + 0.5)/n
    return float((mu**(order - 2)*np.exp(-x/mu)).sum()/n)


def column_net(out, z_lev=Z_LEV):
    """Column-integrated net absorption [W/m2], from the per-unit-height flux."""
    return (out['flux_net']*np.diff(z_lev)[:, None]).sum(axis=0)


@pytest.mark.parametrize('tau_tot', [0.1, 0.3, 1.0, 2.4, 8.0])
def test_isothermal_slab_matches_the_exponential_integral(rte3d, tau_tot):
    """The one case with an answer in closed form, over four decades of optical depth.

    An isothermal slab at Planck source B over a black surface that emits nothing
    radiates pi*B*(1 - 2*E3(tau)) out of its top. Nothing about that is an
    approximation: it is the exact integral over zenith angle of the exact
    single-column solution, so it pins the free-path sampling, the null collisions and
    the isotropic emission all at once. The optically thin end is the demanding one --
    there the answer depends on the whole angular distribution rather than on a
    diffusivity angle.
    """
    tau = uniform(tau_tot/NZ)
    out = trace(rte3d, tau, uniform(B, NZ + 1), np.zeros(NCOL), np.ones(NCOL), ppp=32768)

    expected = np.pi*B*(1. - 2.*exp_int_3(tau_tot))
    assert out['tod_up'].mean() == pytest.approx(expected, rel=0.01)

    # By symmetry, the slab radiates the same amount down onto the surface.
    assert out['sfc_dn'].mean() == pytest.approx(expected, rel=0.01)


def test_radiative_equilibrium_leaves_no_net_flux(rte3d):
    """An isothermal scene closed at both ends neither warms nor cools, exactly.

    The atmosphere, the surface and the top boundary all radiate at the same
    temperature, so every cell absorbs exactly what it emits. Net exchange gets this
    with no noise at all, cell by cell and for every flux: every path joins two ends at
    the same source, so it scores (B - B)/(B + B), nothing. With a scattering cloud and
    a grey surface, and in three dimensions, which change the paths and not that.

    Without inc_dif the same column is *not* in equilibrium -- it radiates pi*B to
    space and gets nothing back -- which is what the next test checks.
    """
    tau_cld = np.zeros((NZ, NCOL))
    tau_cld[4:10, :NCOL//2] = 3.0
    out = trace(rte3d, uniform(1.0), uniform(B, NZ + 1), np.full(NCOL, B), np.full(NCOL, 0.8),
                ppp=1024, inc_dif=np.pi*B,
                tau_cld=tau_cld, ssa_cld=uniform(0.7), asy_cld=uniform(0.85))

    rtol = exact_rtol(rte3d)
    for key in ('tod_dn', 'tod_up', 'sfc_dn', 'sfc_up'):
        np.testing.assert_allclose(out[key], np.pi*B, rtol=rtol)

    assert np.abs(out['flux_net']).max() == 0.0


def test_an_open_top_cools_the_column_by_what_escapes(rte3d):
    """With nothing coming down from above, the column loses exactly what leaves it.

    The same isothermal atmosphere as above with inc_dif left at zero. It is opaque, so
    what it radiates to space is pi*B, and that is what the column has to be losing.
    """
    out = trace(rte3d, uniform(1.0), uniform(B, NZ + 1), np.full(NCOL, B), np.ones(NCOL),
                ppp=32768)

    assert out['tod_up'].mean() == pytest.approx(np.pi*B, rel=0.02)
    assert column_net(out).mean() == pytest.approx(-np.pi*B, rel=0.03)


def test_a_transparent_atmosphere_shows_the_surface(rte3d):
    """A black surface under nothing radiates pi*B straight to space.

    Exact rather than statistical: with no atmosphere to absorb it, every photon the
    surface emits leaves through the top carrying the weight it was born with.
    """
    out = trace(rte3d, uniform(1e-12), uniform(0.0, NZ + 1), np.full(NCOL, B), np.ones(NCOL))

    rtol = exact_rtol(rte3d)
    assert out['sfc_up'].mean() == pytest.approx(np.pi*B, rel=rtol)
    assert out['tod_up'].mean() == pytest.approx(np.pi*B, rel=rtol)
    # pi*B less what the surface exchanged, which is all of it: zero to rounding.
    assert out['sfc_dn'].mean() == pytest.approx(0.0, abs=rtol*np.pi*B)
    assert np.abs(column_net(out)).max() < 1e-6*np.pi*B


def test_a_grey_surface_emits_what_its_emissivity_allows(rte3d):
    """Emissivity scales the surface source, and one minus it reflects the rest.

    Under a transparent atmosphere nothing comes down, so the whole upward flux is
    emission and it is scored exactly.
    """
    emis = 0.4
    out = trace(rte3d, uniform(1e-12), uniform(0.0, NZ + 1), np.full(NCOL, B),
                np.full(NCOL, emis))

    assert out['sfc_up'].mean() == pytest.approx(emis*np.pi*B, rel=exact_rtol(rte3d))


@pytest.mark.parametrize('independent_column', [False, True])
def test_energy_budget_closes(rte3d, independent_column):
    """What enters the box leaves it or is absorbed, and exactly.

    Every photon's weight is accounted for where it is lost, so this is an identity of
    the scoring rather than a statement about the physics: it holds photon for photon,
    to the rounding of the sums. A tracer that dropped or double-counted weight
    anywhere -- at the surface, at a block face, at the top -- would fail it at once.

    Over the domain in general, and column by column when the transport is confined to
    a column. The difference is the whole point of tracing in three dimensions: a
    photon emitted over one column is absorbed over another, so a single column's books
    do not balance and the domain's still do.
    """
    rng = np.random.default_rng(0)
    tau = rng.uniform(0.02, 0.3, (NZ, NCOL))
    lev_source = rng.uniform(40., 120., (NZ + 1, NCOL))

    out = trace(rte3d, tau, lev_source, np.full(NCOL, 125.), np.full(NCOL, 0.9),
                independent_column=independent_column)

    boundaries = out['tod_dn'] - out['tod_up'] + out['sfc_up'] - out['sfc_dn']
    rtol = exact_rtol(rte3d)

    assert boundaries.mean() == pytest.approx(column_net(out).mean(), rel=rtol)

    if independent_column:
        # Measured against the fluxes that were summed, not against the net they add
        # up to. Every cell's net is a small difference of a large absorption and a
        # large emission, and the column is the sum of nz of those, so in single
        # precision the net arrives about a decimal digit short of the boundary fluxes
        # it is compared with. That is the accumulation, not the transport.
        scale = (np.abs(out['tod_up']) + np.abs(out['sfc_up'])
                 + np.abs(out['sfc_dn'])).max()

        assert np.abs(boundaries - column_net(out)).max() < rtol*scale
    else:
        # Horizontal transport really is what breaks the per-column identity, rather
        # than the columns happening to balance anyway.
        assert np.abs(boundaries - column_net(out)).max() > 0.1*np.pi*B


def test_conservative_scattering_neither_absorbs_nor_emits(rte3d):
    """A cloud that only scatters takes no part in the energy exchange.

    Its single-scattering albedo is one, so its absorption -- and with it its emission,
    which is the same coefficient -- is zero. It redirects the surface's radiation and
    nothing more, so what leaves the top and what comes back down to the surface add up
    to what the surface sent out.
    """
    tau_cld = np.zeros((NZ, NCOL))
    tau_cld[NZ//2:] = 0.5

    out = trace(rte3d, uniform(1e-12), uniform(0.0, NZ + 1), np.full(NCOL, B), np.ones(NCOL),
                ppp=16384,
                tau_cld=tau_cld, ssa_cld=uniform(1.0), asy_cld=uniform(0.85))

    rtol = exact_rtol(rte3d)
    assert out['sfc_up'].mean() == pytest.approx(np.pi*B, rel=rtol)
    assert np.abs(out['flux_net'][NZ//2:]).max() < 1e-6*np.pi*B/DZ

    # Everything the surface emits comes back to it or leaves through the top.
    assert (out['tod_up'] + out['sfc_dn']).mean() == pytest.approx(np.pi*B, rel=rtol)


def test_both_vertical_orientations_give_the_same_answer(rte3d):
    """top_at_1 is read, not assumed: the same atmosphere either way up.

    The emitted power of every cell comes out the same either way, so the distribution
    photons are drawn from is bit for bit identical and the walks that follow are the
    same walks. An equality up to the order the threads add their photons in, then,
    rather than a statistical statement.
    """
    rng = np.random.default_rng(0)
    tau = rng.uniform(0.02, 0.3, (NZ, NCOL))
    lev_source = rng.uniform(40., 120., (NZ + 1, NCOL))
    sfc_source = np.full(NCOL, 125.)
    sfc_emis = np.full(NCOL, 0.9)

    up = trace(rte3d, tau, lev_source, sfc_source, sfc_emis)
    down = trace(rte3d, tau[::-1].copy(), lev_source[::-1].copy(), sfc_source, sfc_emis,
                 top_at_1=True)

    rtol = exact_rtol(rte3d)
    for key in ('tod_up', 'sfc_dn', 'sfc_up'):
        np.testing.assert_allclose(down[key], up[key], rtol=rtol)

    # Against the scale of the field rather than cell by cell: a cell whose net is a
    # rounding away from zero is a difference of two large sums, and flipping the
    # column changes where along the way the photons' deposits are rounded.
    assert (np.abs(down['flux_net'] - up['flux_net']).max()
            < rtol*np.abs(up['flux_net']).max())


@pytest.mark.parametrize('nlay', [NZ, NZ + 8, NZ + 24])
def test_layers_above_the_box_are_lumped_into_its_top_cell(rte3d, nlay):
    """A deeper atmosphere on the same box radiates as the whole column would.

    The tracer resolves nz cells; everything above them is folded into the top one,
    optical depth and emission together. So a uniform atmosphere of a given total
    optical depth has to give the same answer however many layers it is handed as,
    and that answer is the closed-form one again.
    """
    tau_tot = 2.4
    out = trace(rte3d, uniform(tau_tot/nlay, nlay), uniform(B, nlay + 1),
                np.zeros(NCOL), np.ones(NCOL), ppp=32768)

    # toa_up is at the top of the lumped cell, which is the top of the atmosphere.
    expected = np.pi*B*(1. - 2.*exp_int_3(tau_tot))
    assert out['toa_up'].mean() == pytest.approx(expected, rel=0.01)

    # Nothing comes down from space in the longwave.
    assert out['toa_dn'].mean() == pytest.approx(0., abs=1e-6*expected)

    if nlay == NZ:
        # Nothing was lumped: the box's top cell is a resolved cell like any other, so
        # the two levels are the same level.
        np.testing.assert_allclose(out['tod_up'], out['toa_up'], rtol=exact_rtol(rte3d))
        np.testing.assert_allclose(out['tod_dn'], out['toa_dn'], rtol=exact_rtol(rte3d),
                                   atol=1e-9*expected)
        return

    # tod_dn is at the *bottom* of the lumped cell, where the resolved domain ends, so
    # it is what that slab radiates down into the box. The slab is isothermal with
    # nothing above it, so that is the same closed form over its own optical depth --
    # the check a single reported level could not make, and the flux a host model
    # coupled to the resolved field needs.
    tau_lump = tau_tot*(nlay - NZ + 1)/nlay
    from_above = np.pi*B*(1. - 2.*exp_int_3(tau_lump))

    assert out['tod_dn'].mean() == pytest.approx(from_above, rel=0.02)

    # And it really is a different level from the top of the atmosphere.
    assert out['tod_dn'].mean() > 0.1*expected


def layer_fluxes(tau, b_bot, b_top):
    """What a stack of layers emits out of the stack's two ends.

    tau, b_bot and b_top are (nlay,), from the bottom up: each layer's optical depth
    and its source at its bottom and top edges. Over a black
    surface that emits nothing and under empty space; within a layer the source is
    linear in optical depth between its edges, which in a homogeneous layer is what
    linear in height is. A layer between optical depths a and a + t from an end, at
    source b at the near edge and slope s per unit optical depth, sends
    pi*(2*b*(E3(a) - E3(a + t)) + 2*s*(E4(a) - E4(a + t) - t*E3(a + t))) out of it --
    the integral of B(x)*2*E2(x) over the layer, with that of x*E2(x) being
    -x*E3(x) - E4(x). The sums are the exact downward flux out of the bottom and the
    exact upward flux out of the top.
    """
    e3 = np.vectorize(lambda x: exp_int(3, x))
    e4 = np.vectorize(lambda x: exp_int(4, x))
    edges = np.concatenate([[0.], np.cumsum(tau)])

    def out_of_end(a, b_near, b_far):
        slope = (b_far - b_near)/tau
        return np.pi*(2.*b_near*(e3(a) - e3(a + tau))
                      + 2.*slope*(e4(a) - e4(a + tau) - tau*e3(a + tau))).sum()

    dn = out_of_end(edges[:-1], b_bot, b_top)
    up = out_of_end(edges[-1] - edges[1:], b_top, b_bot)

    return dn, up


@pytest.mark.parametrize('scale', [None, 4.0, -4.0])
def test_the_lumped_cell_sends_down_what_the_air_above_does(rte3d, scale):
    """With a temperature gradient above the box, the lump needs a source per direction.

    The air above the box is warm at the bottom and cold at the top. Lumped into one
    cell at its optical-depth-weighted source it sends too little down and too much
    up. Told what that air emits out of each end, the cell emits each hemisphere from
    a source linear in height fitted to two moments of what the air sends out of the
    face it leaves through: the flux, and the radiance averaged over the cosine, which
    weights grazing angles and sets what the cells beyond absorb. The air here is
    linear in optical depth, so each fit is that air itself, and the whole column is
    exact: the flux into the box, the outgoing longwave, the flux at the surface, and
    where in the box what comes down is absorbed.

    A source per hemisphere constant in height got the first and not the second: the
    four cells under the lump cooled 4 percent too much, and 0.5 percent too much
    reached the surface.

    With scale, the lumped air's optical depth falls off with height over that many
    layers, or with a negative one grows, and its source is no longer linear in optical
    depth, so the fits are no longer exact but within half a percent in the cells
    beneath. Growing with height is the case that sinks a source taken from the face
    itself: the warm bottom of the lump is nearly transparent, so grazing rays come
    from higher up, and a lump anchored at the bottom's source sent a third too little
    into the cell beneath.
    """
    nlump = 24
    nlay = NZ + nlump

    tau_lump = np.full(nlump + 1, 0.1) if scale is None else np.exp(-np.arange(nlump + 1)/scale)
    tau_lump *= 2.5/tau_lump.sum()
    tau_1d = np.concatenate([np.full(NZ - 1, 0.05), tau_lump])
    src_1d = np.linspace(120., 30., nlay + 1)
    tau = tau_1d[:, None]*np.ones((nlay, NCOL))
    lev_source = src_1d[:, None]*np.ones((nlay + 1, NCOL))

    # The lumped air alone, and the whole column.
    lump_dn, lump_up = layer_fluxes(tau_1d[NZ - 1:], src_1d[NZ - 1:-1], src_1d[NZ:])
    sfc_dn, toa_up = layer_fluxes(tau_1d, src_1d[:-1], src_1d[1:])

    args = (rte3d, tau, lev_source, np.zeros(NCOL), np.ones(NCOL))
    split = trace(*args, ppp=32768, independent_column=True,
                  lump_dn=np.full(NCOL, lump_dn), lump_up=np.full(NCOL, lump_up))

    assert split['tod_dn'].mean() == pytest.approx(lump_dn, rel=0.01)
    assert split['toa_up'].mean() == pytest.approx(toa_up, rel=0.01)
    assert split['sfc_dn'].mean() == pytest.approx(sfc_dn, rel=0.006)

    # What the lumped cell absorbs, which net exchange scores against the source of
    # the reverse of each absorption: the cell's downward one for what arrives from
    # below. What enters from below is what the resolved layers send up over a black
    # floor that emits nothing; what leaves is lump_dn and toa_up. Exact whatever the
    # profile, since a non-scattering slab absorbs what enters it by its optical depth
    # alone. Absolute, as the lump growing with height absorbs a quarter of what the
    # others do with as much noise: four standard deviations or more.
    _, from_below = layer_fluxes(tau_1d[:NZ - 1], src_1d[:NZ - 1], src_1d[1:NZ])
    assert (split['flux_net'][-1]*DZ).mean() == pytest.approx(
        from_below - lump_dn - toa_up, abs=2.5)

    # And what the four cells beneath it absorb, from the exact fluxes at their faces:
    # what comes up from below over the black floor, and what comes down from all
    # above. Four and a half standard deviations; a source per hemisphere constant in
    # height is thirteen off.
    def up_at(k):
        return layer_fluxes(tau_1d[:k], src_1d[:k], src_1d[1:k + 1])[1]

    def dn_at(k):
        return layer_fluxes(tau_1d[k:], src_1d[k:-1], src_1d[k + 1:])[0]

    k0, k1 = NZ - 5, NZ - 1
    net_top4 = up_at(k0) - up_at(k1) + dn_at(k1) - dn_at(k0)
    assert (split['flux_net'][k0:k1]*DZ).sum(axis=0).mean() == pytest.approx(net_top4, rel=0.015)

    if scale is not None:
        return

    # The cell at one source is materially off in both directions, which is what the
    # two fluxes are for.
    iso = trace(*args, ppp=32768, independent_column=True)
    assert iso['tod_dn'].mean() < 0.95*lump_dn
    assert iso['toa_up'].mean() > 1.05*toa_up


@pytest.mark.parametrize('tau_tot', [1.0, 32.0])
def test_a_linear_source_is_emitted_where_it_is(rte3d, tau_tot):
    """A temperature gradient, in closed form: the source linear in height throughout.

    Within a cell the tracer emits at the mean of the two faces' sources, from a height
    drawn in proportion to the source there. What leaves an optically thick slab comes
    from the cells next to its faces, and from the face side of them, so a tracer that
    emitted each cell's mean source uniformly would send too much out of the cold top
    and too little out of the warm bottom. The closed form for the cells' mean is
    computed alongside, to show that the test can tell the two apart.

    The tolerances are five standard deviations over seeds. Few photons get out of
    the thick slab's top, so that flux is the noisy one.
    """
    src_1d = np.linspace(200., 40., NZ + 1)
    tau_1d = np.full(NZ, tau_tot/NZ)
    out = trace(rte3d, uniform(tau_tot/NZ), src_1d[:, None]*np.ones((NZ + 1, NCOL)),
                np.zeros(NCOL), np.ones(NCOL), ppp=262144, independent_column=True)

    thick = tau_tot > 2.
    sfc_dn, toa_up = layer_fluxes(tau_1d, src_1d[:-1], src_1d[1:])
    assert out['tod_up'].mean() == pytest.approx(toa_up, rel=0.025 if thick else 0.002)
    assert out['sfc_dn'].mean() == pytest.approx(sfc_dn, rel=0.0075 if thick else 0.002)

    if thick:
        # Twice the tolerance off at the top, for a source constant within each cell.
        mean_1d = 0.5*(src_1d[:-1] + src_1d[1:])
        _, toa_up_mean = layer_fluxes(tau_1d, mean_1d, mean_1d)
        assert abs(toa_up_mean/toa_up - 1.) > 0.05


def test_uniform_atmosphere_matches_the_plane_parallel_solver(rte3d):
    """On a horizontally uniform column the two solvers solve the same problem.

    The plane-parallel one integrates over zenith angle by three-point quadrature where
    the tracer samples it. Both take the source as linear in optical depth within a
    layer, the tracer as linear in height, which in a homogeneous layer is the same, so
    they agree far more closely than the shortwave pair does.
    """
    lev_source = np.linspace(122.5, 37.5, NZ + 1)[:, None]*np.ones((NZ + 1, NCOL))
    lay_source = 0.5*(lev_source[:-1] + lev_source[1:])
    sfc_source = np.full(NCOL, 125.)
    sfc_emis = np.ones(NCOL)
    tau = uniform(0.15)

    out = trace(rte3d, tau, lev_source, sfc_source, sfc_emis, ppp=32768,
                independent_column=True)

    secants = np.stack([np.full((1, NCOL), d) for d in GAUSS_D])
    flux_up, flux_dn, _ = rte3d.lw_solver_noscat(
        False, secants, GAUSS_WTS, tau[None], lay_source[None], lev_source[None],
        sfc_emis[None], sfc_source[None], np.zeros((1, NCOL)))

    assert out['tod_up'].mean() == pytest.approx(flux_up[0, -1].mean(), rel=0.01)
    assert out['sfc_dn'].mean() == pytest.approx(flux_dn[0, 0].mean(), rel=0.01)
    assert out['sfc_up'].mean() == pytest.approx(flux_up[0, 0].mean(), rel=0.01)

    # The heating rate profile, which is the difference of two large fluxes and the
    # quantity a longwave solve is really wanted for.
    net_pp = np.diff(flux_dn[0] - flux_up[0], axis=0).mean(axis=1)
    assert column_net(out).mean() == pytest.approx(net_pp.sum(), rel=0.02)


def test_a_cold_cloud_shades_the_clear_sky_beside_it(rte3d):
    """The point of tracing in three dimensions, and what independent columns cannot do.

    Half the domain carries a cold opaque lid. A photon leaving the clear half at a
    grazing angle travels a long way horizontally before it gets out, and the domain is
    periodic, so it runs into the lid over the other half and is absorbed. The
    independent-column run cannot see that: its clear half radiates to space as though
    the lid were not there.
    """
    tau = uniform(0.02)
    lev_source = uniform(B, NZ + 1)

    cloudy = (np.arange(NCOL) % NX) < NX//2
    tau[NZ//2:, cloudy] = 3.0
    lev_source[NZ//2:, cloudy] = 5.0

    args = (tau, lev_source, np.full(NCOL, 120.), np.ones(NCOL))
    three_d = trace(rte3d, *args, ppp=16384)
    columns = trace(rte3d, *args, ppp=16384, independent_column=True)

    # The lid hides the warm air below it either way.
    assert columns['tod_up'][cloudy].mean() < 0.2*columns['tod_up'][~cloudy].mean()

    # Only the three-dimensional run lets it hide the clear half as well.
    assert three_d['tod_up'][~cloudy].mean() < 0.7*columns['tod_up'][~cloudy].mean()

    # Whatever the transport moves around, the budget still closes exactly.
    for out in (three_d, columns):
        boundaries = out['tod_dn'] - out['tod_up'] + out['sfc_up'] - out['sfc_dn']
        np.testing.assert_allclose(boundaries.mean(), column_net(out).mean(),
                                   rtol=exact_rtol(rte3d))


def test_the_seed_changes_the_noise_but_not_the_mean(rte3d):
    # As for the shortwave: a new seed per call keeps the noise from being a fixed
    # pattern when the same scene is traced every radiation step.
    tau = uniform(0.1)
    lev_source, sfc_source, sfc_emis = uniform(100.0, NZ + 1), np.full(NCOL, 150.0), np.full(NCOL, 1.0)
    run = lambda **kw: column_net(trace(rte3d, tau, lev_source, sfc_source, sfc_emis, ppp=64, **kw))

    a0, a1, a1_again, a2 = run(), run(seed=1), run(seed=1), run(seed=2)

    np.testing.assert_array_equal(run(seed=0), a0)
    np.testing.assert_array_equal(a1_again, a1)

    d1, d2 = a1 - a1.mean(), a2 - a2.mean()
    assert not np.array_equal(a1, a2)
    assert abs(np.corrcoef(d1, d2)[0, 1]) < 0.5

    noise = d1.std()/np.sqrt(NCOL)
    assert abs(a1.mean() - a2.mean()) < 5*noise


# ---------------------------------------------------------------------------
# A vertical grid that is not equally spaced.

def test_stretched_grid_isothermal_slab_matches_the_exponential_integral(rte3d):
    """The closed-form slab, with its optical depth spread over cells of unequal depth.

    Emission is drawn per cell in proportion to the cell's optical depth and placed
    uniformly within it, so a grid that put the photons at the wrong heights would get
    the escape right in the thick limit and wrong in the thin one; tau = 1 is between.
    """
    tau_tot = 1.0
    z_lev = stretched()
    tau = np.repeat((tau_tot*np.diff(z_lev)/z_lev[-1])[:, None], NCOL, axis=1)

    out = trace(rte3d, tau, uniform(B, NZ + 1), np.zeros(NCOL), np.ones(NCOL), ppp=32768,
                z_lev=z_lev)

    expected = np.pi*B*(1. - 2.*exp_int_3(tau_tot))
    assert out['tod_up'].mean() == pytest.approx(expected, rel=0.01)
    assert out['sfc_dn'].mean() == pytest.approx(expected, rel=0.01)


@pytest.mark.parametrize('independent_column', [False, True])
def test_stretched_grid_energy_budget_closes(rte3d, independent_column):
    """The exact budget of test_energy_budget_closes, on cells of unequal depth.

    The net flux per unit height is divided by each cell's own depth, and multiplied
    back by it here, so a cell given the wrong depth would break the identity.
    """
    rng = np.random.default_rng(0)
    tau = rng.uniform(0.02, 0.3, (NZ, NCOL))
    lev_source = rng.uniform(40., 120., (NZ + 1, NCOL))
    z_lev = stretched()

    out = trace(rte3d, tau, lev_source, np.full(NCOL, 125.), np.full(NCOL, 0.9),
                independent_column=independent_column, z_lev=z_lev)

    boundaries = out['tod_dn'] - out['tod_up'] + out['sfc_up'] - out['sfc_dn']
    assert boundaries.mean() == pytest.approx(
        column_net(out, z_lev).mean(), rel=exact_rtol(rte3d))


def test_stretched_grid_agrees_with_the_equal_one(rte3d):
    """An isothermal medium with constant absorption, cut two ways, cools the same."""
    k_abs = 0.3/DZ

    def run(z_lev):
        tau = np.repeat((k_abs*np.diff(z_lev))[:, None], NCOL, axis=1)
        return trace(rte3d, tau, uniform(B, NZ + 1), np.full(NCOL, B), np.ones(NCOL),
                     ppp=16384, z_lev=z_lev)

    equal = run(Z_LEV)
    z_lev = stretched()
    other = run(z_lev)

    for key in ('tod_up', 'sfc_dn'):
        assert other[key].mean() == pytest.approx(equal[key].mean(), rel=0.01), key

    assert column_net(other, z_lev).mean() == pytest.approx(
        column_net(equal).mean(), rel=0.03)

