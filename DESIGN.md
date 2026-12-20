# Design notes

Why rte3d is built the way it is: what is ported, how it validates and performs, and the
decisions behind the kernels. [`README.md`](README.md) is how to build, test and run it;
[`CHANGES.md`](CHANGES.md) lists every departure from the reference in one place.

## Why the dimension order matters

Arrays are ordered `(ngpt, nlay, ncol)` and stored row-major, so the column is the
fastest-varying index. This is byte-for-byte the layout of the reference Fortran's
`(ncol, nlay, ngpt)` column-major arrays. Two consequences:

- The column stays unit-stride: coalesced on GPU, vectorizable on CPU.
- Comparing against the reference needs no transposes. A numpy array of shape
  `(ngpt, nlay, ncol)` in C order can be handed straight to the Fortran kernels.

Fixing the order this way removes the need for the separate CPU and GPU code paths
that `rte-rrtmgp-cpp` carries.

## Status

**Step 1, the RTE core — complete.**

| header | contents |
|---|---|
| `include/types.h` | precision, array aliases, parallel-for wrappers, numpy interop, `fast_div` |
| `include/rte_sw.h` | `sw_solver_noscat`, `sw_solver_2stream` |
| `include/rte_lw.h` | `lw_solver_noscat` with multi-angle quadrature and the surface-temperature Jacobian, `lw_solver_2stream` |
| `include/optical_props.h` | delta-scaling, the increment operations, column subsetting |
| `include/fluxes.h` | broadband and by-band flux reduction |

Two things in `rte/kernels/` are deliberately not ported: `lw_transport_1rescl`, the
approximate-scattering rescaling of Tang et al. 2018 (see the note at the top of
`src/rte_lw.cpp`), and `zero_array_*`, which `Kokkos::deep_copy` already covers. The
`rte/frontend/` layer is replaced rather than ported: its class hierarchy becomes the
plain structs above, and the driver that runs a case with them is `include/solver.h`
(`namespace Solver`), described under *One g-point at a time*.

**Step 2, gas optics — complete.**

| header | contents |
|---|---|
| `include/gas_concs.h` | volume mixing ratios by name |
| `include/gas_optics.h` | the four RRTMGP kernels, the k-distribution reduction (`Gas_optics::load`), and the `gas_optics_lw` / `gas_optics_sw` frontends |
| `main_python/rte3d/kdist.py` | the only place rte3d touches NetCDF |

Loading `rrtmgp-gas-lw-g256.nc` with eight gases reduces 19 absorbers to 8, 60 lower
minor absorbers to 45, and the lower `kminor` table from 960 contributors to 720.

**Step 3, cloud and aerosol optics — in progress.** Cloud optics
(`include/cloud_optics.h`) is done, from the lookup tables in `extern/rrtmgp-data`.
Both spectral resolutions work: `-bnd` files are resolved by band and combine with gas
optics through the by-band increments, `-g###` files by g-point. Only the lookup-table
path is implemented — the reference also offers Pade approximants, but no shipped
coefficient file contains them. Aerosol optics is not started.

**Step 4, the Monte Carlo ray tracer — both bands done.**

| header | contents |
|---|---|
| `include/raytracer.h` | the ray-tracing box, the shortwave fluxes it produces, and `trace_rays` |
| `include/raytracer_lw.h` | the longwave tracer: emission sampling, its fluxes, and its `trace_rays` |
| `include_kernels/raytracer_common.h` | what both walks share: the phase functions, surface reflectance, free-path sampling and the grid lookup |
| `include_kernels/raytracer_kernels.h` | the shortwave photon walk |
| `include_kernels/raytracer_lw_kernels.h` | the longwave photon walk and the emitter search |
| `include/random.h` | the backend's generators, behind one interface |
| `include/raytracer_bw.h` | the backward tracers: the camera, and `trace_rays_lw` / `trace_rays_sw` into a radiance image |
| `include_kernels/raytracer_bw_kernels.h` | the camera rays and the two backward walks |

A forward, three-dimensional, null-collision tracer, after `raytracer_sw.cu` in
rte-rrtmgp-cpp. `Solver::solve_sw_rt` drives it the way `solve_sw` drives the
two-stream solver: same gas optics, same cloud properties, one g-point at a time, only
the transport differs. Aerosols and the Mie phase function are left out — clouds
scatter as Henyey-Greenstein with the asymmetry parameter the RRTMGP tables give,
gases as Rayleigh. The surface reflects per column as Lambertian, as specular water
with the Fresnel reflectance, or as water with a Lambertian albedo on what enters it
(`sfc_type`, after rte-rrtmgp-cpp #82).

`Solver::solve_lw_rt` drives the longwave tracer the same way. Its photons are emitted
by every cell, the surface and the top boundary in proportion to the local source, and
it scores absorption minus emission, the flux divergence, as net exchange (after
rte-rrtmgp-cpp #86): each absorption deposits its weight times
`(B_e - B_a)/(B_e + B_a)`, the emitter's and the absorber's source, and the emitter
gives back the sum. That is the balance heuristic over a path and its reverse, so it is
unbiased, and a path between two cells at nearly the same temperature scores nearly
nothing rather than a large absorption and a large emission that cancel only in the
mean. On the LES field at 256 photons per pixel it took the per-cell noise in the
heating rate down 45-fold with `min_mfp_grid_ratio = 1`, and a thousandfold with every
g-point traced, where the opaque g-points traded photons between cells at one
temperature; the surface fluxes, which come out of the surface's own net exchange, 8-
and 70-fold. The fluxes at the top do not gain: they exchange with cold space, where
the factor is one, or are crossing counts. Reciprocity is what the factor rests on, and
the lumped top cell emits each hemisphere from its own source; it holds with a source per
direction, an absorption by the cell of a photon travelling up being scored against the
cell's downward source where it is absorbed, the one its reverse was emitted at. Within a
cell the source is
linear in height between the Planck sources at its faces (`lev_source`, after
rte-rrtmgp-cpp #86): the cell emits at their mean, from a height drawn in proportion to
the source there, and the backward tracer collects the source where its ray collides. In
an optically thick cell the radiation that gets out comes from its face, which a source
constant per cell puts at the cell's mean temperature; at 2 optical depths per cell
that sends 5 percent too much out of the cold top of a slab. With `min_mfp_grid_ratio`
set, the g-points whose gas is opaque within a cell are solved plane-parallel instead,
since there is no horizontal transport to resolve there; at the default of zero every
g-point is traced. The air above the box is lumped into its top cell, as in the
shortwave. A single source cannot stand in for it: on the LES field that air is 75 K
warmer at its bottom than at its top, and one optical-depth-weighted source sent 12
percent too little down into the box and 20 percent too much to space. So every traced
g-point first solves the lumped air plane-parallel on its own, over a black floor that
emits nothing, and the cell emits each hemisphere from a source linear in height, fitted
to two moments of what the lumped layers send out of the face it leaves through -- the
flux, and the radiance averaged over the cosine -- and scaled to that solve's flux
(`Lumped_cell::make`). The flux is how much leaves; the mean, which weights grazing
angles, is how much of it the cells beyond the face absorb, exactly so for a thin one.
A source per hemisphere constant in height got the first and not the second: in the
test case the four cells under the lump cooled 4 percent too much, and 0.5 percent too
much reached the surface. Taking the source at the exit face from the air there fails
where that air is nearly transparent, as at the bottom of a lump whose optical depth
lies high up, and one source fitted to both fluxes puts the face too bright where it
lies low. With the moments the fit is exact for air whose source is linear in optical
depth, and within half a percent in the cells beneath for the profiles tested,
whichever end the optical depth lies at, but for a lump with nearly all its optical
depth at its top, where it falls back to the flux alone. On the LES field without
scattering, against a 16-angle plane-parallel solve, the cooling of the top five cells
agrees to 0.015 K/day. The reference instead discards the air above the box and
feeds its downward flux in as a domain-mean scalar, which loses the outgoing longwave and
the column-to-column variation of what enters the box.

On the RCEMIP case with clouds, 64x64 columns and a 42 degree sun, the two shortwave
solvers agree to 1.1% on the downward surface flux, 0.2% on the direct beam and 0.4% on
the column absorption -- which is the two-stream's own error plus what the third
dimension moves around, not a discrepancy. On the LES cloud field both tracers run 1.9
to 2.5 times faster than rte-rrtmgp-cpp's and agree with it to 0.04 percent on the
shortwave boundary fluxes; [`cases/RESULTS.md`](cases/RESULTS.md#les_cloudfield) has the
timings and the comparison.

The backward tracers of `include/raytracer_bw.h` look at the same scene from a camera:
a fisheye, a rectangular pinhole or parallel rays from the top of the box, after
`raytracer_bw_lw.cu` and `raytracer_bw_sw.cu` in rte-rrtmgp-cpp. They take the forward
tracers' bundled optics and null-collision grid as they are, and the air above the box
stays lumped into its top cell. A camera above the box sees that cell's top as the top
of the atmosphere. In the longwave a ray collects the emission of every cell it collides
in, weighted by the share of the block's extinction that absorbs, and a ray looking up
into the lumped cell sees its downward source, one looking down its upward one. In the
shortwave the
sun and the sky are seen by local estimates at every scattering event and reflection,
with the transmittance to them by ratio tracking. A transmittance below 0.3 goes
through roulette, which ends a walk into a cloud within a collision or two, as the
reference's 0-or-1 estimate does, while keeping its fractions above that: those walks
are most of a shortwave image's time. An estimate that could add less than half the
radiance of a white surface under the sun and the sky goes through roulette before its
walk starts, so that back-scatter off cloud drops, a thousandth of the forward peak,
no longer pays for a walk to the top for nearly nothing. The backward shortwave
functions take that share as `q_estimate`; 0 turns the roulette off, and makes an image
of clear air over a floor exact again, which is how the tests check the transport. One thread follows every ray of a
pixel, so an image needs no atomics; an image of fewer than 65536 pixels splits each
pixel's rays over enough threads to reach that many, and adds their sums in a fixed
order, so a small test camera does not leave a GPU idle. `Solver::solve_lw_bw` and `solve_sw_bw` drive them
over the spectrum, and `run_case.py` writes `lw_radiance` and `sw_radiance` with
`camera = true`. The longwave image in a clear sky agrees with the plane-parallel
radiance at the same angle to 0.1 percent when the air is isothermal. On a real sounding
it sits half a percent above it: the tracers take a layer's own source throughout the
layer, where the plane-parallel solver makes it linear in optical depth.

`Solver::solve_sw_bw_xyz` adds true colour, after `solve_gpu_xyz` in rte-rrtmgp-cpp. It
traces only the bands that carry colour, which for the shipped files are 345 to 778 nm,
and splits each into `n_sub` equal wavelength intervals. Each interval keeps RRTMGP's gas
absorption but takes a Bodhaine (1999) Rayleigh cross-section times the column of air
molecules, and gets the share of the band's sunlight that a 5778 K black body gives it.
Its image is then added into X, Y and Z, weighted by the CIE fits of Wyman et al. (2013)
integrated against that black body. The spectral helpers are host code in
`Raytracer_bw::Xyz`, bound to Python as `rte3d.xyz`. Under air with almost no molecules,
the solve reproduces a Lambertian floor's colour exactly. The intervals' Rayleigh depth
agrees with RRTMGP's within 5 percent in every band.

**Next:** aerosol optics, then MicroHH integration.

## Validation

Agreement with the reference fluxes shipped in `extern/rrtmgp-data`, which RRTMGP
itself produced:

| | longwave up / down | shortwave up / down |
|---|---|---|
| RFMIP, 100 sites | 4.8e-3 / 1.0e-2 W/m2 | 6.0e-4 / 9.3e-3 W/m2 |
| all-sky, 24 columns | 9.1e-13 / 9.1e-13 W/m2 | 7.2e-11 / 7.2e-11 W/m2 |

RFMIP's own acceptance threshold is 5.8e-2 W/m2. Its reference files are float32, whose
spacing at these magnitudes is 3e-5 W/m2, so its residual is not storage precision — it
is the difference from the k-distribution the 2018 fluxes were generated with. The
all-sky reference was generated with the data that ships beside it, which is why that
one reaches round-off.

## Performance

On a CPU, rte3d is 10 to 25 percent behind the reference Fortran per thread, the gap
closing as the problem grows. Longwave, 256 layers, from `run_rcemip_rte.py
--compare-fortran`, on a 16-core Intel i9-12900 with g++ and gfortran 13.3:

```
                       rte3d      reference    ratio
  256 columns
    1 thread          743 ms         554 ms    0.75x
    16 threads        103 ms         554 ms    5.4x
  4096 columns
    1 thread        12074 ms       10840 ms    0.90x
    16 threads       1828 ms       10840 ms    5.9x
```

The reference kernels are serial on the host, so the 16-thread rows compare rte3d on
16 threads against Fortran on one. Fluxes agree to 1e-13 W/m2 either way. The
per-thread gap is entirely gas optics: timed per stage, rte3d's transport is 13 to 21
percent faster than the reference's, and its gas optics and Planck source together 38
to 62 percent slower. `--breakdown` does not show that split; see
[`cases/RESULTS.md`](cases/RESULTS.md#where-things-stand) for why.

On a GPU, RCEMIP at 65536 columns x 256 layers runs in 1021 ms longwave and 1404 ms
shortwave on an RTX A4500, single precision, and is bound by memory bandwidth
throughout. Against rte-rrtmgp-cpp's CUDA solver, gas optics is at parity and the
transport sweeps are not. The full picture, both hosts and both bands, is in
[`cases/RESULTS.md`](cases/RESULTS.md#where-things-stand).

## Where gas names live

In C++, and only in `Gas_concs` and the k-distribution loader — never in a kernel. The
reference resolves names at two moments: once at load, where the k-distribution is
*reduced* to the gases the host actually supplies and every integer index array is
rebuilt against that shorter list, and once per call, to look up each gas's mixing
ratio. rte3d keeps both in C++ so a host model with no Python can still load a
coefficient file; Python's only job is reading the file into arrays.

The reference loops minor absorbers serially, walking a per-column layer range for
each. rte3d parallelises over (g-point, layer, column) instead, which needs the inverse
mapping — for each g-point, which minor absorbers contribute. `Minor_absorbers` holds
that as a CSR list built once by `build_map`.

## The interpolation is recomputed, not stored

The reference materialises `fmajor(2,2,2,ncol,nlay,nflav)` and
`fminor(2,2,ncol,nlay,nflav)`. Both are pure functions of `ftemp`, `fpress` and `feta`,
so rte3d rebuilds them where they are used (`Gas_optics_kernels::interp_weights`)
rather than storing twelve values per (flavour, layer, column).

The g-point loop pushed the same argument one step further. `jeta`, `feta` and
`col_mix` were stored too, `(nflav, 2, nlay, ncol)` each — 4.0 GB at
`ncol = 65536`, `nlay = 256` — of which every g-point kernel read one flavour, 24 of
the 240 bytes per cell, once per g-point. `Gas_optics_kernels::eta_interp` rebuilds
that one flavour from two `col_gas` values and a `vmr_ref` lookup small enough to stay
in cache, for two divides. `Interp_state` still has the arrays, but only the
kernel-by-kernel tests, which compare them against the reference, ask for them.

What is left in `Interp_state` is `(nlay, ncol)`: seventeen bytes a cell, read by every
kernel in the g-point loop.

rte3d keeps the column as the fastest-varying dimension in these arrays, where the
reference puts `ncol` in the middle. This is the one place where a straight dimension
reversal would not have matched, so the gas-optics tests transpose before calling the
reference. The library itself never transposes.

## One kernel per interpolation, not per quantity

Three quantities come out of the same major-species interpolation, and the kernel that
does it is the most expensive one in the solve. So each rides along with it rather than
re-reading the whole interpolation state to redo the work: the Planck fraction is
`pfracin` interpolated with the weights `kmajor` just used (`compute_tau_lw`), and
Rayleigh scattering is `krayl` with the same weights and the same flavour, combined
with the absorption on the spot (`compute_tau_sw`). `Gas_optics_kernels::interp_major`
is the shared 2x2x2 sum.

The fluxes go the same way. A whole-spectrum solve never looks at a per-g-point flux,
so the solvers do not write one: `Flux_sink` says where a flux is to go, and their last
kernel adds it straight into the running spectral totals. The only g-point flux left is
the shortwave's direct beam, which the last kernel reads back to put it in the totals.

## Single precision without cancellation

Several of the reference's formulas lose their accuracy in single precision, by
cancellation or by a floor sized for double. rte3d rewrites them, mostly after
RRTMGP.jl's precision notes, and checks each against the float64 formula:

- delta-scaling takes `g/(1+g)`, not `(g-g^2)/(1-g^2)`;
- the two-stream `k^2` comes from `2(1-w0)` (shortwave) or `lw_diff_sec*(1-w0)`
  (longwave), and `1 - exp(-2k*tau)` through `expm1` for thin layers;
- the Meador-Weaver numerators are written through `1-e1` and `1-T`, which do not
  cancel as k -> 0;
- the shortwave direct-beam terms are interpolated across their 0/0 at `k*mu0 = 1`,
  where the reference's `+eps` denominator loses them entirely;
- the floor on `k^2` is 1e-12 in both bands, where the reference's `1e4*eps` is 1.2e-3
  in single precision and biases k for w0 near 1;
- the longwave two-stream source is collected into an absorptance and a gradient
  weight, instead of dividing by tau and then differencing; the reference's error grows
  like eps/tau, and is tens of W/m2 at tau ~ 1e-6;
- `feta` is taken relative to the clamped `jeta`, so eta = 1 lands on the last node.

In double precision these change nothing measurable: the fluxes still agree with the
reference to about 1e-13. In single precision they move rte3d closer to the double
answer than the single-precision reference is, so the random comparisons against that
reference leave out the columns where it is the less accurate (thin layers, k*mu0 near
1, k^2 below its floor).

## One source for both vertical orientations

`Rte_kernels::Vert<top_at_1>` in `include_kernels/rte_solver_kernels.h` carries the two
level offsets of a layer. The reference writes every loop out twice, once per
orientation; templating on it keeps the explicit loops the compiler wants while writing
the physics once.

## One g-point at a time

`Solver::solve_lw` and `solve_sw` are the way to run a case. They loop g-points,
and for each one compute the optical properties, compute the clouds when the loop
enters a new band, increment them, run transport, and accumulate the flux. Nothing in
that pipeline carries the spectrum, so the working set is the same whether the
k-distribution has 16 g-points or 256: RCEMIP's full 4096 columns needs 1.2 GB rather
than the 28 GB the spectrally resolved version would have.

Gas optics could share the work that is the same for every g-point of a band -- the
interpolation state, the binary-species interpolation and its weights, the minor
absorbers' scaling -- by computing a band at a time, and for a while it did. On the
LES cloud field that bought about 10 percent on the plane-parallel solves and nothing
on the ray tracers, where the trace is the cost, for one `(nlay, ncol)` array per
g-point of the band per optical property. It was not worth the memory or the code.

The loop body is public as `gas_optics_lw_gpt` / `gas_optics_sw_gpt` and
`solve_lw_gpt` / `solve_sw_gpt`, for callers that want a single g-point — the Monte
Carlo ray tracer, and the tests. `Solve_state` holds what does not depend on the
g-point (the column gas amounts, the table interpolation) plus the one working set
every iteration reuses.

This driver is its own module, `namespace Solver` in `include/solver.h` and
`src/solver.cpp`. It is neither gas optics nor transport but the thing that runs both,
so it sits above `Gas_optics`, which hands it one g-point's optical properties, and
above `Rte_lw` / `Rte_sw`, whose kernels it drives.

Doing it this way is also why the solvers are fast on a CPU: the vertical recurrences
become sweeps over layers with the column loop inside them, which is the structure the
reference Fortran has.

The two backends want opposite nestings for such a sweep: layer-outer with columns
vectorized on CPU, column-parallel with the layer loop inside the kernel on GPU. Both
are driven from the same caller-supplied `f(ilay, icol)` by
`parallel_for_column_sweep` in `include/types.h`, beside `parallel_for_2d`, so that
choice stays in the one file allowed to know which backend is in use.

Boundary conditions ride along at the ends of the sweeps rather than in launches of
their own: the `j == 0` test is invariant in the vectorized column loop, and parallel
regions are the scarcer resource.

Every one of these recurrences reads back, at each step, a value it wrote at the step
before. `parallel_for_column_sweep_carry` hands those to the kernel as
`f(j, icol, TF carried[2])` — registers on GPU, an `(2, ncol)` scratch on CPU — so that
no sweep reads an array it has written. What that buys is not the read, which came out
of cache anyway, but the array: the shortwave's downward flux needs none, and goes
straight into the spectral totals.

`Rte_kernels::adding` is `static`, and has to stay that way. nvcc identifies an extended
device lambda's closure type by its enclosing function, so the sweeps in that template
get the same mangled type in `rte_lw.cpp` and `rte_sw.cpp`, which both instantiate it;
the linker merges them and the launch calls a closure that was never registered. It
segfaults on the host, with nothing for `compute-sanitizer` to report.

## Where the backend RNG lives

Convention 3 says the backend appears in `include/types.h` and nowhere else. The ray
tracer needs a second such file, `include/random.h`, because the generators come from
the vendors and their device APIs are not interchangeable: cuRAND on CUDA, rocRAND on
HIP, and a xorshift on the host. Above that header there are two types, `Rand::Rng` and
`Rand::Qrng_2d`, and the photon walk is written once.

The quasi-random one picks the pixel a photon starts in. Drawing those from a
low-discrepancy sequence rather than a pseudo-random one spreads the photons evenly
over the domain and is worth roughly a factor of two in photon count for the same
noise. There is no host counterpart, so the CPU build draws them pseudo-randomly and is
noisier at the same photon count; it is there to run the test suite, whose tolerances
are set by the photon count anyway.

Every thread seeds its own stream directly, from a SplitMix64-mixed seed at
subsequence zero, rather than calling `curand_init(seed, seed, 0)`: the skip-ahead to
a subsequence of its own cost about 6 ms per launch, a fifth of the walk. The mixing is
what keeps neighbouring threads' streams uncorrelated.

## Reproducible traces

The photon walks score into 64-bit integers with 32 fractional bits, not floats. The
GPU does not order atomic adds the same way twice, and floating-point addition is not
associative, so float counters gave different last bits from run to run; integer
addition does not. A run is now reproducible bit for bit, for 1 to 3 percent of the
walk. The type is `uint64_t`, because Kokkos has a native atomic add for it and lowers
`unsigned long long` to a compare-and-swap loop.

The generators are `__device__` functions where `KOKKOS_INLINE_FUNCTION` is
`__host__ __device__`, and nvcc will not let the second call the first. So the photon
walk carries `RTE3D_DEVICE_FUNCTION` instead, declared in the same header. It costs
nothing -- none of it is ever called on the host -- but it does mean anything that
touches a generator has to be declared that way all the way up.

## Null collisions, not a march through cells

A photon's free path in an inhomogeneous medium is an integral equation. The tracer
avoids it by pretending every cell in a block of a coarse grid has that block's largest
extinction, which makes the medium homogeneous and the free path a single logarithm;
the excess is undone by collisions that do nothing. `create_knull_grid` builds those
maxima, `ngrid_x/y/z` in the case file sets how coarse the blocks are. Coarser blocks
mean more null collisions, finer ones more block faces to cross.

Absorption is not sampled either. Each collision takes its share out of the photon's
weight and scores it, which is the variance reduction of Iwabuchi (2006); Russian
roulette below a weight of a half keeps the walk finite. That is why the energy budget
closes exactly under conservative scattering and only in the mean otherwise.

A block's maximum has a floor, so that clear air does not give an endless free path:
1e-3 per metre in the forward tracers and the shortwave backward one, 1e-6 in the
longwave backward one, as in the reference. The longwave backward tracer scores
emission at every collision, and a floor above the air's own extinction makes each
collision absorb part of a ray, which the roulette then turns into a random number of
partial scores. Under the floor of 1e-3 the longwave image of the LES field had twice
the variance per ray, at a third more cost, of the near-analog walk the 1e-6 floor
gives.

## Where fast math is allowed

`src/CMakeLists.txt` compiles the two ray tracers, `raytracer.cpp` and
`raytracer_lw.cpp`, and only those, with `-use_fast_math` (`-ffast-math` under HIP). Everything else keeps IEEE semantics,
because gas optics and the transport solvers are compared against the Fortran
reference at 1e-13 and would not survive it.

The tracer is different in kind: it samples a Monte Carlo distribution, where two ulp
on a sine is a fraction of the noise the photon count already leaves behind. Without
the flag, `Kokkos::sin`, `cos` and `log` lower to the software implementations,
argument-reduction slow paths and all -- twelve double-precision instructions in a
kernel that never needs one, on a card that runs them at a sixty-fourth of the single
precision rate. With it they become the single hardware instructions rte-rrtmgp-cpp's
kernel gets, and the kernel halves: 3816 SASS instructions to 1992.

Measured on RCEMIP at 65536 columns, single precision: the tracer goes from 10.61 to
10.24 s, and the fluxes move by 0.01% per column against a Monte Carlo noise floor
far above that. The domain-mean fluxes are unchanged to five decimals.

The rest of the code gets one piece of fast math, by hand: `fast_div` in
`include/types.h`, which is `__fdividef` on a GPU in single precision and exactly `a/b`
everywhere else. Fast math on every file was tried and gained 8-16% on the all-sky
case, all of it from the approximate divide -- with `--prec-div=true` restored the gain
was gone. But it broke gas optics, which needs exact division: `col0/(col0 + 0)` must
give exactly 1 for eta to put its weight on the last node, and `tau_rayleigh/tau` must
not exceed 1. So `fast_div` is used in the solvers only, for their reciprocals and
quotients, where the recurrences carry far more rounding than two ulp. That recovers
the solvers' share of the gain, and the CPU and double-precision builds are bit for bit
what they were. A divisor that may be denormal stays an exact division: the hardware
divide returns infinity there, which is why `source_gradient` in `lw_two_stream` still
divides by `tau` with `/`.

It is a gain at moderate column counts only: 9-12% on RCEMIP at 4096 columns, nothing at
65536, where the sweeps are bound by memory bandwidth and the divide is off the critical
path. It costs nothing there either, which is why it stays.

Everywhere else the fix is to keep the transcendental off the device. Gas optics had
one, Helmert's latitude correction to gravity in `compute_col_dry`, which was first
moved to the host and has since been dropped, as upstream dropped it (rte-rrtmgp
#403). With that gone, a single-precision GPU build contains **no double-precision
instruction outside the longwave ray tracer** -- 405 kernels, 69000 instructions,
verified with `cuobjdump -sass`. The longwave tracer's 226 are deliberate: its
cumulative distribution of emitted power is held in double whatever `TF` is, because a
float running total over millions of cells stops resolving the small sources (see
`include/raytracer_lw.h`). They sit in the scan that builds that distribution, the
photon launch that searches it, and the kernels that turn counts into fluxes. Worth re-checking after adding a kernel that calls a
transcendental: the slow path of `sinf`, `cosf` and friends is double precision, and on
a consumer card it runs at a sixty-fourth of the single-precision rate.

## Known defects in the Fortran reference

Each is reproduced or worked around deliberately, and pinned by a test. Another,
`lw_solver_2stream` passing every g-point the first one's `lev_source`, was fixed
upstream in #424; the reference is now compared against directly. The precision
problems above are not listed here: they are faithful to the formulas, just not to
single precision.

- **`LW_diff_sec = 1.66` is a single-precision literal** promoted to double, so its
  value is 1.65999996662139893. rte3d matches it bit-for-bit rather than "fixing" it.
- **From v1.9 to #435, `interpolation` indexed `temp_ref` out of bounds** for a
  temperature off the table: `ftemp` used the unclamped `jtemp_` (rte-rrtmgp #315).
  rte3d kept the clamped index v1.8 used, which #435 restored upstream.
- **`rte_kernels.h` mis-documents `flux_upJac`** as `(ncol,nlay+1,ngpt)`; the Fortran
  declares it `(ncol,nlay+1)`, since only broadband Jacobians are provided.

## Why the test shim exists

The shim exists because `ty_gas_optics_rrtmgp%load` and `ty_cloud_optics_rrtmgp` have
no `bind(C)` entry points. `tests/build_reference.sh` builds a second library from
`tests/shim/rte3d_shim.F90` that exposes them, and Python hands the same raw arrays to
both implementations. To let the shim read the reduced arrays, the build compiles a
*copy* of `mo_gas_optics_rrtmgp.F90` with the type's `private` relaxed; the reference
source is never modified.
