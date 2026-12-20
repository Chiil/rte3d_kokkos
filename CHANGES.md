# Changes from the reference rte-rrtmgp

What rte3d does differently from the Fortran reference (`rte-rrtmgp/`, followed to
main #438, v1.10) and why. [`DESIGN.md`](DESIGN.md) has the full reasoning.

## Structure

| change | motivation |
|---|---|
| Kokkos C++, one source for CPU and GPU; backend only in `types.h` and `random.h` | One code path, no duplicated CPU/GPU trees as in rte-rrtmgp-cpp |
| Arrays `(ngpt, nlay, ncol)`, row-major, 0-based | Same bytes as the Fortran arrays: no transposes in tests, column unit-stride for coalescing and vectorization |
| Gas-optics state arrays keep `ncol` fastest, where the reference has it in the middle | Same unit-stride column everywhere; the tests transpose for this one case |
| Plain structs and free functions replace the class hierarchy of `rte/frontend/` and `rrtmgp/frontend/` | No inheritance or virtuals in the frontend |
| No NetCDF in C++; Python reads files, C++ reduces the k-distribution | A host model can load coefficients without Python; I/O stays out of the library |
| `namespace Solver` drives gas optics, clouds and transport | The reference has no driver; this one is the single way to run a case |

## Execution

| change | motivation |
|---|---|
| Whole solve runs one g-point at a time | Working set does not scale with the spectrum: 1.2 GB instead of 28 GB for RCEMIP at 4096 columns |
| Minor absorbers parallel over (g-point, layer, column), through a CSR map per g-point | The reference loops them serially per column range, which does not parallelize |
| Interpolation weights (`fmajor`, `fminor`, `jeta`, `feta`, `col_mix`) recomputed in the kernel instead of stored | Saves GBs at large column counts; they are cheap functions of a few stored values |
| Planck fraction and Rayleigh computed in the same kernel as the major-species optical depth | One pass over the costliest interpolation instead of three |
| Solvers add straight into the spectral flux totals; no per-g-point flux arrays | Less memory and traffic |
| Vertical recurrences as column sweeps with carried values in registers | No sweep rereads an array it wrote; fewer scratch arrays |
| `Vert<top_at_1>` template instead of writing every loop twice | The physics is written once for both orientations |
| `top_at_1` decided once, from one column | The reference decides it in several places |

## Numerics (the results differ from the reference here)

Mostly from RRTMGP.jl's precision notes. They matter in single precision; in double
precision the fluxes agree with the reference to about 1e-13.

| change | motivation |
|---|---|
| Delta-scaling uses `g/(1+g)` instead of `(g-g²)/(1-g²)` | No cancellation as g → 1 (error in g' 4e-5 → 3e-8) |
| Two-stream `k²` from `2(1-w0)` (SW) or `lw_diff_sec·(1-w0)` (LW); `1-exp(-2kτ)` via `expm1` | No cancellation as w0 → 1 or τ → 0 |
| Meador-Weaver numerators rewritten through `1-e1` and `1-T` | No O(1) cancellation as k → 0 |
| SW direct beam interpolated across the singularity at k·μ0 = 1 | The reference's `+eps` denominator loses Rdir/Tdir in single precision (errors up to 0.2 of the incoming flux) |
| Floor on `k²` is 1e-12 in both bands, not `1e4·eps` | `1e4·eps` = 1.2e-3 in single precision and biases k (up to 0.6 W/m²) |
| LW two-stream source rewritten without the divide-by-τ difference | The reference's error grows like eps/τ (37.6 W/m² single precision at τ = 1e-6) |
| Ray tracers keep every new direction at least 1e-6 off the horizontal in cosine | A deviate of exactly 0 or 0.5 (one in 2^24 in single precision) gave `direction.z == 0`, a photon that cannot leave its layer |
| Ray tracers end a photon after 10^7 events, depositing its weight in its last cell | Where `k_abs/k_ext_null` rounds `1 - f_abs` to one, a trapped photon never loses weight and hung the whole launch |
| Ray tracers clamp a cell's absorption to `[0, k_null]` (after rte-rrtmgp-cpp #86) | Rounding can put the scattering a hair above the extinction, and a collision a rounding from a block face can land in a cell of the next block; unclamped, the weight leaves `[0, 1]` |
| Backward SW: a ray is in the solar disk when `\|d×s\|² < sin²(half angle)`, not `d·s > cos(half angle)` (after rte-rrtmgp-cpp #86) | In single precision the cosine of the half angle is 180 roundings from one, and the dot product's own rounding moves the edge of the disk by about a percent |

## Reference defects

| defect | handling |
|---|---|
| `LW_diff_sec = 1.66` is a single-precision literal | Matched bit-for-bit, not fixed |
| `flux_upJac` mis-documented in `rte_kernels.h` | Follows the Fortran declaration `(ncol, nlay+1)` |
| `lw_solver_noscat` sets the top radiance to `inc_flux/(pi*weight)`, so each of `nmus` angles returns the full incident flux (#427, open) | Fixed: `inc_flux/pi`, so the quadrature returns `inc_flux*sum(weights)`; tests compare against the reference with a matched boundary condition |

Three defects rte3d fixed during the port have since been fixed upstream, the same way,
in #435 and #437: `ftemp` read `temp_ref` out of bounds off the table (#315); the Planck
`interpolate1D` took its fraction from the unclamped position (#426); `feta` put all
weight on the wrong node at eta = 1, which an absent second gas gives (#425). The tests
compare against the reference in all three cases, so a reference before #437 fails them.

## Not ported

| item | reason |
|---|---|
| `lw_transport_1rescl` (Tang et al. 2018 rescaling) | Its two orientation branches read the upward radiance at different levels; reported as #429, to be resolved with the reference authors before reproducing it |
| `zero_array_*` | `Kokkos::deep_copy` does the same |
| Pade cloud optics | No shipped coefficient file has Pade coefficients; lookup tables only |
| Aerosol optics | Not done yet |
| Backward tracers: Mie phase tables, Cox-Munk rough surfaces, the cloud-property camera maps (`accumulate_clouds`) | Not done yet; clouds scatter as Henyey-Greenstein, as in the forward tracers |
| True colour: the spectral land-use albedo (`spectral_albedo`) | The case gives an albedo per band, which every interval of the band takes |

## Additions

| item | motivation |
|---|---|
| 3D Monte Carlo ray tracers for SW and LW (after rte-rrtmgp-cpp) | 3D radiation for LES; use the same gas and cloud optics as the two-stream |
| Integer photon counters (fixed point) and per-thread seeding | Traces reproduce bit for bit; RNG setup is cheaper |
| Null-collision blocks take exactly the cells they overlap (after rte-rrtmgp-cpp #86; the reference took one cell of the next block too) | Fewer null collisions next to clouds that sit just beyond a block face |
| SW forward tracer: a nonzero seed XORs a digital shift into the quasi-random pixel sequence (after rte-rrtmgp-cpp #86) | Repeated seeded calls draw photons from other points, not the same ones; every pixel keeps its photon count; seed 0 unchanged |
| `min_mfp_grid_ratio` fallback to plane-parallel for opaque g-points | No photons spent where there is no horizontal transport |
| Ray tracers take the box's face heights `z_lev`, which may be unequally spaced (after rte-rrtmgp-cpp #79); the opacity test for the fallback is on extinction | LES grids are stretched in the vertical; the walk is compiled for both spacings and takes the equal-spacing arithmetic where it applies |
| SW ray tracer: a surface type per column, Lambertian, specular water (Fresnel, n = 1.34) or water with a Lambertian albedo below (after rte-rrtmgp-cpp #82); all Lambertian by default | Water mirrors the sun; a Lambertian surface draws no extra random number, so its traces are unchanged |
| LW: the air above the box lumped into its top cell, which emits each hemisphere from a source linear in height, fitted to the flux and the cosine-averaged radiance that air sends out of the face it leaves through, and scaled to a plane-parallel solve's flux (constant per hemisphere before, which got the flux but not the grazing angles the cells beneath absorb: they cooled 4% too much in the test case) | One source for air 75 K warmer at its bottom sent 12% too little into the box; rte-rrtmgp-cpp instead drops the air and feeds in a domain-mean flux, losing the outgoing longwave |
| Backward (camera) ray tracers for SW and LW (after rte-rrtmgp-cpp's `raytracer_bw_*`): fisheye, rectangular and top-of-atmosphere cameras, and `Solver::solve_lw_bw` / `solve_sw_bw` over the spectrum | Radiance images of the same scene the forward tracers solve, from the same bundled optics and null-collision grid |
| Backward tracers: the air above the box stays lumped into the top cell, rather than walked as a background profile; in the LW a ray looking up into that cell sees its downward source, and one looking down its upward one, the same as the forward tracer's | One treatment of the air above for all four tracers; the reference's profile is the domain's first column only |
| Backward SW: the transmittance to the sun and the sky is ratio tracking over the null-collision grid, with roulette below 0.3, where the reference uses decomposition tracking with a minimum-extinction grid and scores 0 or 1 | Unbiased either way; less noise, and no second grid. The roulette ends a walk into a cloud about as soon as the reference does: on the LES camera the image takes 18% less time than with roulette below 1e-3, for 2% more variance per ray. A minimum-extinction grid under ratio tracking was tried and was slower: clear air sits on the majorant's floor and cloudy blocks' minimum is clear air, so it removes few collisions |
| Backward SW: a sun or sky estimate goes through roulette on what it could contribute before its transmittance walk, below half the radiance of a white surface under the sun and the sky; the reference walks every one | Most estimates add almost nothing, back-scatter off cloud drops above all. On the LES camera an image takes 55% less time for 30% more variance per ray, 1.65 times the efficiency; 0.3 to 1 did nearly as well. `q_estimate` sets the threshold and 0 turns it off, which the tests use to check clear air over a floor exactly |
| Backward SW: a camera ray that leaves the top before any scattering or reflection sees the diffuse sky | The reference scores nothing there, so the sky itself is black in its images when `inc_dif` is not zero |
| Backward tracers: one thread per pixel, summing in a register; an image of fewer than 65536 pixels splits each pixel's rays over several threads and adds their sums in a fixed order | No atomics, so an image is the same bits on every run for a given seed; an 8x8 test camera took minutes per image on a GPU with one thread per pixel |
| True colour from the backward SW tracer (after `solve_gpu_xyz`): `Solver::solve_sw_bw_xyz` into X, Y and Z, each band split into `n_sub` intervals with a Bodhaine (1999) Rayleigh cross-section and a 5778 K share of its sunlight | Images to look at, comparable with the reference's |
| LW forward tracer: net exchange, each absorption scoring its weight times `(B_e - B_a)/(B_e + B_a)` and the emitter giving back the sum; the surface and the top are absorbers like the cells, and their fluxes come from their net exchange (after rte-rrtmgp-cpp #86). A lumped top cell absorbs at the source of the opposite hemisphere, the one the reverse path is emitted at | Unbiased and far less noisy: on the LES field the heating-rate noise per cell fell 45-fold (1000-fold with every g-point traced) and the surface fluxes' 8-fold, at no cost in run time |
| LW tracers: the source is linear in height within a cell, between `lev_source` at its faces; a cell emits at their mean, from a height drawn in proportion to the source, and a backward ray collects it where it collides (after rte-rrtmgp-cpp #86). The lumped top cell stays homogeneous | A source constant per cell emits an optically thick cell's face at its mean temperature: 5% too much out of the cold top of a slab at 2 optical depths per cell |
| Backward LW: the image can be limited to a set of bands (`bands`; `camera-window` in micron in `run_case.py`) | A thermal camera looks through the 8-14 micron window, where the surface and cloud bases show through the air; the whole spectrum has a few kelvin of contrast where the window has tens |
| True colour: the bands traced are those carrying at least 0.1% of the colour, from the file's wavenumber limits; the reference names bands 10-12 | The same three bands for the shipped files, without depending on their numbering |
| True colour: midpoint sums for the spectral integrals, where the reference takes left sums for Planck and Rayleigh | Second-order accurate; differs from the reference's factors by well under 0.1% |
| Fast math in the ray-tracer files only | Monte Carlo noise is far above the cost of fast math; everything else stays IEEE |
| Approximate division (`fast_div`) in the SW and LW solvers, GPU single precision only | 5-16% faster solves up to ~16k columns, neutral at 65536 where the sweeps are memory-bound; gas optics keeps exact division for its invariants |
