#pragma once

#include <vector>

#include "cloud_optics.h"
#include "gas_concs.h"
#include "gas_optics.h"
#include "raytracer.h"
#include "raytracer_bw.h"
#include "raytracer_lw.h"
#include "rte_lw.h"
#include "rte_sw.h"
#include "source_functions.h"
#include "types.h"


// Running a case. solve_lw and solve_sw run gas optics, the cloud increment and
// transport one g-point at a time, accumulating the fluxes. So no array in the
// pipeline carries more of the spectrum than one g-point. The loop body is public as
// gas_optics_lw_gpt / gas_optics_sw_gpt and solve_lw_gpt / solve_sw_gpt, for callers
// that want a single g-point -- the Monte Carlo ray tracer, and the tests.
//
// This is the layer above both Gas_optics, which gives it the optical properties of a
// g-point, and Rte_lw / Rte_sw, whose transport kernels it drives: Solver::solve_lw
// calls Rte_lw::solver_noscat, not the other way round.
namespace Solver
{
    // The atmosphere a solve sees. col_dry may be empty, in which case it is derived
    // from plev and the water vapour, as the reference does. tlev and tsfc are
    // longwave only.
    struct Atmosphere
    {
        Array_2d<const TF> play;     // (nlay, ncol)
        Array_2d<const TF> plev;     // (nlev, ncol)
        Array_2d<const TF> tlay;     // (nlay, ncol)
        Array_2d<const TF> tlev;     // (nlev, ncol)
        Array_1d<const TF> tsfc;     // (ncol)
        Array_2d<const TF> col_dry;  // (nlay, ncol), may be empty
    };

    // Cloud optical properties of one band, which every g-point of that band shares:
    // the lookup tables are resolved by band, not by g-point. Empty tau means no
    // clouds. ssa and g are empty for an absorption-only set, as the longwave all-sky
    // case uses.
    struct Cloud_band
    {
        Array_map_2d<const TF> tau;   // (nlay, ncol)
        Array_map_2d<const TF> ssa;   // (nlay, ncol), may be empty
        Array_map_2d<const TF> g;     // (nlay, ncol), may be empty
    };

    // The clouds as a caller has them: water paths and particle sizes. The solves
    // compute each band's optical properties as they come to it, with cloud_band, into
    // tau, ssa and g, which they allocate for the columns they have in hand: so the
    // clouds never cost more than three arrays of those whatever the number of bands.
    // A null optics means no clouds.
    struct Cloud_input
    {
        const Cloud_optics* optics = nullptr;
        Array_2d<const TF> clwp, ciwp, reliq, dgice;   // (nlay, ncol)
        Array_3d<TF> tau, ssa, g;   // (1, nlay, ncol); ssa and g only for two_stream
        bool two_stream = false;
        bool delta_scale = false;
    };

    // Without two_stream the clouds only absorb, which is what a no-scattering
    // longwave solve takes, and delta_scale is ignored. The band arrays are left for
    // the solve to allocate.
    Cloud_input make_clouds(
            const Cloud_optics* optics,
            const Array_2d<const TF>& clwp,
            const Array_2d<const TF>& ciwp,
            const Array_2d<const TF>& reliq,
            const Array_2d<const TF>& dgice,
            const bool two_stream,
            const bool delta_scale);

    // The cloud optical properties of band ibnd, delta-scaled when asked, computed
    // into c's one-band arrays, which must be allocated: they hold until the next
    // call. Empty when there are no clouds.
    Cloud_band cloud_band(const Cloud_input& c, const int ibnd);

    // Everything a per-g-point solve needs that does not depend on the g-point, plus
    // the one g-point's working set that every iteration reuses. Built by prepare().
    struct Solve_state
    {
        Col_gas col_gas;        // (ngas+1, nlay, ncol), formed where read
        Array_2d<TF> dry;       // (nlay, ncol), col_gas's dry air when the caller gives none
        Interp_state interp;
        int sfc_lay = 0;        // 0-based layer adjacent to the surface

        // One g-point's optical properties, (nlay, ncol), overwritten each iteration.
        // ssa and g are empty for the longwave without scattering, pfrac for the
        // shortwave.
        Array_2d<TF> tau, ssa, g, pfrac;

        // One g-point's Planck sources, overwritten each iteration.
        Array_2d<TF> lay_source, lev_source;
        Array_1d<TF> sfc_source, sfc_source_jac;

        // This g-point's fluxes, before they are accumulated.
        Array_2d<TF> flux_up, flux_dn, flux_dir;

        // The transport solvers' own working set, likewise reused every iteration.
        // Only the one the band in question uses is allocated.
        Rte_lw::Noscat_scratch lw_noscat;
        Rte_lw::Two_stream_scratch lw_2stream;
        Rte_sw::Two_stream_scratch sw_2stream;

        Source_func_lw sources() const
        { return Source_func_lw{lay_source, lev_source, sfc_source, sfc_source_jac}; }
    };

    // Column gas amounts and the table interpolation, once for the whole spectrum,
    // plus every array the per-g-point loop reuses. do_lw allocates the Planck
    // sources and finds the surface layer; weights is the longwave quadrature, whose
    // host mirror the no-scattering solver needs, and is ignored otherwise.
    // lw_scattering allocates the two-stream working set instead of the quadrature's.
    // Without with_transport the per-g-point fluxes and the transport solvers' working
    // set are left out, for a caller that traces rays instead.
    Solve_state prepare(
            const Kdist_gas& k,
            const Gas_concs& gas_concs,
            const Atmosphere& atm,
            const bool do_lw,
            const bool do_jacobian = false,
            const Array_1d<const TF>& weights = Array_1d<const TF>(),
            const bool lw_scattering = false,
            const bool with_transport = true);

    // Where the accumulated fluxes go. The broadband views are required; the by-band
    // ones may be empty, in which case no by-band reduction is done. dir is shortwave
    // only, and up_jac longwave only.
    struct Fluxes_out
    {
        Array_2d<TF> up;          // (nlev, ncol)
        Array_2d<TF> dn;          // (nlev, ncol)
        Array_2d<TF> dir;         // (nlev, ncol), shortwave only
        Array_2d<TF> up_jac;      // (nlev, ncol), longwave only, may be empty

        Array_3d<TF> up_byband;   // (nbnd, nlev, ncol), may be empty
        Array_3d<TF> dn_byband;
        Array_3d<TF> dir_byband;
    };

    // Gas optics for g-point igpt into the state's arrays: absorption optical depth
    // and Planck fraction in the longwave, total extinction and Rayleigh fraction in
    // the shortwave. with_g also zeroes the shortwave's g, which only a cloud
    // increment needs.
    void gas_optics_lw_gpt(
            const Kdist_gas& k,
            const Solve_state& state,
            const Atmosphere& atm,
            const int igpt);

    void gas_optics_sw_gpt(
            const Kdist_gas& k,
            const Solve_state& state,
            const Atmosphere& atm,
            const int igpt,
            const bool with_g);

    // One g-point, from its gas optics to its fluxes: Planck sources, the cloud
    // increment, and transport. The g-point's gas optics must already be in the
    // state; the cloud increment goes into them in place, and clouds are those of
    // igpt's band, as cloud_band gives them. The fluxes go wherever the sinks say: a
    // caller after a single g-point points them at state.flux_up / flux_dn, while
    // solve_lw below points them straight at the spectral totals, so that no
    // per-g-point flux is ever written and read back. flux_up_jac is accumulated into
    // if it is not empty.
    //
    // secants is (nmus, ncol) and shared by every g-point, as the reference's
    // rte_lw fills it. sfc_emis and inc_flux are (ngpt, ncol); this takes their
    // g-point slices.
    void solve_lw_gpt(
            const Kdist_gas& k,
            const Solve_state& state,
            const Atmosphere& atm,
            const bool top_at_1,
            const int igpt,
            const Array_map_2d<const TF>& secants,   // (nmus, ncol)
            const Array_1d<const TF>& weights,       // (nmus)
            const Array_map_1d<const TF>& sfc_emis,  // (ncol)
            const Array_map_1d<const TF>& inc_flux,  // (ncol), may be empty
            const Cloud_band& clouds,
            const bool scattering,
            const Flux_sink& flux_up,
            const Flux_sink& flux_dn,
            const Array_2d<TF>& flux_up_jac);        // (nlev, ncol), may be empty

    // As above for the shortwave. flux_dn and flux_dir need their g-point arrays: the
    // adding sweep and the direct beam both read back what they wrote a level before.
    void solve_sw_gpt(
            const Kdist_gas& k,
            const Solve_state& state,
            const Atmosphere& atm,
            const bool top_at_1,
            const int igpt,
            const Array_2d<const TF>& mu0,               // (nlay, ncol)
            const Array_map_1d<const TF>& sfc_alb_dir,   // (ncol)
            const Array_map_1d<const TF>& sfc_alb_dif,   // (ncol)
            const Array_map_1d<const TF>& inc_flux_dir,  // (ncol)
            const Array_map_1d<const TF>& inc_flux_dif,  // (ncol), may be empty
            const Cloud_band& clouds,
            const Flux_sink& flux_up,
            const Flux_sink& flux_dn,
            const Flux_sink& flux_dir);

    // The whole spectrum: prepare, then loop the above and accumulate.
    //
    // n_col_block solves the columns that many at a time, so that the working set --
    // the gas optics, the clouds, the transport scratch and the per-g-point fluxes --
    // is that many columns wide rather than ncol. The inputs and the fluxes stay
    // whole; each block is gathered from them and its fluxes put back. The answer is
    // the same bit for bit, since every column is solved exactly as before. 0, or
    // anything from ncol up, is one block of every column, without any gathering.
    //
    // The boundary conditions -- sfc_emis, inc_flux, sfc_alb_* and inc_flux_* -- are
    // (ngpt, ncol), or have either extent 1 to be the same along that dimension:
    // (1, ncol) is one value per column for every g-point, (ngpt, 1) one per g-point
    // for every column, (1, 1) one number. Spatially uniform ones then cost nothing
    // like ngpt*ncol of memory.
    void solve_lw(
            const Kdist_gas& k,
            const Gas_concs& gas_concs,
            const Atmosphere& atm,
            const bool top_at_1,
            const Array_2d<const TF>& secants,     // (nmus, ncol)
            const Array_1d<const TF>& weights,     // (nmus)
            const Array_2d<const TF>& sfc_emis,    // (ngpt|1, ncol|1)
            const Array_2d<const TF>& inc_flux,    // (ngpt|1, ncol|1), may be empty
            const Cloud_input& clouds,
            const bool scattering,                 // solve with scattering, not by quadrature
            const Fluxes_out& fluxes,
            const int n_col_block = 0);

    void solve_sw(
            const Kdist_gas& k,
            const Gas_concs& gas_concs,
            const Atmosphere& atm,
            const bool top_at_1,
            const Array_2d<const TF>& mu0,             // (nlay|1, ncol|1)
            const Array_2d<const TF>& sfc_alb_dir,     // (ngpt|1, ncol|1)
            const Array_2d<const TF>& sfc_alb_dif,     // (ngpt|1, ncol|1)
            const Array_2d<const TF>& inc_flux_dir,    // (ngpt|1, ncol|1)
            const Array_2d<const TF>& inc_flux_dif,    // (ngpt|1, ncol|1), may be empty
            const Cloud_input& clouds,
            const Fluxes_out& fluxes,
            const int n_col_block = 0);

    // The whole shortwave spectrum through the Monte Carlo ray tracer instead of the
    // two-stream solver. Same gas optics and the same cloud properties; only the
    // transport differs, and with it the shape of what comes out -- three-dimensional
    // absorption and boundary fluxes rather than a profile per column.
    //
    // The columns are the ray tracer's horizontal grid, ncol = grid.nx*grid.ny with
    // the column index i + j*nx. The sun is one direction for the whole domain, so
    // mu0 and azi are scalars, and toa_src is the solar irradiance per g-point on the
    // host, since the tracer needs it as a number rather than an array.
    //
    // Cloud properties are handed to the tracer separately rather than incremented
    // into the gas ones: a scattering event has to know whether a cloud droplet or a
    // molecule did it, and the two have different phase functions.
    void solve_sw_rt(
            const Kdist_gas& k,
            const Gas_concs& gas_concs,
            const Atmosphere& atm,
            const bool top_at_1,
            const Raytracer::Grid& grid,
            const int photons_per_pixel,
            const bool independent_column,
            const TF mu0,
            const TF azi,
            const Array_1d_h<const TF>& toa_src,      // (ngpt), on the host
            const Array_2d<const TF>& sfc_alb_dir,    // (ngpt|1, ncol|1), as solve_sw
            const Array_1d<const int>& sfc_type,      // (ncol), see Raytracer::trace_rays
            const Cloud_input& clouds,
            const Raytracer::Fluxes_rt& fluxes,
            const unsigned int seed = 0,          // photon paths, see Raytracer::trace_rays
            const int n_col_block = 0);           // as for solve_lw

    // The whole longwave spectrum through the Monte Carlo ray tracer instead of the
    // no-scattering solver, as solve_sw_rt is for the shortwave.
    //
    // The columns are the ray tracer's horizontal grid, ncol = grid.nx*grid.ny with
    // the column index i + j*nx. Clouds are handed to the tracer separately rather
    // than incremented into the gas optical depth, so that a scattering event can tell
    // which of the two deflected the photon; clouds.ssa and clouds.g may be empty,
    // which is a cloud that only absorbs, and is what a longwave case without
    // scattering wants.
    //
    // Layers above the box are lumped into its top cell, as the shortwave lumps them.
    // That air is warm at its bottom and cold at its top, so each traced g-point first
    // solves it plane-parallel on its own and the cell emits down and up what that
    // solve says it does; see Raytracer_lw::trace_rays. The reference instead runs
    // the plane-parallel solver over the whole column and feeds its downward flux at
    // the top of the box in as a domain-mean scalar.
    //
    // min_mfp_grid_ratio makes the tracer skip the g-points it cannot learn anything
    // from. Where the gas is opaque on the scale of a grid cell -- the shortest gas
    // mean free path in the box below min_mfp_grid_ratio times the horizontal grid
    // spacing -- a photon is absorbed before it can cross a cell, so there is no
    // horizontal transport to resolve and the plane-parallel solve is the same answer,
    // reached with no photons and no Monte Carlo noise. Returns how many g-points were
    // actually traced. Zero traces everything; the reference's default is 1.
    //
    // The fallback solve follows the caller's own scattering switch, so it is the same
    // solver a plane-parallel run of the case would have used.
    //
    // n_lump_angles > 0 solves the air lumped into the top cell with that many Gauss
    // angles instead of secants and weights. The tracer integrates what that air sends
    // into the box over every direction, so a single-angle solve of it biases the box:
    // 4 angles remove the ~1 W/m2 that a diffusivity angle leaves in the absorption
    // below a 3 km top (cases/tod_lumping), while the fallback keeps its own secants.
    //
    // With n_col_block both ray tracers build each g-point's scene a block of columns
    // at a time: the tracer needs the whole box at once, but only its bundled optics,
    // emission and counts, not the gas optics and clouds they are made from. Those
    // are then recomputed per block for every g-point, and the longwave first finds
    // min_mfp_grid_ratio's largest extinction per g-point in a sweep of its own.
    int solve_lw_rt(
            const Kdist_gas& k,
            const Gas_concs& gas_concs,
            const Atmosphere& atm,
            const bool top_at_1,
            const Raytracer_lw::Grid& grid,
            const int photons_per_pixel,
            const bool independent_column,
            const Array_2d<const TF>& sfc_emis,   // (ngpt|1, ncol|1), as solve_lw
            const Array_2d<const TF>& secants,    // (nmus, ncol) for the fallback
            const Array_1d<const TF>& weights,    // (nmus)
            const TF min_mfp_grid_ratio,
            const Cloud_input& clouds,
            const bool scattering,
            const Raytracer_lw::Fluxes_lw& fluxes,
            const unsigned int seed = 0,          // photon paths, see Raytracer::trace_rays
            const int n_col_block = 0,            // as for solve_lw
            const int n_lump_angles = 0);         // see below

    // The whole shortwave spectrum through the backward tracer: a radiance image of
    // the box from a camera, summed over g-points [W/m2/sr]. The inputs are those of
    // solve_sw_rt, and so is the scene each g-point is traced through. radiance is
    // (camera.ny, camera.nx) and is overwritten. See Raytracer_bw::trace_rays_sw, also
    // for q_estimate.
    void solve_sw_bw(
            const Kdist_gas& k,
            const Gas_concs& gas_concs,
            const Atmosphere& atm,
            const bool top_at_1,
            const Raytracer::Grid& grid,
            const Raytracer_bw::Camera& camera,
            const int photons_per_pixel,
            const TF mu0,
            const TF azi,
            const Array_1d_h<const TF>& toa_src,      // (ngpt), on the host
            const Array_2d<const TF>& sfc_alb_dir,    // (ngpt|1, ncol|1)
            const Array_1d<const int>& sfc_type,      // (ncol)
            const Cloud_input& clouds,
            const Array_2d<TF>& radiance,             // (camera.ny, camera.nx)
            const unsigned int seed = 0,
            const int n_col_block = 0,
            const TF q_estimate = Raytracer_bw::q_estimate_default());

    // The same for the longwave, with the inputs of solve_lw_rt. Every g-point is
    // traced: an image has nothing a plane-parallel solve could stand in for, so there
    // is no min_mfp_grid_ratio. The air lumped into the top cell is solved
    // plane-parallel first, as solve_lw_rt does it, with secants and weights or with
    // the two-stream solver when scattering, and the cell shows each direction what
    // that air sends that way. bands, 0-based, limits the image to those bands, as a
    // thermal camera looks through the atmospheric window only; empty traces them all.
    void solve_lw_bw(
            const Kdist_gas& k,
            const Gas_concs& gas_concs,
            const Atmosphere& atm,
            const bool top_at_1,
            const Raytracer::Grid& grid,
            const Raytracer_bw::Camera& camera,
            const int photons_per_pixel,
            const Array_2d<const TF>& sfc_emis,   // (ngpt|1, ncol|1)
            const Array_2d<const TF>& secants,    // (nmus, ncol), for the lumped air
            const Array_1d<const TF>& weights,    // (nmus)
            const Cloud_input& clouds,
            const bool scattering,
            const Array_2d<TF>& radiance,         // (camera.ny, camera.nx)
            const unsigned int seed = 0,
            const int n_col_block = 0,
            const std::vector<int>& bands = {},
            const int n_lump_angles = 0);         // as for solve_lw_rt

    // True colour from the backward tracer, after solve_gpu_xyz in rte-rrtmgp-cpp:
    // X, Y and Z images of the box, (3, camera.ny, camera.nx), overwritten. Only the
    // bands that carry colour are traced, each split into n_sub wavelength intervals
    // with their own Rayleigh scattering; see Raytracer_bw::Xyz. The inputs are those
    // of solve_sw_bw, and band_lims_wavenum (nbnd, 2) in cm-1 is the band limits of
    // the k-distribution's file. With n_sub 1 a band is traced once, with RRTMGP's
    // Rayleigh scattering.
    void solve_sw_bw_xyz(
            const Kdist_gas& k,
            const Gas_concs& gas_concs,
            const Atmosphere& atm,
            const bool top_at_1,
            const Raytracer::Grid& grid,
            const Raytracer_bw::Camera& camera,
            const int photons_per_pixel,
            const TF mu0,
            const TF azi,
            const Array_1d_h<const TF>& toa_src,             // (ngpt), on the host
            const Array_2d_h<const TF>& band_lims_wavenum,   // (nbnd, 2), on the host
            const Array_2d<const TF>& sfc_alb_dir,           // (ngpt|1, ncol|1)
            const Array_1d<const int>& sfc_type,             // (ncol)
            const Cloud_input& clouds,
            const Array_3d<TF>& xyz,                         // (3, camera.ny, camera.nx)
            const int n_sub = 3,
            const unsigned int seed = 0,
            const int n_col_block = 0,
            const TF q_estimate = Raytracer_bw::q_estimate_default());

    void init_python_bindings(py::module_& m);
}
