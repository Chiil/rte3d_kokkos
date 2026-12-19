#pragma once

#include "raytracer.h"
#include "types.h"


// The longwave Monte Carlo ray tracer: forward, three-dimensional, null-collision.
//
// The Kokkos counterpart of raytracer_lw.cu in rte-rrtmgp-cpp. It walks photons
// through the same box as the shortwave tracer of raytracer.h, over the same
// null-collision grid, with the same phase functions -- everything in
// raytracer_common.h is shared. Two things are its own.
//
// The first is where photons come from. Shortwave photons all enter at the top of the
// domain; longwave photons are emitted by every cell of the atmosphere, by the surface
// and by the top boundary, in proportion to the local Planck source and the local
// absorption. So a photon launch has to draw an emitter out of (nz+2)*ncol of them,
// which is what the cumulative distribution in Scratch is for.
//
// The second is what they score: net exchange (De Lataillade et al., 2002; after
// rte-rrtmgp-cpp #86). Wherever a photon is absorbed -- in a cell, at the surface, out
// of the top -- it deposits not the weight absorbed but that weight times
// (B_e - B_a)/(B_e + B_a), with B_e the source where it was emitted and B_a the
// source of the absorber, and when it terminates its total deposit is taken back off
// whatever emitted it. Each path then scores the net exchange between its two ends,
// with the balance heuristic over the two directions it could have been sampled in
// (Veach and Guibas, 1995): emission is drawn in proportion to the source, so the
// reverse path is drawn in proportion to B_a, and the factor is what makes the pair
// unbiased. flux_net is absorption minus emission, the flux divergence that a
// longwave heating rate is built from, and between cells at nearly the same
// temperature each path contributes nearly nothing, rather than a large absorption
// and a large emission that only cancel in the mean.
//
// The surface and the top are absorbers like any other: a black top at the source
// inc_dif/pi, and the surface at its own, absorbing its emissivity's share of what
// arrives. Their fluxes come out of their net exchange: the surface's is
// emis*(sfc_dn - pi*B_sfc), the top's toa_up - toa_dn.
//
// Reciprocity is what the factor rests on, and the lumped top cell does not emit
// isotropically. It holds all the same with a source per direction: a photon absorbed
// there while travelling up is the reverse of one the cell emits down, so it is
// scored against the cell's downward source where it is absorbed, and one travelling
// down against its upward one.
//
// Aerosols and the Mie phase function are left out, as in the shortwave tracer.
namespace Raytracer_lw
{
    using Raytracer::Count;
    using Raytracer::Grid;
    using Raytracer::Optics_cell;
    using Raytracer::Vector;


    // Where the fluxes go, accumulated over g-points by the caller. flux_net is per
    // unit height [W/m3] and signed: positive where the cell absorbs more than it
    // emits.
    // Two levels are reported above the surface, and with layers lumped they are not
    // the same level. The box's top cell stands in for the whole atmosphere above, so
    // the top of the box is the top of the *atmosphere* -- toa_dn is zero there, as it
    // should be, and toa_up is the outgoing longwave. What a host model coupled to the
    // resolved field wants is the pair at the bottom of that cell, where the resolved
    // domain actually ends: tod_dn is the flux the air above sends down into it. With
    // nothing lumped the two levels coincide and both pairs carry the same numbers.
    struct Fluxes_lw
    {
        Array_1d<TF> toa_dn;    // (ncol) downward at the top of the atmosphere
        Array_1d<TF> toa_up;    // (ncol) upward at the top of the atmosphere
        Array_1d<TF> tod_dn;    // (ncol) downward at the top of the resolved domain
        Array_1d<TF> tod_up;    // (ncol) upward at the top of the resolved domain
        Array_1d<TF> sfc_dn;    // (ncol) downward at the surface
        Array_1d<TF> sfc_up;    // (ncol) upward at the surface
        Array_2d<TF> flux_net;  // (nz, ncol) absorbed minus emitted

        static Fluxes_lw make(const Grid& grid);

        void zero() const;
    };


    // Everything a trace reuses from one g-point to the next. Built once before the
    // g-point loop, as Raytracer::Scratch is, because freeing a device allocation per
    // g-point synchronizes the device.
    struct Scratch
    {
        Array_2d<Optics_cell> optics;   // (nz, ncol)
        Array_3d<TF> k_null;            // (kn_z, kn_y, kn_x) maximum extinction per block

        // The emitted power of every source, and its running total. Row 0 of the
        // emission is the surface, rows 1 to nz the cells of the box from the bottom
        // up, and row nz+1 the top boundary -- the same slot order as the reference's
        // alias table. The cumulative distribution is flat over those slots, and a
        // photon launch finds its emitter by searching it.
        //
        // In double whatever TF is: a float running total over millions of cells stops
        // resolving the small emitters once it passes 2^24 times their weight, and
        // they would become unsamplable. Its last element is the total emitted power,
        // so no separate reduction is needed and nothing has to reach the host.
        Array_2d<TF> emission;          // (nz+2, ncol)
        Array_1d<double> cdf;           // ((nz+2)*ncol)

        // The Planck source at the faces of the cells, from the surface up, which a
        // cell's emission varies linearly between. See Raytracer::bundle_lev_source.
        Array_2d<TF> lev_source;        // (nz+1, ncol)

        // A lumped top cell's own face sources, a pair per direction between which
        // what it emits that way is linear in height: rows 0 and 1 the downward
        // emission's bottom and top, rows 2 and 3 the upward's, each pair fitted to what
        // the air above emits out of the face its direction leaves through, when the
        // caller gives that (Lumped_cell::make); else all that air's
        // optical-depth-weighted mean source. And the share of its emission that goes
        // down.
        Array_2d<TF> lump_source;       // (4, ncol)
        Array_1d<TF> lump_frac_dn;      // (ncol)

        // The other sources net exchange weighs a path's two ends by: the surface's,
        // and the top boundary's, inc_dif/pi.
        Array_1d<TF> sfc_source;        // (ncol)
        Array_1d<TF> top_source;        // (ncol)

        // Photon counts, zeroed at the start of every trace. toa_net, sfc_net and
        // atmos are net exchange, see above; tod_dn and tod_up count the weight that
        // crosses the bottom of a lumped top cell. sfc_in counts the weight that
        // arrives at a surface of zero emissivity, which exchanges nothing.
        Array_1d<Count> toa_net, sfc_net, sfc_in, tod_dn, tod_up;   // (ncol)
        Array_2d<Count> atmos;                                      // (nz, ncol)

        static Scratch make(const Grid& grid);
    };


    // Trace one g-point.
    //
    // tau_gas and ssa_gas are the gas optical depth and its single-scattering albedo,
    // the second empty, or zero, unless the caller has folded something scattering
    // into the gas. The cloud triple may be empty, which means a clear sky.
    // lev_source is the Planck source at the layer edges, and sfc_source its surface
    // counterpart, both as Source_func_lw holds them: radiances, so the emission
    // carries the pi that Rte_lw::solver_2stream also applies. Within a cell the
    // source is linear in height between its two faces, as in rte-rrtmgp-cpp since
    // #86: the cell emits at the mean of the two, from a height drawn in proportion to
    // the source there. A constant source per layer would emit as much from an
    // optically thick cell's cold face as from its warm one.
    //
    // All of the (nlay, ncol) arrays are read in the caller's own vertical
    // orientation, given by top_at_1, and nlay may exceed nz: the layers from nz-1
    // upward are lumped into the top cell of the box, their emission included.
    //
    // inc_dif is a diffuse irradiance entering the top of the box. It is meant for a
    // grid that resolves the whole atmosphere, where the reference feeds in what a
    // plane-parallel solve above the box gives; with layers lumped into the top cell
    // that cell already emits downward, and passing both would count them twice.
    //
    // lump_dn and lump_up, (ncol) each and both empty or both given, are what the air
    // lumped into the top cell emits down out of its bottom and up out of its top
    // [W/m2]. A cell at one source cannot get both -- the air above is warm at the
    // bottom and cold at the top, so it sends far more down than up -- so with them the
    // cell emits each hemisphere from a source linear in height, fitted to what the air
    // sends out of the face it leaves through (Lumped_cell::make). Without them it is
    // the optical-depth-weighted source throughout. Only for a lumped box, nlay > nz.
    //
    // photons_per_pixel is per g-point: the trace shoots photons_per_pixel*nx*ny of
    // them, spread over the emitters rather than over the pixels. independent_column
    // switches off horizontal transport. seed picks the photon paths, as for the
    // shortwave tracer.
    void trace_rays(
            const Grid& grid,
            const bool top_at_1,
            const bool independent_column,
            const int photons_per_pixel,
            const int igpt,
            const Array_map_2d<const TF>& tau_gas,     // (nlay, ncol)
            const Array_map_2d<const TF>& ssa_gas,     // (nlay, ncol), may be empty
            const Array_map_2d<const TF>& tau_cld,     // (nlay, ncol), may be empty
            const Array_map_2d<const TF>& ssa_cld,     // (nlay, ncol), may be empty
            const Array_map_2d<const TF>& asy_cld,     // (nlay, ncol), may be empty
            const Array_map_2d<const TF>& lev_source,  // (nlay+1, ncol)
            const Array_map_1d<const TF>& sfc_source,  // (ncol)
            const Array_map_1d<const TF>& sfc_emis,    // (ncol)
            const TF inc_dif,
            const Array_map_1d<const TF>& lump_dn,     // (ncol), may be empty
            const Array_map_1d<const TF>& lump_up,     // (ncol), may be empty
            const Fluxes_lw& fluxes,
            const Scratch& scratch,
            const unsigned int seed = 0);

    // The same in two steps, for a caller that builds the scene a block of columns at
    // a time. bundle puts one block's optics and emission into the scratch: the
    // (nlay, ncol) and (ncol) inputs are then those of ncol_blk columns from column c0
    // of the box on, possibly in arrays wider than that; ncol_blk -1 is every column
    // of the box. trace_bundled then traces the g-point once every block is in;
    // sfc_emis is the whole box's there.
    void bundle(
            const Grid& grid,
            const bool top_at_1,
            const int nlay,
            const Array_map_2d<const TF>& tau_gas,
            const Array_map_2d<const TF>& ssa_gas,
            const Array_map_2d<const TF>& tau_cld,
            const Array_map_2d<const TF>& ssa_cld,
            const Array_map_2d<const TF>& asy_cld,
            const Array_map_2d<const TF>& lev_source,
            const Array_map_1d<const TF>& sfc_source,
            const Array_map_1d<const TF>& sfc_emis,
            const TF inc_dif,
            const Array_map_1d<const TF>& lump_dn,
            const Array_map_1d<const TF>& lump_up,
            const Scratch& scratch,
            const int c0 = 0,
            const int ncol_blk = -1);

    void trace_bundled(
            const Grid& grid,
            const bool top_at_1,
            const int nlay,
            const bool independent_column,
            const int photons_per_pixel,
            const int igpt,
            const Array_map_1d<const TF>& sfc_emis,    // (ncol)
            const Fluxes_lw& fluxes,
            const Scratch& scratch,
            const unsigned int seed = 0);

    // Add a plane-parallel solve of one g-point into the ray tracer's own fluxes.
    //
    // Where a g-point's gas is opaque on the scale of a grid cell, a photon cannot
    // cross one before it is absorbed, so horizontal transport has nothing to move and
    // the plane-parallel answer is the same answer -- reached without tracing anything
    // and without Monte Carlo noise. Reference: convert_1d_to_rt_output, which the
    // reference reaches through min_mfp_grid_ratio.
    //
    // flux_up and flux_dn are one g-point's profiles over the whole column, (nlay+1,
    // ncol), in the caller's own vertical orientation. With nlay > nz the layers from
    // nz-1 upward are the box's top cell, as they are for trace_rays, and that cell's
    // net flux runs to the top of the atmosphere.
    void add_plane_parallel(
            const Grid& grid,
            const bool top_at_1,
            const int nlay,
            const Array_map_2d<const TF>& flux_up,   // (nlay+1, ncol)
            const Array_map_2d<const TF>& flux_dn,   // (nlay+1, ncol)
            const Fluxes_lw& fluxes,
            const int c0 = 0,
            const int ncol_blk = -1);   // a block, as for bundle

    void init_python_bindings(py::module_& m);
}
