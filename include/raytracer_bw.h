#pragma once

#include <array>
#include <vector>

#include "raytracer.h"
#include "types.h"


// The backward Monte Carlo ray tracers: a camera looking into the ray-tracing box.
//
// The forward tracers of raytracer.h and raytracer_lw.h follow photons from where they
// are emitted to where they are absorbed, and score fluxes. These run the other way:
// a ray leaves a camera pixel, walks backward through the same scene, and collects
// what the scene sends along it -- emission for the longwave, the sun and the sky for
// the shortwave. What comes out is a radiance image per g-point. The Kokkos
// counterpart of raytracer_bw_lw.cu and raytracer_bw_sw.cu in rte-rrtmgp-cpp.
//
// The scene is the forward tracers' own: the same Grid, the same Optics_cell per cell
// from Raytracer::bundle_optics, and the same null-collision grid. So is the
// treatment of the air above the box, which stays lumped into its top cell; the
// reference instead walks a one-dimensional background profile above the box. A
// camera above the box sees the top of the box as the top of the atmosphere.
//
// One thread follows all rays of one pixel and sums them in a register, so the image
// needs no atomics and is the same bits on every run for a given seed. An image of
// fewer than 65536 pixels splits each pixel's rays over several threads instead, so
// that a GPU has enough of them, and adds their sums in a fixed order.
namespace Raytracer_bw
{
    using Raytracer::Grid;
    using Raytracer::Optics_cell;
    using Raytracer::Vector;


    // The shortwave tracer's roulette on its local estimates, as a share of the
    // radiance of a white surface under the sun and the sky: an estimate of the sun
    // or the sky that could contribute less goes through roulette before its
    // transmittance walk (see Rt_bw_kernels::local_estimate). On the LES field's
    // camera a half gave the least variance times time, 40 percent less than without
    // the roulette, with 30 percent more variance per ray; 0.3 to 1 did nearly as
    // well. 0 turns it off, which makes an image of clear air over a floor exact.
    KOKKOS_INLINE_FUNCTION constexpr TF q_estimate_default() { return TF(0.5); }


    // How a camera turns a pixel into a ray. Reference: Camera in raytracer_camera.h.
    enum Camera_type : int
    {
        // An all-sky lens at position: the pixel's x is the angle off the view axis,
        // out to fov/2, and its y the azimuth about it, over the full circle.
        Fisheye = 0,

        // A pinhole camera at position with a field of view fov across its wider
        // side, after Villefranque et al. 2019.
        Rectangular = 1,

        // Parallel rays from the top of the box, one pixel per patch of the domain,
        // all along the view axis: the radiance a satellite sees leaving the top.
        Top_of_atmosphere = 2
    };


    // A camera. Plain values only, so a launch captures it by copy.
    //
    // The orientation is a yaw, pitch and roll in degrees, which turn the view axis
    // from +x: yaw about the vertical, pitch down from the horizontal, roll about the
    // view axis. A pitch of 90 looks straight down, -90 straight up. mx, my and mz
    // are the rows of the rotation matrix, as in the reference.
    struct Camera
    {
        int type = Top_of_atmosphere;
        int nx = 0, ny = 0;          // pixels; the image is (ny, nx)

        Vector<TF> position{TF(0.), TF(0.), TF(0.)};   // [m], from the box's origin
        Vector<TF> mx{TF(1.), TF(0.), TF(0.)};
        Vector<TF> my{TF(0.), TF(1.), TF(0.)};
        Vector<TF> mz{TF(0.), TF(0.), TF(1.)};
        TF fov = TF(0.);             // [degrees]

        // The rectangular camera's image plane: the view axis scaled by the focal
        // length, and the half-width and half-height vectors of the plane.
        Vector<TF> cam_depth{TF(0.), TF(0.), TF(0.)};
        Vector<TF> cam_width{TF(0.), TF(0.), TF(0.)};
        Vector<TF> cam_height{TF(0.), TF(0.), TF(0.)};

        static Camera make(
                const int type, const int nx, const int ny,
                const Vector<TF>& position,
                const TF yaw, const TF pitch, const TF roll,
                const TF fov);

        int npix() const { return nx*ny; }
    };


    // Everything a trace reuses from one g-point to the next. Built once before the
    // g-point loop, as the forward tracers' Scratch is.
    struct Scratch
    {
        Array_2d<Optics_cell> optics;   // (nz, ncol)
        Array_3d<TF> k_null;            // (kn_z, kn_y, kn_x)

        // The longwave Planck source a ray collects [W/m2/sr]: at the cell faces from
        // the surface up, linear in height between them within a cell (see
        // Raytracer::bundle_lev_source).
        Array_2d<TF> lev_source;        // (nz+1, ncol)

        // A lumped top cell has face sources of its own, a pair per direction, between
        // which what it emits that way is linear in height as well: rows 0 and 1 the
        // downward emission's bottom and top, which a ray travelling up sees, rows 2
        // and 3 the upward's. With lump_dn and lump_up given, each pair is fitted to what
        // the air lumped sends out of the face that direction leaves through
        // (Lumped_cell::make); else all four are that air's optical-depth-weighted mean
        // source. Not read when nothing was lumped.
        Array_2d<TF> lump_source;       // (4, ncol)
        Array_1d<TF> sfc_source;        // (ncol) [W/m2/sr]

        static Scratch make(const Grid& grid);
    };


    // Trace one longwave g-point into a radiance image.
    //
    // The inputs are those of Raytracer_lw::trace_rays, read the same way: (nlay,
    // ncol) in the caller's vertical orientation, layers from nz-1 upward lumped into
    // the top cell, lev_source (nlay+1, ncol) and sfc_source radiances. A ray collects
    // the source linear in height within a cell, as the forward tracer emits it. inc_dif is an isotropic
    // irradiance entering the top of the box, seen as inc_dif/pi by a ray leaving it.
    //
    // lump_dn and lump_up, both empty or both given, are what the air lumped into the
    // top cell emits out of its bottom and out of its top [W/m2]. Given, the cell
    // shows a ray looking up into it the source that gets lump_dn out of a
    // homogeneous slab, and a ray looking down the one that gets lump_up out; without
    // them it shows the optical-depth-weighted source either way.
    //
    // photons_per_pixel rays are followed per pixel. The image is (camera.ny,
    // camera.nx) in W/m2/sr, and the g-point's radiance is added into it.
    void trace_rays_lw(
            const Grid& grid,
            const bool top_at_1,
            const Camera& camera,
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
            const Array_2d<TF>& radiance,              // (camera.ny, camera.nx)
            const Scratch& scratch,
            const unsigned int seed = 0);

    // The same in two steps, for a caller that builds the scene a block of columns at
    // a time: bundle_lw for every block, as Raytracer_lw::bundle takes it, then
    // trace_bundled_lw for the g-point. sfc_emis is the whole box's there, and nlay
    // says whether the top cell was lumped.
    void bundle_lw(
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
            const Array_map_1d<const TF>& lump_dn,
            const Array_map_1d<const TF>& lump_up,
            const Scratch& scratch,
            const int c0 = 0,
            const int ncol_blk = -1);

    void trace_bundled_lw(
            const Grid& grid,
            const int nlay,
            const Camera& camera,
            const int photons_per_pixel,
            const int igpt,
            const Array_map_1d<const TF>& sfc_emis,    // (ncol)
            const TF inc_dif,
            const Array_2d<TF>& radiance,
            const Scratch& scratch,
            const unsigned int seed = 0);

    // Trace one shortwave g-point into a radiance image.
    //
    // The inputs are those of Raytracer::trace_rays, read the same way: mu0 and azi
    // the sun's cosine zenith and its azimuth from north, clockwise, in radians;
    // inc_dir the direct irradiance on a horizontal plane at the top, already
    // multiplied by mu0, and inc_dif the diffuse one, taken as isotropic. sfc_type is
    // per column, as for the forward tracer.
    //
    // The sun is a disk 0.266 degrees across, as in the reference: a camera looking
    // at it sees its radiance, the direct irradiance over the disk's solid angle, so
    // the sun in an image is as bright as it is small. The image is (camera.ny,
    // camera.nx) in W/m2/sr, and the g-point's radiance is added into it. q_estimate
    // is the roulette on the local estimates, see q_estimate_default.
    void trace_rays_sw(
            const Grid& grid,
            const bool top_at_1,
            const Camera& camera,
            const int photons_per_pixel,
            const int igpt,
            const Array_map_2d<const TF>& tau_gas,   // (nlay, ncol)
            const Array_map_2d<const TF>& ssa_gas,   // (nlay, ncol)
            const Array_map_2d<const TF>& tau_cld,   // (nlay, ncol), may be empty
            const Array_map_2d<const TF>& ssa_cld,   // (nlay, ncol), may be empty
            const Array_map_2d<const TF>& asy_cld,   // (nlay, ncol), may be empty
            const Array_map_1d<const TF>& sfc_alb,   // (ncol)
            const Array_map_1d<const int>& sfc_type, // (ncol)
            const TF mu0,
            const TF azi,
            const TF inc_dir,
            const TF inc_dif,
            const Array_2d<TF>& radiance,            // (camera.ny, camera.nx)
            const Scratch& scratch,
            const unsigned int seed = 0,
            const TF q_estimate = q_estimate_default());

    // The same in two steps: Raytracer::bundle_optics and bundle_optics_tod into
    // scratch.optics for every block of columns, then trace_bundled_sw.
    void trace_bundled_sw(
            const Grid& grid,
            const Camera& camera,
            const int photons_per_pixel,
            const int igpt,
            const Array_map_1d<const TF>& sfc_alb,   // (ncol)
            const Array_map_1d<const int>& sfc_type, // (ncol)
            const TF mu0,
            const TF azi,
            const TF inc_dir,
            const TF inc_dif,
            const Array_2d<TF>& radiance,
            const Scratch& scratch,
            const unsigned int seed = 0,
            const TF q_estimate = q_estimate_default());

    // True colour, after solve_gpu_xyz in rte-rrtmgp-cpp: the shortwave image weighted
    // by the CIE 1931 colour-matching functions, in the fits of Wyman et al. (2013).
    // RRTMGP's bands are broad, so each band that carries colour is split into
    // equally wide wavelength intervals, each traced with its own Rayleigh
    // cross-section and given its share of the band's sunlight by a 5778 K black body.
    // Host-side, in double precision; wavelengths in nm.
    namespace Xyz
    {
        // The three colour-matching functions at one wavelength.
        std::array<double, 3> cie(const double wv);

        // The black-body spectral radiance at 5778 K [W/m2/sr/m], at wv in metres.
        double planck_sun(const double wv);

        // planck_sun integrated over [wv1, wv2] nm [W/m2/sr].
        double planck_sun_integral(const double wv1, const double wv2);

        // The Rayleigh cross-section of air averaged over [wv1, wv2] nm [cm2]
        // (Bodhaine et al. 1999, with the reference's factor 1.055 for the King factor).
        double rayleigh_mean(const double wv1, const double wv2);

        // The colour-matching functions times planck_sun, integrated over [wv1, wv2].
        std::array<double, 3> irradiance(const double wv1, const double wv2);

        // One wavelength interval to trace: of band ibnd, between wv1 and wv2 nm.
        // planck_share is its part of the band's 5778 K emission, rayleigh its mean
        // cross-section (0 with one interval per band: RRTMGP's own Rayleigh is kept),
        // and xyz what its radiance adds to X, Y and Z.
        struct Interval
        {
            int ibnd;
            double wv1, wv2;
            double planck_share;
            double rayleigh;
            std::array<double, 3> xyz;
        };

        // The intervals of the bands that carry at least min_share of the colour of
        // the whole spectrum, n_sub to a band. band_lims_wavenum is (nbnd, 2) in cm-1.
        // In the shipped files that is the three bands from 345 to 778 nm, which the
        // reference picks by number.
        std::vector<Interval> intervals(
                const Array_2d_h<const TF>& band_lims_wavenum,
                const int n_sub,
                const double min_share = 1.e-3);
    }

    void init_python_bindings(py::module_& m);
}
