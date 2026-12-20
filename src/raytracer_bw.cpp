#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "lumped_cell.h"
#include "raytracer.h"
#include "raytracer_bw.h"
#include "raytracer_bw_kernels.h"
#include "types.h"


namespace
{
    using Raytracer_bw::Camera;
    using Raytracer_bw::Grid;
    using Raytracer_bw::Optics_cell;
    using Raytracer_bw::Vector;
    using Raytracer::layer_of;
    using Rt_common::tau_abs;


    Vector<TF> cross(const Vector<TF>& a, const Vector<TF>& b)
    {
        return Vector<TF>{a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
    }

    Vector<TF> scaled(const Vector<TF>& v, const TF s)
    {
        return Vector<TF>{s*v.x, s*v.y, s*v.z};
    }

    Vector<TF> normalized(const Vector<TF>& v)
    {
        return scaled(v, TF(1.)/std::sqrt(v.x*v.x + v.y*v.y + v.z*v.z));
    }


    // The box as the walks see it, from the grid and the scratch.
    Rt_bw_kernels::Geometry make_geometry(const Grid& grid, const Raytracer_bw::Scratch& scratch)
    {
        Rt_bw_kernels::Geometry g;
        g.optics = Array_map_2d<const Optics_cell>(scratch.optics.data(), grid.nz, grid.ncol());
        g.k_null = Array_map_3d<const TF>(scratch.k_null.data(), grid.kn_z, grid.kn_y, grid.kn_x);

        g.grid_cells = grid.cells();
        g.grid_size = grid.size();
        g.kn_grid = grid.kn_cells();
        g.grid_d_inv = Vector<TF>{TF(1.)/grid.dx, TF(1.)/grid.dy};
        g.kn_grid_d = Vector<TF>{g.grid_size.x/grid.kn_x, g.grid_size.y/grid.kn_y};
        g.kn_grid_d_inv = Vector<TF>{TF(1.)/g.kn_grid_d.x, TF(1.)/g.kn_grid_d.y};
        g.z = grid.z_axis();
        g.kn_z = grid.kn_z_axis();

        return g;
    }


    // The Planck source a ray collects. See Raytracer_bw::Scratch for the layout.
    //
    // A cell emits k_abs*B per unit volume and solid angle, and the walk collects
    // k_abs/k_null of the source at each collision, so the source where it collides is
    // all it needs: the faces' sources, linear in height between them. The top cell,
    // when it stands in for every layer above the box, has face sources of its own:
    // all the optical-depth-weighted mean of the lumped layers' sources, which makes
    // its emission their summed emission, or with lump_dn and lump_up given a pair per
    // direction fitted to what those layers send out of the face it leaves through
    // (Lumped_cell::make), as Raytracer_lw's bundle_emission fits the same cell.
    void bundle_source(
            const Grid& grid, const bool top_at_1, const int nlay,
            const Array_map_2d<const TF>& tau_gas,
            const Array_map_2d<const TF>& ssa_gas,
            const Array_map_2d<const TF>& tau_cld,
            const Array_map_2d<const TF>& ssa_cld,
            const Array_map_2d<const TF>& lev_source,
            const Array_map_1d<const TF>& sfc_source,
            const Array_map_1d<const TF>& lump_dn,
            const Array_map_1d<const TF>& lump_up,
            const Array_2d<TF>& lev_box,
            const Array_2d<TF>& lump_source,
            const Array_1d<TF>& source_sfc,
            const int c0,
            const int ncol)
    {
        const int nz = grid.nz;
        const bool clouds = tau_cld.size() > 0;
        const bool cld_scatters = clouds && ssa_cld.size() > 0;

        Raytracer::bundle_lev_source(grid, top_at_1, nlay, lev_source, lev_box, c0, ncol);

        parallel_for_1d("rt_bw_lw_source_top", 0, ncol,
            KOKKOS_LAMBDA(const int icol)
            {
                const Lumped_cell::Lump l = Lumped_cell::make(
                        tau_gas, ssa_gas, tau_cld, ssa_cld, clouds, cld_scatters,
                        lev_source, lump_dn, lump_up, nz, nlay, top_at_1, icol);

                for (int i=0; i<4; ++i)
                    lump_source(i, c0 + icol) = l.b[i];
                source_sfc(c0 + icol) = sfc_source(icol);
            });
    }


    // The fewest work items an image is traced with, which is what a GPU needs to keep
    // busy: a small image splits each pixel's rays over several.
    constexpr int n_work_min = 65536;


    // How many work items each pixel's photons_per_pixel rays are split over. It
    // depends on the image size and the ray count alone, so an image is the same bits
    // on every run, and on every backend that rounds alike, for a given seed.
    int n_split(const int npix, const int photons_per_pixel)
    {
        const int n = (n_work_min + npix - 1)/npix;
        return std::max(1, std::min(n, photons_per_pixel));
    }


    // Add each pixel's mean radiance over photons_per_pixel rays to radiance, from
    // trace(pix, n_rays, rng), which sums n_rays rays of pixel pix.
    //
    // A large image takes one work item per pixel, summing in a register, so it needs
    // neither atomics nor scratch. A small one splits each pixel's rays over n_split
    // work items, the first photons_per_pixel % n_split taking one ray more, each into
    // a partial sum of its own; a second pass adds a pixel's partial sums in their
    // order, which keeps the image deterministic. Each work item draws its own random
    // stream, (gpt_offset + pix)*n_split + isub, which for a single item per pixel is
    // the pixel's stream as it was before the split existed.
    template<typename Trace>
    void trace_image(
            const std::string& name, const Camera& camera, const int photons_per_pixel,
            const Array_2d<TF>& radiance, const unsigned int gpt_offset,
            const unsigned int seed_xor, const Trace& trace)
    {
        const int nx = camera.nx;
        const int npix = camera.npix();
        const int nsplit = n_split(npix, photons_per_pixel);

        if (nsplit == 1)
        {
            Kokkos::parallel_for(name,
                Kokkos::RangePolicy<Default_exec>(0, npix),
                KOKKOS_LAMBDA(const int pix)
                {
                    Rand::Rng rng((gpt_offset + static_cast<unsigned int>(pix)) ^ seed_xor);
                    radiance(pix / nx, pix % nx) += trace(pix, photons_per_pixel, rng)/photons_per_pixel;
                });
            return;
        }

        const Array_2d<TF> partial(
                Kokkos::view_alloc(name + "_partial", Kokkos::WithoutInitializing), npix, nsplit);
        const int n_base = photons_per_pixel/nsplit;
        const int n_extra = photons_per_pixel%nsplit;

        Kokkos::parallel_for(name,
            Kokkos::RangePolicy<Default_exec>(0, npix*nsplit),
            KOKKOS_LAMBDA(const int i)
            {
                const int pix = i/nsplit;
                const int isub = i%nsplit;
                const unsigned int stream = (gpt_offset + static_cast<unsigned int>(pix))
                        *static_cast<unsigned int>(nsplit) + static_cast<unsigned int>(isub);
                Rand::Rng rng(stream ^ seed_xor);
                partial(pix, isub) = trace(pix, n_base + (isub < n_extra ? 1 : 0), rng);
            });

        Kokkos::parallel_for(name + "_sum",
            Kokkos::RangePolicy<Default_exec>(0, npix),
            KOKKOS_LAMBDA(const int pix)
            {
                TF sum = TF(0.);
                for (int isub=0; isub<nsplit; ++isub)
                    sum += partial(pix, isub);
                radiance(pix / nx, pix % nx) += sum/photons_per_pixel;
            });
    }


    template<bool dz_constant>
    void launch_lw(
            const Rt_bw_kernels::Scene_lw& scene, const Camera& camera,
            const int photons_per_pixel, const Array_2d<TF>& radiance,
            const unsigned int gpt_offset, const unsigned int seed_xor)
    {
        trace_image("rt_bw_lw_trace", camera, photons_per_pixel, radiance, gpt_offset, seed_xor,
            KOKKOS_LAMBDA(const int pix, const int n_rays, Rand::Rng& rng)
            {
                return Rt_bw_kernels::trace_pixel_lw<dz_constant>(scene, camera, pix, n_rays, rng);
            });
    }


    template<bool dz_constant>
    void launch_sw(
            const Rt_bw_kernels::Scene_sw& scene, const Camera& camera,
            const int photons_per_pixel, const Array_2d<TF>& radiance,
            const unsigned int gpt_offset, const unsigned int seed_xor)
    {
        trace_image("rt_bw_sw_trace", camera, photons_per_pixel, radiance, gpt_offset, seed_xor,
            KOKKOS_LAMBDA(const int pix, const int n_rays, Rand::Rng& rng)
            {
                return Rt_bw_kernels::trace_pixel_sw<dz_constant>(scene, camera, pix, n_rays, rng);
            });
    }


    void check_image(const Camera& camera, const Array_2d<TF>& radiance)
    {
        if (radiance.extent(0) != std::size_t(camera.ny)
                || radiance.extent(1) != std::size_t(camera.nx))
            throw std::invalid_argument("The radiance image is not (camera.ny, camera.nx)");
    }
}


Raytracer_bw::Camera Raytracer_bw::Camera::make(
        const int type, const int nx, const int ny,
        const Vector<TF>& position,
        const TF yaw_deg, const TF pitch_deg, const TF roll_deg,
        const TF fov)
{
    if (type < Fisheye || type > Top_of_atmosphere)
        throw std::invalid_argument("Unknown camera type " + std::to_string(type));
    if (nx <= 0 || ny <= 0)
        throw std::invalid_argument("A camera needs at least one pixel each way");
    if (type == Fisheye && !(fov > TF(0.) && fov <= TF(360.)))
        throw std::invalid_argument("A fisheye's field of view is in (0, 360] degrees");
    if (type == Rectangular && !(fov > TF(0.) && fov < TF(180.)))
        throw std::invalid_argument("A rectangular camera's field of view is in (0, 180) degrees");
    if (type != Top_of_atmosphere && position.z < TF(0.))
        throw std::invalid_argument("The camera is below the surface");

    Camera c;
    c.type = type;
    c.nx = nx;
    c.ny = ny;
    c.position = position;
    c.fov = fov;

    // Reference: Camera::setup_rotation_matrix.
    const TF d2r = TF(M_PI/180.);
    const TF cy = std::cos(yaw_deg*d2r), sy = std::sin(yaw_deg*d2r);
    const TF cp = std::cos(pitch_deg*d2r), sp = std::sin(pitch_deg*d2r);
    const TF cr = std::cos(roll_deg*d2r), sr = std::sin(roll_deg*d2r);

    c.mx = Vector<TF>{cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr};
    c.my = Vector<TF>{sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr};
    c.mz = Vector<TF>{-sp, cp*sr, cp*cr};

    // Reference: Camera::setup_normal_camera. The image plane is spanned by the
    // camera's up and right, one focal length out along the view axis, and the
    // narrower side is shrunk so that the pixels are square.
    if (type == Rectangular)
    {
        const Vector<TF> depth{c.mx.x, c.my.x, c.mz.x};
        const Vector<TF> height{c.mx.z, c.my.z, c.mz.z};

        c.cam_height = height;
        c.cam_width = scaled(normalized(cross(depth, height)), TF(-1.));
        c.cam_depth = scaled(depth, TF(1.)/std::tan(fov*d2r/TF(2.)));

        if (nx > ny)
            c.cam_height = scaled(c.cam_height, TF(ny)/TF(nx));
        else if (ny > nx)
            c.cam_width = scaled(c.cam_width, TF(nx)/TF(ny));
    }

    return c;
}


Raytracer_bw::Scratch Raytracer_bw::Scratch::make(const Grid& grid)
{
    const int ncol = grid.ncol();
    const auto no_init = Kokkos::WithoutInitializing;

    Scratch s;
    s.optics = Array_2d<Optics_cell>(Kokkos::view_alloc("rt_bw_optics", no_init), grid.nz, ncol);
    s.k_null = Array_3d<TF>(Kokkos::view_alloc("rt_bw_k_null", no_init),
                            grid.kn_z, grid.kn_y, grid.kn_x);
    s.lev_source = Array_2d<TF>(Kokkos::view_alloc("rt_bw_lev_source", no_init), grid.nz + 1, ncol);
    s.lump_source = Array_2d<TF>(Kokkos::view_alloc("rt_bw_lump_source", no_init), 4, ncol);
    s.sfc_source = Array_1d<TF>(Kokkos::view_alloc("rt_bw_sfc_source", no_init), ncol);

    return s;
}


void Raytracer_bw::bundle_lw(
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
        const int c0,
        const int ncol_blk)
{
    const int ncol = ncol_blk < 0 ? grid.ncol() : ncol_blk;

    if (lump_dn.size() > 0 && !(nlay > grid.nz))
        throw std::invalid_argument(
                "lump_dn and lump_up are for a lumped top cell, and nothing was lumped");

    Raytracer::bundle_optics(grid, top_at_1, nlay, tau_gas, ssa_gas,
                             tau_cld, ssa_cld, asy_cld, scratch.optics, c0, ncol);
    Raytracer::bundle_optics_tod(grid, top_at_1, nlay, tau_gas, ssa_gas,
                                 tau_cld, ssa_cld, asy_cld, scratch.optics, c0, ncol);

    bundle_source(grid, top_at_1, nlay, tau_gas, ssa_gas, tau_cld, ssa_cld,
                  lev_source, sfc_source, lump_dn, lump_up,
                  scratch.lev_source, scratch.lump_source, scratch.sfc_source, c0, ncol);
}


void Raytracer_bw::trace_bundled_lw(
        const Grid& grid,
        const int nlay,
        const Camera& camera,
        const int photons_per_pixel,
        const int igpt,
        const Array_map_1d<const TF>& sfc_emis,
        const TF inc_dif,
        const Array_2d<TF>& radiance,
        const Scratch& scratch,
        const unsigned int seed)
{
    check_image(camera, radiance);

    const auto optics = Array_map_2d<const Optics_cell>(
            scratch.optics.data(), grid.nz, grid.ncol());
    Raytracer::create_knull_grid(grid, optics, scratch.k_null, Raytracer::k_null_min_bw_lw());

    Rt_bw_kernels::Scene_lw scene;
    scene.g = make_geometry(grid, scratch);
    scene.lev_source = Array_map_2d<const TF>(scratch.lev_source.data(), grid.nz + 1, grid.ncol());
    scene.lump_source = Array_map_2d<const TF>(scratch.lump_source.data(), 4, grid.ncol());
    scene.k_lin = nlay > grid.nz ? grid.nz - 1 : grid.nz;
    scene.sfc_source = Array_map_1d<const TF>(scratch.sfc_source.data(), grid.ncol());
    scene.sfc_emis = sfc_emis;
    scene.inc_dif = inc_dif;

    // Every pixel of every g-point starts a stream of its own; the seed changes them
    // all at once.
    const unsigned int gpt_offset = static_cast<unsigned int>(igpt)*static_cast<unsigned int>(camera.npix());
    const unsigned int seed_xor = Rand::seed_offset(seed);

    if (grid.dz_constant)
        launch_lw<true>(scene, camera, photons_per_pixel, radiance, gpt_offset, seed_xor);
    else
        launch_lw<false>(scene, camera, photons_per_pixel, radiance, gpt_offset, seed_xor);
}


void Raytracer_bw::trace_rays_lw(
        const Grid& grid,
        const bool top_at_1,
        const Camera& camera,
        const int photons_per_pixel,
        const int igpt,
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
        const Array_2d<TF>& radiance,
        const Scratch& scratch,
        const unsigned int seed)
{
    const int nlay = static_cast<int>(tau_gas.extent(0));

    bundle_lw(grid, top_at_1, nlay, tau_gas, ssa_gas, tau_cld, ssa_cld, asy_cld,
              lev_source, sfc_source, lump_dn, lump_up, scratch);

    trace_bundled_lw(grid, nlay, camera, photons_per_pixel, igpt, sfc_emis,
                     inc_dif, radiance, scratch, seed);
}


void Raytracer_bw::trace_bundled_sw(
        const Grid& grid,
        const Camera& camera,
        const int photons_per_pixel,
        const int igpt,
        const Array_map_1d<const TF>& sfc_alb,
        const Array_map_1d<const int>& sfc_type,
        const TF mu0,
        const TF azi,
        const TF inc_dir,
        const TF inc_dif,
        const Array_2d<TF>& radiance,
        const Scratch& scratch,
        const unsigned int seed,
        const TF q_estimate)
{
    check_image(camera, radiance);

    if (!(mu0 > TF(0.) && mu0 <= TF(1.)))
        throw std::invalid_argument("The backward tracer needs the sun above the horizon");
    if (!(q_estimate >= TF(0.)))
        throw std::invalid_argument("q_estimate must not be negative");

    const auto optics = Array_map_2d<const Optics_cell>(
            scratch.optics.data(), grid.nz, grid.ncol());
    Raytracer::create_knull_grid(grid, optics, scratch.k_null, Raytracer::k_null_min());

    Rt_bw_kernels::Scene_sw scene;
    scene.g = make_geometry(grid, scratch);
    scene.sfc_alb = sfc_alb;
    scene.sfc_type = sfc_type;

    // Towards the sun: the forward tracer's direction of travel, reversed. The
    // azimuth is from north, clockwise. Reference: raytracer_sw.cu.
    const TF zenith = std::acos(mu0);
    scene.to_sun = Vector<TF>{
            TF(std::sin(zenith)*std::cos(TF(0.5*M_PI) - azi)),
            TF(std::sin(zenith)*std::sin(TF(0.5*M_PI) - azi)),
            mu0};

    scene.sun_irradiance = inc_dir/mu0;
    scene.sun_radiance = TF(scene.sun_irradiance/Rt_bw_kernels::sun_solid_angle());
    scene.sky_radiance = inc_dif*TF(1./M_PI);

    // The radiance of a white surface under the sun and the sky.
    scene.c_r = q_estimate*(scene.sun_irradiance*TF(1./M_PI) + scene.sky_radiance);

    const unsigned int gpt_offset = static_cast<unsigned int>(igpt)*static_cast<unsigned int>(camera.npix());
    const unsigned int seed_xor = Rand::seed_offset(seed);

    if (grid.dz_constant)
        launch_sw<true>(scene, camera, photons_per_pixel, radiance, gpt_offset, seed_xor);
    else
        launch_sw<false>(scene, camera, photons_per_pixel, radiance, gpt_offset, seed_xor);
}


void Raytracer_bw::trace_rays_sw(
        const Grid& grid,
        const bool top_at_1,
        const Camera& camera,
        const int photons_per_pixel,
        const int igpt,
        const Array_map_2d<const TF>& tau_gas,
        const Array_map_2d<const TF>& ssa_gas,
        const Array_map_2d<const TF>& tau_cld,
        const Array_map_2d<const TF>& ssa_cld,
        const Array_map_2d<const TF>& asy_cld,
        const Array_map_1d<const TF>& sfc_alb,
        const Array_map_1d<const int>& sfc_type,
        const TF mu0,
        const TF azi,
        const TF inc_dir,
        const TF inc_dif,
        const Array_2d<TF>& radiance,
        const Scratch& scratch,
        const unsigned int seed,
        const TF q_estimate)
{
    const int nlay = static_cast<int>(tau_gas.extent(0));

    Raytracer::bundle_optics(grid, top_at_1, nlay, tau_gas, ssa_gas,
                             tau_cld, ssa_cld, asy_cld, scratch.optics);
    Raytracer::bundle_optics_tod(grid, top_at_1, nlay, tau_gas, ssa_gas,
                                 tau_cld, ssa_cld, asy_cld, scratch.optics);

    trace_bundled_sw(grid, camera, photons_per_pixel, igpt, sfc_alb, sfc_type,
                     mu0, azi, inc_dir, inc_dif, radiance, scratch, seed, q_estimate);
}



// The colour-matching fits of Wyman, Sloan and Shirley (2013), JCGT 2(2), as the
// reference has them: piecewise Gaussians with a different width either side.
std::array<double, 3> Raytracer_bw::Xyz::cie(const double wv)
{
    const auto g = [wv](const double mu, const double s_lo, const double s_hi)
    {
        const double t = (wv - mu)*(wv < mu ? s_lo : s_hi);
        return std::exp(-0.5*t*t);
    };

    return {
            0.362*g(442.0, 0.0624, 0.0374) + 1.056*g(599.8, 0.0264, 0.0323)
                    - 0.065*g(501.1, 0.0490, 0.0382),
            0.821*g(568.8, 0.0213, 0.0247) + 0.286*g(530.9, 0.0613, 0.0322),
            1.217*g(437.0, 0.0845, 0.0278) + 0.681*g(459.0, 0.0385, 0.0725)};
}


double Raytracer_bw::Xyz::planck_sun(const double wv)
{
    constexpr double h = 6.62607015e-34;
    constexpr double c = 299792458.;
    constexpr double k_b = 1.380649e-23;
    constexpr double t_sun = 5778.;

    return 2.*h*c*c/std::pow(wv, 5)/std::expm1(h*c/(wv*k_b*t_sun));
}


// The integrals are midpoint sums: a hundred intervals for the smooth Planck and
// Rayleigh curves, as the reference takes, and steps of 0.1 nm under the narrower
// colour-matching functions.
double Raytracer_bw::Xyz::planck_sun_integral(const double wv1, const double wv2)
{
    constexpr int n = 100;
    const double dwv = (wv2 - wv1)/n;

    double sum = 0.;
    for (int i=0; i<n; ++i)
        sum += planck_sun((wv1 + (i + 0.5)*dwv)*1.e-9);

    return sum*dwv*1.e-9;
}


double Raytracer_bw::Xyz::rayleigh_mean(const double wv1, const double wv2)
{
    constexpr int n = 100;
    constexpr double n_s = 2.546899e19;   // molecules per cm3 at 288.15 K and 1013.25 hPa
    constexpr double king = 1.055;
    const double pi = 3.14159265358979323846;
    const double dwv = (wv2 - wv1)/n;

    double sum = 0.;
    for (int i=0; i<n; ++i)
    {
        const double wv = wv1 + (i + 0.5)*dwv;
        const double inv_um2 = 1./((wv*1.e-3)*(wv*1.e-3));
        const double n_r = 1. + 1.e-8*(8060.77 + 2481070./(132.274 - inv_um2)
                                       + 17456.3/(39.32957 - inv_um2));
        const double n2 = n_r*n_r;
        const double wv_cm = wv*1.e-7;

        sum += 24.*pi*pi*pi*(n2 - 1.)*(n2 - 1.)
               /(wv_cm*wv_cm*wv_cm*wv_cm*n_s*n_s*(n2 + 2.)*(n2 + 2.))*king;
    }

    return sum/n;
}


std::array<double, 3> Raytracer_bw::Xyz::irradiance(const double wv1, const double wv2)
{
    constexpr double dwv_max = 0.1;
    const int n = std::max(1, static_cast<int>(std::ceil((wv2 - wv1)/dwv_max)));
    const double dwv = (wv2 - wv1)/n;

    std::array<double, 3> sum = {0., 0., 0.};
    for (int i=0; i<n; ++i)
    {
        const double wv = wv1 + (i + 0.5)*dwv;
        const auto xyz = cie(wv);
        const double b = planck_sun(wv*1.e-9);
        for (int j=0; j<3; ++j)
            sum[j] += xyz[j]*b;
    }

    for (int j=0; j<3; ++j)
        sum[j] *= dwv*1.e-9;

    return sum;
}


std::vector<Raytracer_bw::Xyz::Interval> Raytracer_bw::Xyz::intervals(
        const Array_2d_h<const TF>& band_lims_wavenum,
        const int n_sub,
        const double min_share)
{
    if (n_sub < 1)
        throw std::invalid_argument("n_sub must be at least 1");
    if (band_lims_wavenum.extent(1) != 2)
        throw std::invalid_argument("band_lims_wavenum must be (nbnd, 2)");

    const int nbnd = static_cast<int>(band_lims_wavenum.extent(0));

    const auto band_wv = [&](const int ibnd)
    {
        const double a = 1.e7/band_lims_wavenum(ibnd, 0);
        const double b = 1.e7/band_lims_wavenum(ibnd, 1);
        return std::array<double, 2>{std::min(a, b), std::max(a, b)};
    };

    const auto colour = [](const double wv1, const double wv2)
    {
        const auto xyz = irradiance(wv1, wv2);
        return xyz[0] + xyz[1] + xyz[2];
    };

    std::vector<double> band_colour(nbnd);
    double total = 0.;
    for (int ibnd=0; ibnd<nbnd; ++ibnd)
    {
        const auto wv = band_wv(ibnd);
        band_colour[ibnd] = colour(wv[0], wv[1]);
        total += band_colour[ibnd];
    }

    std::vector<Interval> out;
    for (int ibnd=0; ibnd<nbnd; ++ibnd)
    {
        if (band_colour[ibnd] < min_share*total)
            continue;

        const auto wv = band_wv(ibnd);
        const double dwv = (wv[1] - wv[0])/n_sub;
        const double planck_band = planck_sun_integral(wv[0], wv[1]);

        for (int isub=0; isub<n_sub; ++isub)
        {
            const double wv1 = wv[0] + isub*dwv;
            const double wv2 = wv[0] + (isub + 1)*dwv;

            out.push_back({
                    ibnd, wv1, wv2,
                    planck_sun_integral(wv1, wv2)/planck_band,
                    n_sub == 1 ? 0. : rayleigh_mean(wv1, wv2),
                    irradiance(wv1, wv2)});
        }
    }

    return out;
}
