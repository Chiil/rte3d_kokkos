#pragma once

#include <limits>

#include "random.h"
#include "raytracer_bw.h"
#include "raytracer_common.h"
#include "types.h"


// The ray walks of the backward tracers, and the camera that starts them.
//
// Ported from raytracer_kernels_bw_lw.cu and raytracer_kernels_bw_sw.cu in
// rte-rrtmgp-cpp. The transport is the forward tracers' null-collision walk, and
// everything geometric comes from raytracer_common.h; what is here is where a ray
// starts and what it collects on its way.
//
// One thread follows every ray of one pixel in sequence and sums what they collect in
// a register, so nothing is written until the pixel is done.
namespace Rt_bw_kernels
{
    using namespace Rt_common;
    using Raytracer_bw::Camera;


    // The box as a walk sees it: the cells, the null-collision blocks over them, and
    // the optical properties of both. The same for the longwave and the shortwave.
    struct Geometry
    {
        Array_map_2d<const Optics_cell> optics;   // (nz, ncol)
        Array_map_3d<const TF> k_null;            // (kn_z, kn_y, kn_x) [1/m]

        // The horizontal spacing is uniform and lives in the x and y of these; the
        // vertical, which need not be, is the two axes below them.
        Vector<int> grid_cells;
        Vector<TF> grid_d_inv;
        Vector<TF> grid_size;
        Vector<int> kn_grid;
        Vector<TF> kn_grid_d;
        Vector<TF> kn_grid_d_inv;
        Z_axis z;
        Z_axis kn_z;

        KOKKOS_INLINE_FUNCTION
        int column(const int i, const int j) const { return i + j*grid_cells.x; }

        // The nudge that carries a ray past a cell face it has just landed on.
        KOKKOS_INLINE_FUNCTION
        TF s_min() const
        {
            return Kokkos::max(grid_size.z, Kokkos::max(grid_size.y, grid_size.x))*eps();
        }

        // A horizontal coordinate brought back into the periodic domain from any
        // distance outside it.
        KOKKOS_INLINE_FUNCTION
        static TF wrap(const TF s, const TF size)
        {
            const TF w = Kokkos::fmod(s, size);
            return w < TF(0.) ? w + size : w;
        }
    };


    // What the longwave walk adds to the geometry: the sources it collects.
    struct Scene_lw
    {
        Geometry g;
        Array_map_2d<const TF> lev_source;  // (nz+1, ncol) [W/m2/sr], see Scratch
        Array_map_2d<const TF> lump_source; // (4, ncol) [W/m2/sr], see Scratch
        int k_lin = 0;                      // cells below this one read lev_source
        Array_map_1d<const TF> sfc_source;  // (ncol) [W/m2/sr]
        Array_map_1d<const TF> sfc_emis;    // (ncol)
        TF inc_dif = TF(0.);                // [W/m2]
    };


    // What the shortwave walk adds to the geometry: the sun, the sky and the surface.
    struct Scene_sw
    {
        Geometry g;
        Array_map_1d<const TF> sfc_alb;     // (ncol)
        Array_map_1d<const int> sfc_type;   // (ncol) Rt_common::Surface_type

        Vector<TF> to_sun;                  // unit vector towards the sun
        TF sun_radiance = TF(0.);           // [W/m2/sr], over the solar disk
        TF sun_irradiance = TF(0.);         // [W/m2], normal to the beam
        TF sky_radiance = TF(0.);           // [W/m2/sr], isotropic, entering the top
        TF c_r = TF(0.);                    // [W/m2/sr], local_estimate's roulette
    };


    // The solar disk, half an angle of 0.266 degrees, as the reference has it. A ray
    // sees the sun when it points within the disk.
    KOKKOS_INLINE_FUNCTION constexpr TF sin2_half_angle_sun() { return TF(2.164466959431298e-05); }
    KOKKOS_INLINE_FUNCTION constexpr double sun_solid_angle() { return 6.799910294339209e-05; }   // 2*pi*(1 - cos)

    // Whether direction d points into the solar disk about s, both unit vectors. Tested
    // on the sine of the angle between them, |d x s|^2 < sin^2, rather than on its
    // cosine: in single precision the cosine of the half angle is 1 - 1.1e-5, within
    // some 180 roundings of one, and a dot product's own rounding shifts the edge of
    // the disk by a percent or so. The sine squared has the full relative precision.
    // Reference: sun_cone in rte-rrtmgp-cpp #86.
    KOKKOS_INLINE_FUNCTION
    bool in_sun_disk(const Vector<TF>& d, const Vector<TF>& s)
    {
        const Vector<TF> dxs = cross(d, s);
        return dot(d, s) > TF(0.) && dot(dxs, dxs) < sin2_half_angle_sun();
    }


    // Start a ray from pixel pix of the camera, at a random point within the pixel.
    //
    // A camera above the box looks at it from outside, and a ray that would meet the
    // top is moved down onto it along its own direction. One that never would -- it
    // looks up, or along the horizontal -- sees only space, and false says so.
    RTE3D_DEVICE_FUNCTION
    bool camera_ray(
            const Camera& cam, const Geometry& g, const int pix, const TF s_min,
            Rand::Rng& rng, Vector<TF>& position, Vector<TF>& direction)
    {
        const int ix = pix % cam.nx;
        const int iy = pix / cam.nx;
        const TF u = (ix + rng())/cam.nx;
        const TF v = (iy + rng())/cam.ny;

        const TF z_top = g.grid_size.z - s_min;

        if (cam.type == Raytracer_bw::Fisheye)
        {
            const TF zenith = u*TF(0.5)*cam.fov*TF(M_PI/180.);
            const TF azimuth = v*TF(2.*M_PI);
            const Vector<TF> d{Kokkos::cos(zenith),
                               Kokkos::sin(zenith)*Kokkos::cos(azimuth),
                               Kokkos::sin(zenith)*Kokkos::sin(azimuth)};

            direction = Vector<TF>{dot(cam.mx, d), dot(cam.my, d), dot(cam.mz, d)};
            position = cam.position;
        }
        else if (cam.type == Raytracer_bw::Rectangular)
        {
            direction = normalize((TF(2.)*u - TF(1.))*cam.cam_width
                                  + (TF(2.)*v - TF(1.))*cam.cam_height
                                  + cam.cam_depth);
            position = cam.position;
        }
        else
        {
            direction = Vector<TF>{cam.mx.x, cam.my.x, cam.mz.x};
            position = Vector<TF>{u*g.grid_size.x, v*g.grid_size.y, z_top};
        }

        direction.z = off_horizontal(direction.z);

        if (position.z >= z_top)
        {
            if (direction.z > TF(0.))
                return false;

            const TF ds = (position.z - z_top)/(-direction.z);
            position.x += ds*direction.x;
            position.y += ds*direction.y;
            position.z = z_top;
        }

        // A camera standing on the ground is lifted just off it.
        position.z = Kokkos::max(position.z, s_min);

        position.x = Geometry::wrap(position.x, g.grid_size.x);
        position.y = Geometry::wrap(position.y, g.grid_size.y);

        return true;
    }


    // Where a ray stands in the null-collision grid: its block, the block's vertical
    // faces, how far the ray may go before it leaves the block, and the block's
    // extinction.
    struct Block
    {
        int i = 0, j = 0, k = 0;
        TF z_lo = TF(0.), z_hi = TF(0.);
        TF d_max = TF(0.);
        TF k_null = TF(0.), k_null_inv = TF(0.);
    };

    // The distance along a ray to the block face ahead of it in one horizontal axis,
    // to_face away in that coordinate. A ray running parallel to the face never meets
    // it. That is spelled out rather than left to to_face/0: fast math does not promise
    // an infinity there, and on the face itself it is 0/0, a NaN that ends the walk.
    // Camera rays straight down and a sun straight up have such components, and in
    // single precision a ray lands exactly on a face often enough to matter.
    KOKKOS_INLINE_FUNCTION
    TF face_distance(const TF to_face, const TF direction)
    {
        return direction == TF(0.) ? std::numeric_limits<TF>::max()
                                   : Kokkos::abs(to_face/direction);
    }

    template<bool dz_constant>
    RTE3D_DEVICE_FUNCTION
    void enter_block(
            const Geometry& g, const Vector<TF>& position, const Vector<TF>& direction,
            Block& b)
    {
        b.i = coord_to_index(position.x, g.kn_grid_d_inv.x, g.kn_grid.x);
        b.j = coord_to_index(position.y, g.kn_grid_d_inv.y, g.kn_grid.y);
        b.k = g.kn_z.index<dz_constant>(position.z);
        b.z_lo = g.kn_z.face<dz_constant>(b.k);
        b.z_hi = g.kn_z.face<dz_constant>(b.k+1);

        const TF sx = face_distance(direction.x > 0
                ? (b.i+1)*g.kn_grid_d.x - position.x
                : b.i*g.kn_grid_d.x - position.x, direction.x);
        const TF sy = face_distance(direction.y > 0
                ? (b.j+1)*g.kn_grid_d.y - position.y
                : b.j*g.kn_grid_d.y - position.y, direction.y);
        const TF sz = Kokkos::abs((direction.z > 0
                ? b.z_hi - position.z
                : b.z_lo - position.z) / direction.z);

        b.d_max = Kokkos::min(sx, Kokkos::min(sy, sz));
        b.k_null = g.k_null(b.k, b.j, b.i);
        b.k_null_inv = TF(1.)/b.k_null;
    }


    // Carry a ray onto the face of its block and just past it, as the forward walks
    // do. The caller decides from the new height whether that was the surface, the
    // top of the box or a face inside it.
    RTE3D_DEVICE_FUNCTION
    void step_to_face(Vector<TF>& position, const Vector<TF>& direction,
                      const TF d_max, const TF s_min)
    {
        position.x += direction.x*(s_min + d_max);
        position.y += direction.y*(s_min + d_max);
        position.z += direction.z*(s_min + d_max);
    }


    // Across a block face inside the box: nudge past it and wrap around the sides. A
    // step ends on the face of the block it started in, so a ray leaves the domain by
    // at most one nudge and the wrap is one subtraction or one addition.
    RTE3D_DEVICE_FUNCTION
    void cross_face(const Geometry& g, Vector<TF>& position, const Vector<TF>& direction,
                    const TF s_min)
    {
        position.z += direction.z > 0 ? s_min : -s_min;
        position.x += direction.x > 0 ? s_min : -s_min;
        position.y += direction.y > 0 ? s_min : -s_min;

        if (position.x >= g.grid_size.x)
            position.x -= g.grid_size.x;
        else if (position.x < TF(0.))
            position.x += g.grid_size.x;

        if (position.y >= g.grid_size.y)
            position.y -= g.grid_size.y;
        else if (position.y < TF(0.))
            position.y += g.grid_size.y;
    }


    // Move a ray a distance dn into its block, staying inside it.
    RTE3D_DEVICE_FUNCTION
    void step_in_block(const Geometry& g, const Block& b, Vector<TF>& position,
                       const Vector<TF>& direction, const TF dn, const TF s_min)
    {
        const TF dx = direction.x*dn;
        const TF dy = direction.y*dn;
        const TF dz = direction.z*dn;

        position.x = dx > 0
                ? Kokkos::min(position.x + dx, (b.i+1)*g.kn_grid_d.x - s_min)
                : Kokkos::max(position.x + dx, b.i*g.kn_grid_d.x + s_min);
        position.y = dy > 0
                ? Kokkos::min(position.y + dy, (b.j+1)*g.kn_grid_d.y - s_min)
                : Kokkos::max(position.y + dy, b.j*g.kn_grid_d.y + s_min);
        position.z = dz > 0
                ? Kokkos::min(position.z + dz, b.z_hi - s_min)
                : Kokkos::max(position.z + dz, b.z_lo + s_min);
    }


    // Russian roulette on a weight below the threshold: it survives at full weight
    // with the probability it had, which keeps the estimate unbiased. Iwabuchi (2006).
    RTE3D_DEVICE_FUNCTION
    void roulette(TF& weight, Rand::Rng& rng)
    {
        if (weight < w_thres())
            weight = (rng() > weight) ? TF(0.) : TF(1.);
    }


    // The radiance one ray collects, walking backward from the camera until it leaves
    // the top of the box or its weight runs out.
    //
    // At every collision, null ones included, the ray collects the emission of the
    // cell it is in, weighted by the share of the block's extinction that absorbs --
    // the expected value of what an analog walk would score there -- and its weight
    // is reduced by the same share. At the surface it collects the surface emission
    // and is reflected with what the emissivity leaves. Out of the top it collects
    // the incoming diffuse radiance. Reference: ray_tracer_kernel_bw_lw.
    template<bool dz_constant>
    RTE3D_DEVICE_FUNCTION
    TF walk_lw(const Scene_lw& s, Vector<TF> position, Vector<TF> direction,
               const TF s_min, Rand::Rng& rng)
    {
        const Geometry& g = s.g;

        TF radiance = TF(0.);
        TF weight = TF(1.);
        TF tau = TF(0.);
        bool transition = false;
        Block b;

        for (int n_events=0; n_events<max_events(); ++n_events)
        {
            if (b.d_max == TF(0.))
                enter_block<dz_constant>(g, position, direction, b);

            // A ray that crossed a block face keeps the optical depth it had left.
            if (!transition)
                tau = sample_tau(rng());
            transition = false;

            const TF dn = Kokkos::max(eps(), tau*b.k_null_inv);

            if (dn >= b.d_max)
            {
                step_to_face(position, direction, b.d_max, s_min);

                if (position.z < eps())
                {
                    position.z = eps();
                    b.d_max = TF(0.);

                    const int i = coord_to_index(position.x, g.grid_d_inv.x, g.grid_cells.x);
                    const int j = coord_to_index(position.y, g.grid_d_inv.y, g.grid_cells.y);
                    const int ij = g.column(i, j);
                    const TF emis = s.sfc_emis(ij);

                    radiance += weight*emis*s.sfc_source(ij);

                    weight *= TF(1.) - emis;
                    roulette(weight, rng);
                    if (weight == TF(0.))
                        return radiance;

                    direction = cosine_direction(TF(1.), rng);
                }
                else if (position.z >= g.grid_size.z)
                {
                    return radiance + weight*s.inc_dif*TF(1./M_PI);
                }
                else
                {
                    cross_face(g, position, direction, s_min);
                    tau -= b.d_max*b.k_null;
                    b.d_max = TF(0.);
                    transition = true;
                }
            }
            else
            {
                step_in_block(g, b, position, direction, dn, s_min);

                const int i = coord_to_index(position.x, g.grid_d_inv.x, g.grid_cells.x);
                const int j = coord_to_index(position.y, g.grid_d_inv.y, g.grid_cells.y);
                const int k = g.z.index<dz_constant>(position.z);
                const int ij = g.column(i, j);

                // Clamped to [0, k_null], as in the forward walks.
                const Optics_cell optics = g.optics(k, ij);
                const TF k_sca_tot = optics.k_sca_gas + optics.k_sca_cld;
                const TF k_abs = Kokkos::min(b.k_null, Kokkos::max(TF(0.), optics.k_ext - k_sca_tot));
                const TF f_abs = k_abs*b.k_null_inv;

                // The source where the ray collides, linear in height within the cell.
                // A lumped top cell emits each hemisphere from its own, and a ray
                // travelling up sees what it emits down.
                TF b_lo, b_hi;
                Raytracer::face_sources(s.lev_source, s.lump_source, s.k_lin, k, ij,
                                        direction.z > TF(0.), b_lo, b_hi);
                const TF z_lo = g.z.face<dz_constant>(k);
                const TF z_hi = g.z.face<dz_constant>(k + 1);
                const TF f = Kokkos::min(TF(1.), Kokkos::max(TF(0.),
                        (position.z - z_lo)/(z_hi - z_lo)));
                const TF source = b_lo + f*(b_hi - b_lo);

                radiance += weight*f_abs*source;

                weight *= TF(1.) - f_abs;
                roulette(weight, rng);
                if (weight == TF(0.))
                    return radiance;

                // Null collision, or a scattering one. Written as in the forward walk:
                // of the extinction that did not absorb, the scattering part deflects.
                if (rng()*(b.k_null - k_abs) >= k_sca_tot)
                {
                    b.d_max -= dn;
                }
                else
                {
                    b.d_max = TF(0.);
                    direction = scatter_direction(
                            direction, sample_cos_scat(optics, k_sca_tot, rng), rng);
                }
            }
        }

        // A walk that would not end gives up what it has collected so far.
        return radiance;
    }


    // The summed radiance of n_rays rays from one pixel; the caller divides by all
    // the pixel's rays, which may be split over several calls.
    template<bool dz_constant>
    RTE3D_DEVICE_FUNCTION
    TF trace_pixel_lw(const Scene_lw& s, const Camera& cam, const int pix,
                      const int n_rays, Rand::Rng& rng)
    {
        const TF s_min = s.g.s_min();

        TF sum = TF(0.);
        for (int n=0; n<n_rays; ++n)
        {
            Vector<TF> position, direction;

            if (camera_ray(cam, s.g, pix, s_min, rng, position, direction))
                sum += walk_lw<dz_constant>(s, position, direction, s_min, rng);
            else
                sum += s.inc_dif*TF(1./M_PI);
        }

        return sum;
    }


    // The transmittance from position to the top of the box along direction, which
    // points upward. Ratio tracking (Novak et al. 2014): tentative collisions come at
    // the block's null-collision rate, and each multiplies the transmittance by the
    // share of that rate the cell does not extinguish. That is an unbiased estimate
    // without a collision ever ending the walk, so where the reference's
    // decomposition tracking returns 0 or 1, this returns the fraction in between.
    //
    // A transmittance below t_roulette goes through roulette: it survives at
    // t_roulette with the chance t/t_roulette, which keeps the estimate unbiased.
    // Most of a shortwave image's time is spent in these walks, and the threshold
    // trades their length against their noise: 1 makes it the reference's 0 or 1,
    // near 0 it walks on through a cloud collision after collision for a share it
    // barely changes. On the LES field's camera 0.3 gave the least variance times
    // time, 17 percent less than a threshold of 1e-3 that halved its odds, with 2
    // percent more variance per ray; 0.5 did as well, 1 and 0.1 worse.
    template<bool dz_constant>
    RTE3D_DEVICE_FUNCTION
    TF transmission(const Geometry& g, Vector<TF> position, const Vector<TF>& direction,
                    const TF s_min, Rand::Rng& rng)
    {
        constexpr TF t_roulette = TF(0.3);

        TF t = TF(1.);
        TF tau = TF(0.);
        bool transition = false;
        Block b;

        for (int n_events=0; n_events<max_events(); ++n_events)
        {
            if (b.d_max == TF(0.))
                enter_block<dz_constant>(g, position, direction, b);

            if (!transition)
                tau = sample_tau(rng());
            transition = false;

            const TF dn = Kokkos::max(eps(), tau*b.k_null_inv);

            if (dn >= b.d_max)
            {
                step_to_face(position, direction, b.d_max, s_min);

                if (position.z >= g.grid_size.z)
                    return t;

                cross_face(g, position, direction, s_min);
                tau -= b.d_max*b.k_null;
                b.d_max = TF(0.);
                transition = true;
            }
            else
            {
                step_in_block(g, b, position, direction, dn, s_min);

                const int i = coord_to_index(position.x, g.grid_d_inv.x, g.grid_cells.x);
                const int j = coord_to_index(position.y, g.grid_d_inv.y, g.grid_cells.y);
                const int k = g.z.index<dz_constant>(position.z);

                t *= Kokkos::max(TF(0.), TF(1.) - g.optics(k, g.column(i, j)).k_ext*b.k_null_inv);

                if (t < t_roulette)
                {
                    if (rng()*t_roulette >= t)
                        return TF(0.);
                    t = t_roulette;
                }

                b.d_max -= dn;
            }
        }

        return TF(0.);
    }


    // An upward direction at random, uniform over the hemisphere (cosine_direction
    // would draw it cosine-weighted). The sky's radiance is spread uniformly over it.
    RTE3D_DEVICE_FUNCTION
    Vector<TF> uniform_upward(Rand::Rng& rng)
    {
        const TF mu = off_horizontal(rng());
        const TF azimuth = TF(2.*M_PI)*rng();
        const TF sin_theta = Kokkos::sqrt(TF(1.) - mu*mu + eps());

        return Vector<TF>{sin_theta*Kokkos::sin(azimuth), sin_theta*Kokkos::cos(azimuth), mu};
    }


    // A local estimate towards the sun or the sky: c, what it could contribute -- the
    // ray's weight times the phase function or the surface's reflection, times the
    // source -- times the transmittance along direction.
    //
    // An estimate below c_r goes through roulette before its transmittance walk: it
    // survives at c_r with the chance c/c_r, which keeps it unbiased. Most estimates
    // could add almost nothing, back-scatter off a cloud's drops above all, whose
    // phase function is a thousandth of the forward peak, yet each paid for a walk
    // to the top of the box, and those walks were most of an image's time.
    template<bool dz_constant>
    RTE3D_DEVICE_FUNCTION
    TF local_estimate(const Geometry& g, const Vector<TF>& position, const Vector<TF>& direction,
                      const TF s_min, Rand::Rng& rng, TF c, const TF c_r)
    {
        if (!(c > TF(0.)))
            return TF(0.);

        if (c < c_r)
        {
            if (rng()*c_r >= c)
                return TF(0.);
            c = c_r;
        }

        return c*transmission<dz_constant>(g, position, direction, s_min, rng);
    }


    // The radiance one ray collects, walking backward from the camera.
    //
    // The sun is seen only through local estimates: at every scattering event and
    // every surface reflection, the ray asks how much sunlight that event would send
    // back along it -- the phase function or the surface's reflection towards the
    // sun, times the transmittance to it -- and the same for the sky, along one
    // direction drawn at random. The ray then carries on in a direction drawn from the
    // same law. What it meets on the way that is not an event -- the sun's disk, or
    // the sky out of the top -- it does not score, because the local estimates have
    // already counted it; except when it has had no event yet, for that is the
    // camera looking straight at it. Absorption is taken out of the weight, as in the
    // longwave walk. The estimates go through local_estimate's roulette, at s.c_r;
    // the camera looking into the sun's disk does not. Reference: ray_tracer_kernel_bw_sw.
    template<bool dz_constant>
    RTE3D_DEVICE_FUNCTION
    TF walk_sw(const Scene_sw& s, Vector<TF> position, Vector<TF> direction,
               const TF s_min, Rand::Rng& rng)
    {
        const Geometry& g = s.g;
        const bool sky = s.sky_radiance > TF(0.);
        const TF c_r = s.c_r;

        TF radiance = TF(0.);
        TF weight = TF(1.);
        TF tau = TF(0.);
        bool transition = false;
        bool scattered = false;
        Block b;

        // The camera itself looking into the sun.
        if (in_sun_disk(direction, s.to_sun))
            radiance += s.sun_radiance*transmission<dz_constant>(g, position, s.to_sun, s_min, rng);

        for (int n_events=0; n_events<max_events(); ++n_events)
        {
            if (b.d_max == TF(0.))
                enter_block<dz_constant>(g, position, direction, b);

            if (!transition)
                tau = sample_tau(rng());
            transition = false;

            const TF dn = Kokkos::max(eps(), tau*b.k_null_inv);

            if (dn >= b.d_max)
            {
                step_to_face(position, direction, b.d_max, s_min);

                if (position.z < eps())
                {
                    position.z = eps();
                    b.d_max = TF(0.);

                    const int i = coord_to_index(position.x, g.grid_d_inv.x, g.grid_cells.x);
                    const int j = coord_to_index(position.y, g.grid_d_inv.y, g.grid_cells.y);
                    const int ij = g.column(i, j);

                    const Surface_reflectance refl = surface_reflectance(
                            s.sfc_type(ij), s.sfc_alb(ij), Kokkos::max(-direction.z, TF(0.)));
                    const TF r_tot = refl.spec + refl.diff;

                    Vector<TF> mirrored = direction;
                    mirrored.z = -mirrored.z;

                    // The sun: the Lambertian part sends cos/pi of the beam towards
                    // the camera, the specular part all of it, but only when the
                    // mirrored ray lands in the solar disk.
                    TF p_sun = refl.diff*Kokkos::max(s.to_sun.z, TF(0.))*TF(1./M_PI)*s.sun_irradiance;
                    if (refl.spec > TF(0.) && in_sun_disk(mirrored, s.to_sun))
                        p_sun += refl.spec*s.sun_radiance;
                    radiance += local_estimate<dz_constant>(
                            g, position, s.to_sun, s_min, rng, weight*p_sun, c_r);

                    // The sky: the mirrored ray sees it directly, and the Lambertian
                    // part sees it along a cosine-weighted direction, which makes the
                    // estimate the albedo times the sky radiance times the
                    // transmittance along it.
                    if (sky)
                    {
                        radiance += local_estimate<dz_constant>(
                                g, position, mirrored, s_min, rng, weight*refl.spec*s.sky_radiance, c_r);
                        if (refl.diff > TF(0.))
                            radiance += local_estimate<dz_constant>(
                                    g, position, cosine_direction(TF(1.), rng), s_min, rng,
                                    weight*refl.diff*s.sky_radiance, c_r);
                    }

                    const bool specular = refl.spec > TF(0.) && rng()*r_tot < refl.spec;

                    weight *= r_tot;
                    roulette(weight, rng);
                    if (weight == TF(0.))
                        return radiance;

                    direction = specular ? mirrored : cosine_direction(TF(1.), rng);
                    scattered = true;
                }
                else if (position.z >= g.grid_size.z)
                {
                    return scattered ? radiance : radiance + weight*s.sky_radiance;
                }
                else
                {
                    cross_face(g, position, direction, s_min);
                    tau -= b.d_max*b.k_null;
                    b.d_max = TF(0.);
                    transition = true;
                }
            }
            else
            {
                step_in_block(g, b, position, direction, dn, s_min);

                const int i = coord_to_index(position.x, g.grid_d_inv.x, g.grid_cells.x);
                const int j = coord_to_index(position.y, g.grid_d_inv.y, g.grid_cells.y);
                const int k = g.z.index<dz_constant>(position.z);

                const Optics_cell optics = g.optics(k, g.column(i, j));
                const TF k_sca_tot = optics.k_sca_gas + optics.k_sca_cld;
                const TF k_abs = Kokkos::min(b.k_null, Kokkos::max(TF(0.), optics.k_ext - k_sca_tot));

                // As in the forward walk, k_abs/k_null rather than its complement,
                // so that a conservative cell leaves the weight exactly alone, and
                // k_abs clamped to [0, k_null].
                weight *= TF(1.) - k_abs*b.k_null_inv;
                roulette(weight, rng);
                if (weight == TF(0.))
                    return radiance;

                if (rng()*(b.k_null - k_abs) >= k_sca_tot)
                {
                    b.d_max -= dn;
                }
                else
                {
                    b.d_max = TF(0.);

                    const Scatterer sc = pick_scatterer(optics, k_sca_tot, rng);

                    radiance += local_estimate<dz_constant>(
                            g, position, s.to_sun, s_min, rng,
                            weight*phase(sc, dot(direction, s.to_sun))*s.sun_irradiance, c_r);

                    // The sky along a uniformly drawn upward direction: its radiance
                    // over a probability density of 1/(2*pi).
                    if (sky)
                    {
                        const Vector<TF> d = uniform_upward(rng);
                        radiance += local_estimate<dz_constant>(
                                g, position, d, s_min, rng,
                                weight*phase(sc, dot(direction, d))*TF(2.*M_PI)*s.sky_radiance, c_r);
                    }

                    direction = scatter_direction(direction, sample_cos_scat(sc, rng), rng);
                    scattered = true;
                }
            }
        }

        return radiance;
    }


    // The summed radiance of n_rays rays from one pixel; the caller divides by all
    // the pixel's rays, which may be split over several calls.
    template<bool dz_constant>
    RTE3D_DEVICE_FUNCTION
    TF trace_pixel_sw(const Scene_sw& s, const Camera& cam, const int pix,
                      const int n_rays, Rand::Rng& rng)
    {
        const TF s_min = s.g.s_min();

        TF sum = TF(0.);
        for (int n=0; n<n_rays; ++n)
        {
            Vector<TF> position, direction;

            if (camera_ray(cam, s.g, pix, s_min, rng, position, direction))
                sum += walk_sw<dz_constant>(s, position, direction, s_min, rng);
            else
                sum += s.sky_radiance
                        + (in_sun_disk(direction, s.to_sun) ? s.sun_radiance : TF(0.));
        }

        return sum;
    }
}
