#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>

#include "exp_int.h"
#include "raytracer.h"
#include "raytracer_lw.h"
#include "raytracer_lw_kernels.h"
#include "types.h"


namespace
{
    using Raytracer_lw::Grid;
    using Raytracer_lw::Optics_cell;
    using Raytracer_lw::Vector;
    using Raytracer::from_count;
    using Raytracer::layer_of;
    using Raytracer::mean_source;
    using Rt_common::tau_abs;


    // The emitted power of every source, in the slot order the walk expects: row 0 the
    // surface, rows 1 to nz the cells of the box from the bottom up, row nz+1 the top
    // boundary. Reference: get_emitted_power.
    //
    // A cell radiates 4*pi*tau_abs*B, with B the mean of the sources at its two faces,
    // the source being linear in height between them; the surface radiates pi*emis*B into the
    // hemisphere above it, the same pi that Rte_lw::solver_2stream applies to the same
    // sfc_source. Everything here is per unit area, so no cell thickness appears: the
    // optical depth already carries it.
    //
    // Read off tau and ssa rather than off the bundled Optics_cell, because the top
    // cell needs the layers it lumped one at a time -- see below -- and the two would
    // otherwise be computed two different ways.
    void bundle_emission(
            const Grid& grid, const bool top_at_1, const int nlay,
            const Array_map_2d<const TF>& tau_gas,
            const Array_map_2d<const TF>& ssa_gas,
            const Array_map_2d<const TF>& tau_cld,
            const Array_map_2d<const TF>& ssa_cld,
            const Array_map_2d<const TF>& lev_source,
            const Array_map_1d<const TF>& sfc_source,
            const Array_map_1d<const TF>& sfc_emis,
            const TF inc_dif,
            const Array_map_1d<const TF>& lump_dn,
            const Array_map_1d<const TF>& lump_up,
            const Array_2d<TF>& emission,
            const Array_1d<TF>& lump_frac_dn,
            const Array_2d<TF>& lump_source,
            const Array_1d<TF>& sfc_source_box,
            const Array_1d<TF>& top_source,
            const int c0,
            const int ncol)
    {
        const int nz = grid.nz;
        const bool clouds = tau_cld.size() > 0;
        const bool cld_scatters = clouds && ssa_cld.size() > 0;

        parallel_for_1d("rt_lw_emission_boundaries", 0, ncol,
            KOKKOS_LAMBDA(const int icol)
            {
                emission(0, c0 + icol) = TF(M_PI)*sfc_emis(icol)*sfc_source(icol);
                emission(nz + 1, c0 + icol) = inc_dif;
                sfc_source_box(c0 + icol) = sfc_source(icol);
                top_source(c0 + icol) = inc_dif/TF(M_PI);
            });

        // Every cell but the top one, whose lumped layers need a loop of their own.
        parallel_for_2d("rt_lw_emission", {0, 0}, {nz - 1, ncol},
            KOKKOS_LAMBDA(const int k, const int icol)
            {
                const int ilay = layer_of(k, nlay, top_at_1);
                emission(k + 1, c0 + icol) = TF(4.*M_PI)
                        *tau_abs(tau_gas, ssa_gas, tau_cld, ssa_cld, clouds, cld_scatters, ilay, icol)
                        *mean_source(lev_source, ilay, icol);
            });

        // The top cell stands in for every layer above the box, so its emission is the
        // sum of theirs. Not the lumped absorption times one Planck source: the
        // temperature varies over the layers that were lumped, and it is the product
        // that is summed, not the factors.
        //
        // That sum is right for the total but not for where it goes. The lumped cell
        // is homogeneous, so it sends as much down as up, where the air it stands in
        // for sends down what its warm bottom emits and up what its cold top emits.
        // Given what that air emits out of each face, lump_dn and lump_up, the cell
        // radiates each hemisphere at the source that gets that flux out: a
        // homogeneous slab of absorption optical depth tau emitting 2*pi*tau*B into a
        // hemisphere lets pi*B*(1 - 2*E3(tau)) of it out of the face on that side, so
        // it has to emit 2*tau/(1 - 2*E3(tau)) times the flux. reset_photon picks the
        // hemisphere by lump_frac_dn.
        const int ktod = nz - 1;
        const bool split = lump_dn.size() > 0;

        parallel_for_1d("rt_lw_emission_tod", 0, ncol,
            KOKKOS_LAMBDA(const int icol)
            {
                TF tau_sum = TF(0.);
                TF power = TF(0.);
                for (int k=ktod; k<nlay; ++k)
                {
                    const int ilay = layer_of(k, nlay, top_at_1);
                    const TF t = tau_abs(tau_gas, ssa_gas, tau_cld, ssa_cld, clouds, cld_scatters, ilay, icol);
                    tau_sum += t;
                    power += t*mean_source(lev_source, ilay, icol);
                }

                // The source of each hemisphere, for net exchange: the mean, or with a
                // split the one that gets each flux out, pi*B*(1 - 2*E3(tau)).
                const TF b_mean = tau_sum > TF(0.)
                        ? power/tau_sum
                        : mean_source(lev_source, layer_of(ktod, nlay, top_at_1), icol);
                lump_source(0, c0 + icol) = b_mean;
                lump_source(1, c0 + icol) = b_mean;

                if (!split)
                {
                    emission(ktod + 1, c0 + icol) = TF(4.*M_PI)*power;
                    return;
                }

                // Tends to one as the slab thins, where 1 - 2*E3 tends to 2*tau.
                const TF esc = Exp_int::one_minus_2_exp_int_3(tau_sum);
                const TF gain = esc > TF(0.) ? TF(2.)*tau_sum/esc : TF(1.);

                const TF p_dn = gain*lump_dn(icol);
                const TF p_up = gain*lump_up(icol);
                const TF p = p_dn + p_up;

                emission(ktod + 1, c0 + icol) = p;
                lump_frac_dn(c0 + icol) = p > TF(0.) ? p_dn/p : TF(0.5);

                if (esc > TF(0.))
                {
                    lump_source(0, c0 + icol) = lump_dn(icol)/(TF(M_PI)*esc);
                    lump_source(1, c0 + icol) = lump_up(icol)/(TF(M_PI)*esc);
                }
            });
    }


    // One launch of the photon walk. Templated on the transport mode and on the
    // vertical spacing so that neither test is taken per step; in an anonymous
    // namespace, so the closure types cannot collide with another translation unit's.
    template<bool independent_column, bool dz_constant>
    void launch_photons(
            const Rt_lw_kernels::Scene& scene, const int nthread,
            const int photons_per_thread, const int photons_extra,
            const unsigned int gpt_offset, const unsigned int seed_xor, const double du)
    {
        Kokkos::parallel_for("rt_lw_trace_photons",
            Kokkos::RangePolicy<Default_exec>(0, nthread),
            KOKKOS_LAMBDA(const int n)
            {
                // The photons left over after an even split go to the first threads,
                // one each, so that the total is exactly what the caller asked for.
                const int nshoot = photons_per_thread + (n < photons_extra ? 1 : 0);
                const unsigned int start = static_cast<unsigned int>(n)*photons_per_thread
                        + static_cast<unsigned int>(n < photons_extra ? n : photons_extra);

                // The thread's slice of the emitted power: photons are stratified
                // over the launch, one to each 1/photons_total of it, and the threads
                // partition that exactly because start and nshoot do.
                Rt_lw_kernels::trace_photons<independent_column, dz_constant>(
                        scene, nshoot, (gpt_offset + start) ^ seed_xor, start*du, du);
            });
    }


    // Photon counts to fluxes. Every photon carries the same power, the total emitted
    // power over the photon count, and that total is the last element of the
    // cumulative distribution -- so it is read here on the device rather than copied
    // to the host to scale a launch parameter. The net flux is per unit height, so it
    // is divided by the cell depth as well.
    //
    // The surface's and the top's fluxes come out of their net exchange. The top is
    // black at inc_dif/pi, so it sends inc_dif down and gets back that plus its net
    // exchange. The surface's net exchange is emis*(sfc_dn - pi*B), so sfc_dn is pi*B
    // plus the net over the emissivity, and sfc_up is the emission plus what the
    // surface reflects of sfc_dn. A surface of zero emissivity exchanges nothing; there
    // sfc_dn is the weight that arrived.
    void count_to_flux(
            const Grid& grid, const double photons_total, const bool lumped,
            const Array_map_1d<const TF>& sfc_emis,
            const Raytracer_lw::Scratch& s, const Raytracer_lw::Fluxes_lw& f)
    {
        const int ncol = grid.ncol();
        const auto z_lev = grid.z_lev_d;

        const auto cdf = s.cdf;
        const int nslot = static_cast<int>(cdf.extent(0));

        const auto toa_net = s.toa_net, sfc_net = s.sfc_net, sfc_in = s.sfc_in;
        const auto tod_dn = s.tod_dn, tod_up = s.tod_up;
        const auto sfc_source = s.sfc_source, top_source = s.top_source;
        const auto atmos = s.atmos;

        const auto f_toa_dn = f.toa_dn, f_toa_up = f.toa_up;
        const auto f_tod_dn = f.tod_dn, f_tod_up = f.tod_up;
        const auto f_sfc_dn = f.sfc_dn, f_sfc_up = f.sfc_up;
        const auto f_net = f.flux_net;

        parallel_for_1d("rt_lw_count_to_flux_2d", 0, ncol,
            KOKKOS_LAMBDA(const int icol)
            {
                const TF per_photon = TF(cdf(nslot - 1)/photons_total);

                const TF toa_dn = TF(M_PI)*top_source(icol);
                const TF toa_up = toa_dn + from_count(toa_net(icol))*per_photon;

                const TF emis = sfc_emis(icol);
                const TF b_sfc = TF(M_PI)*sfc_source(icol);
                const TF sfc_dn = emis > TF(0.)
                        ? b_sfc + from_count(sfc_net(icol))*per_photon/emis
                        : from_count(sfc_in(icol))*per_photon;

                f_toa_dn(icol) += toa_dn;
                f_toa_up(icol) += toa_up;
                f_tod_dn(icol) += lumped ? from_count(tod_dn(icol))*per_photon : toa_dn;
                f_tod_up(icol) += lumped ? from_count(tod_up(icol))*per_photon : toa_up;
                f_sfc_dn(icol) += sfc_dn;
                f_sfc_up(icol) += emis*b_sfc + (TF(1.) - emis)*sfc_dn;
            });

        parallel_for_2d("rt_lw_count_to_flux_3d", {0, 0}, {grid.nz, ncol},
            KOKKOS_LAMBDA(const int k, const int icol)
            {
                const TF per_volume = TF(cdf(nslot - 1)/photons_total)
                        /(z_lev(k + 1) - z_lev(k));

                f_net(k, icol) += from_count(atmos(k, icol))*per_volume;
            });
    }
}


Raytracer_lw::Fluxes_lw Raytracer_lw::Fluxes_lw::make(const Grid& grid)
{
    const int ncol = grid.ncol();

    return Fluxes_lw{
            Array_1d<TF>("rt_lw_toa_dn", ncol),
            Array_1d<TF>("rt_lw_toa_up", ncol),
            Array_1d<TF>("rt_lw_tod_dn", ncol),
            Array_1d<TF>("rt_lw_tod_up", ncol),
            Array_1d<TF>("rt_lw_sfc_dn", ncol),
            Array_1d<TF>("rt_lw_sfc_up", ncol),
            Array_2d<TF>("rt_lw_flux_net", grid.nz, ncol)};
}


void Raytracer_lw::Fluxes_lw::zero() const
{
    Kokkos::deep_copy(toa_dn, TF(0.));
    Kokkos::deep_copy(toa_up, TF(0.));
    Kokkos::deep_copy(tod_dn, TF(0.));
    Kokkos::deep_copy(tod_up, TF(0.));
    Kokkos::deep_copy(sfc_dn, TF(0.));
    Kokkos::deep_copy(sfc_up, TF(0.));
    Kokkos::deep_copy(flux_net, TF(0.));
}


Raytracer_lw::Scratch Raytracer_lw::Scratch::make(const Grid& grid)
{
    const int ncol = grid.ncol();
    const auto no_init = Kokkos::WithoutInitializing;

    Scratch s;
    s.optics = Array_2d<Optics_cell>(
            Kokkos::view_alloc("rt_lw_optics", no_init), grid.nz, ncol);
    s.k_null = Array_3d<TF>(Kokkos::view_alloc("rt_lw_k_null", no_init),
                            grid.kn_z, grid.kn_y, grid.kn_x);

    s.emission = Array_2d<TF>(Kokkos::view_alloc("rt_lw_emission", no_init),
                              grid.nz + 2, ncol);
    s.cdf = Array_1d<double>(Kokkos::view_alloc("rt_lw_cdf", no_init),
                             std::size_t(grid.nz + 2)*ncol);
    s.lump_frac_dn = Array_1d<TF>(Kokkos::view_alloc("rt_lw_lump_frac_dn", no_init), ncol);
    s.lump_source = Array_2d<TF>(Kokkos::view_alloc("rt_lw_lump_source", no_init), 2, ncol);
    s.sfc_source = Array_1d<TF>(Kokkos::view_alloc("rt_lw_sfc_source", no_init), ncol);
    s.top_source = Array_1d<TF>(Kokkos::view_alloc("rt_lw_top_source", no_init), ncol);
    s.lev_source = Array_2d<TF>(Kokkos::view_alloc("rt_lw_lev_source", no_init), grid.nz + 1, ncol);

    s.toa_net = Array_1d<Count>("rt_lw_toa_net_count", ncol);
    s.sfc_net = Array_1d<Count>("rt_lw_sfc_net_count", ncol);
    s.sfc_in = Array_1d<Count>("rt_lw_sfc_in_count", ncol);
    s.tod_dn = Array_1d<Count>("rt_lw_tod_dn_count", ncol);
    s.tod_up = Array_1d<Count>("rt_lw_tod_up_count", ncol);
    s.atmos = Array_2d<Count>("rt_lw_atmos_count", grid.nz, ncol);

    return s;
}


void Raytracer_lw::add_plane_parallel(
        const Grid& grid,
        const bool top_at_1,
        const int nlay,
        const Array_map_2d<const TF>& flux_up,
        const Array_map_2d<const TF>& flux_dn,
        const Fluxes_lw& fluxes,
        const int c0,
        const int ncol_blk)
{
    const int ncol = ncol_blk < 0 ? grid.ncol() : ncol_blk;
    const int nz = grid.nz;
    const auto z_lev = grid.z_lev_d;

    // The level bounding cell kc from below, counting cells up from the surface. Level
    // 0 is the surface when the caller stores bottom-up and the top of the atmosphere
    // when it stores top-down, which is what V::lev_sfc encodes for the solvers.
    const auto level_of = [=](const int kc) { return top_at_1 ? nlay - kc : kc; };

    const int lev_sfc = level_of(0);
    const int lev_toa = level_of(nlay);

    // The level between the box's top cell and the cell below it, which is where the
    // resolved domain ends once that cell stands in for the atmosphere above. With
    // nothing lumped the box's top cell is a resolved cell like any other and the
    // resolved domain ends at the top of the atmosphere.
    const bool lumped = nlay > nz;
    const int lev_dom = lumped ? level_of(nz - 1) : lev_toa;

    const auto f_toa_dn = fluxes.toa_dn, f_toa_up = fluxes.toa_up;
    const auto f_tod_dn = fluxes.tod_dn, f_tod_up = fluxes.tod_up;
    const auto f_sfc_dn = fluxes.sfc_dn, f_sfc_up = fluxes.sfc_up;
    const auto f_net = fluxes.flux_net;

    parallel_for_1d("rt_lw_plane_parallel_2d", 0, ncol,
        KOKKOS_LAMBDA(const int icol)
        {
            f_sfc_dn(c0 + icol) += flux_dn(lev_sfc, icol);
            f_sfc_up(c0 + icol) += flux_up(lev_sfc, icol);
            f_toa_dn(c0 + icol) += flux_dn(lev_toa, icol);
            f_toa_up(c0 + icol) += flux_up(lev_toa, icol);
            f_tod_dn(c0 + icol) += flux_dn(lev_dom, icol);
            f_tod_up(c0 + icol) += flux_up(lev_dom, icol);
        });

    // What a cell absorbs is what the net downward flux loses across it, which is the
    // same quantity the tracer accumulates by following photons. The top cell's upper
    // bound is the top of the atmosphere, however many layers it stands in for, and
    // its depth is the top cell's, as it is for the tracer.
    parallel_for_2d("rt_lw_plane_parallel_3d", {0, 0}, {nz, ncol},
        KOKKOS_LAMBDA(const int kc, const int icol)
        {
            const int lo = top_at_1 ? nlay - kc : kc;
            const int hi = kc + 1 == nz ? lev_toa : (top_at_1 ? nlay - kc - 1 : kc + 1);

            const TF net_lo = flux_dn(lo, icol) - flux_up(lo, icol);
            const TF net_hi = flux_dn(hi, icol) - flux_up(hi, icol);

            f_net(kc, c0 + icol) += (net_hi - net_lo)/(z_lev(kc + 1) - z_lev(kc));
        });
}


void Raytracer_lw::trace_rays(
        const Grid& grid,
        const bool top_at_1,
        const bool independent_column,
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
        const Fluxes_lw& fluxes,
        const Scratch& scratch,
        const unsigned int seed)
{
    const int nlay = static_cast<int>(tau_gas.extent(0));

    bundle(grid, top_at_1, nlay, tau_gas, ssa_gas, tau_cld, ssa_cld, asy_cld,
           lev_source, sfc_source, sfc_emis, inc_dif, lump_dn, lump_up, scratch);

    trace_bundled(grid, top_at_1, nlay, independent_column, photons_per_pixel, igpt,
                  sfc_emis, lump_dn.size() > 0, fluxes, scratch, seed);
}


void Raytracer_lw::bundle(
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
        const int c0,
        const int ncol_blk)
{
    const int ncol = ncol_blk < 0 ? grid.ncol() : ncol_blk;

    Raytracer::bundle_optics(grid, top_at_1, nlay, tau_gas, ssa_gas,
                             tau_cld, ssa_cld, asy_cld, scratch.optics, c0, ncol);
    Raytracer::bundle_optics_tod(grid, top_at_1, nlay, tau_gas, ssa_gas,
                                 tau_cld, ssa_cld, asy_cld, scratch.optics, c0, ncol);

    if (lump_dn.size() > 0 && !(nlay > grid.nz))
        throw std::invalid_argument(
                "lump_dn and lump_up are for a lumped top cell, and nothing was lumped");

    bundle_emission(grid, top_at_1, nlay, tau_gas, ssa_gas, tau_cld, ssa_cld,
                    lev_source, sfc_source, sfc_emis, inc_dif, lump_dn, lump_up,
                    scratch.emission, scratch.lump_frac_dn,
                    scratch.lump_source, scratch.sfc_source, scratch.top_source, c0, ncol);
    Raytracer::bundle_lev_source(grid, top_at_1, nlay, lev_source, scratch.lev_source, c0, ncol);
}


void Raytracer_lw::trace_bundled(
        const Grid& grid,
        const bool top_at_1,
        const int nlay,
        const bool independent_column,
        const int photons_per_pixel,
        const int igpt,
        const Array_map_1d<const TF>& sfc_emis,
        const bool split,
        const Fluxes_lw& fluxes,
        const Scratch& scratch,
        const unsigned int seed)
{
    const int ncol = grid.ncol();
    const int nslot = (grid.nz + 2)*ncol;

    const auto optics = Array_map_2d<const Optics_cell>(scratch.optics.data(), grid.nz, ncol);

    Raytracer::create_knull_grid(grid, optics, scratch.k_null);

    const bool lumped = nlay > grid.nz;

    // The running total of the emitted power, which is what a launch samples. In
    // double whatever TF is, and its last element is the total, so nothing about the
    // source distribution ever reaches the host.
    const auto emission = Array_map_1d<const TF>(scratch.emission.data(), nslot);
    const auto cdf = scratch.cdf;

    Kokkos::parallel_scan("rt_lw_emission_cdf",
        Kokkos::RangePolicy<Default_exec>(0, nslot),
        KOKKOS_LAMBDA(const int i, double& running, const bool final)
        {
            running += emission(i);
            if (final)
                cdf(i) = running;
        });

    Kokkos::deep_copy(scratch.toa_net, Count(0));
    Kokkos::deep_copy(scratch.sfc_net, Count(0));
    Kokkos::deep_copy(scratch.sfc_in, Count(0));
    Kokkos::deep_copy(scratch.tod_dn, Count(0));
    Kokkos::deep_copy(scratch.tod_up, Count(0));
    Kokkos::deep_copy(scratch.atmos, Count(0));

    Rt_lw_kernels::Scene scene;
    scene.optics = optics;
    scene.k_null = Array_map_3d<const TF>(
            scratch.k_null.data(), grid.kn_z, grid.kn_y, grid.kn_x);
    scene.sfc_emis = sfc_emis;
    if (split)
        scene.lump_frac_dn = Array_map_1d<const TF>(scratch.lump_frac_dn.data(), ncol);

    scene.lev_source = Array_map_2d<const TF>(scratch.lev_source.data(), grid.nz + 1, ncol);
    scene.lump_source = Array_map_2d<const TF>(scratch.lump_source.data(), 2, ncol);
    scene.sfc_source = Array_map_1d<const TF>(scratch.sfc_source.data(), ncol);
    scene.top_source = Array_map_1d<const TF>(scratch.top_source.data(), ncol);
    scene.k_lin = lumped ? grid.nz - 1 : grid.nz;
    scene.cdf = Array_map_1d<const double>(scratch.cdf.data(), nslot);
    scene.nslot = nslot;

    scene.toa_net = Array_map_1d<Count>(scratch.toa_net.data(), ncol);
    scene.sfc_net = Array_map_1d<Count>(scratch.sfc_net.data(), ncol);
    scene.sfc_in = Array_map_1d<Count>(scratch.sfc_in.data(), ncol);
    scene.tod_dn = Array_map_1d<Count>(scratch.tod_dn.data(), ncol);
    scene.tod_up = Array_map_1d<Count>(scratch.tod_up.data(), ncol);
    scene.atmos = Array_map_2d<Count>(scratch.atmos.data(), grid.nz, ncol);

    scene.grid_cells = grid.cells();
    scene.grid_size = grid.size();
    scene.kn_grid = grid.kn_cells();
    scene.grid_d = Vector<TF>{grid.dx, grid.dy};
    scene.kn_grid_d = Vector<TF>{scene.grid_size.x/grid.kn_x,
                                 scene.grid_size.y/grid.kn_y};

    // The walk indexes cells by multiplying with these rather than dividing.
    scene.grid_d_inv = Vector<TF>{TF(1.)/scene.grid_d.x,
                                  TF(1.)/scene.grid_d.y};
    scene.kn_grid_d_inv = Vector<TF>{TF(1.)/scene.kn_grid_d.x,
                                     TF(1.)/scene.kn_grid_d.y};

    scene.z = grid.z_axis();
    scene.kn_z = grid.kn_z_axis();

    // Where the resolved domain ends. With nothing lumped the box's top cell is a
    // resolved cell like any other and the box top already is the domain top, so the
    // crossing is not scored at all -- the two pairs are made equal after the trace.
    scene.z_dom = lumped ? grid.z_lev[grid.nz - 1] : TF(0.);

    // Photons are spread over the emitters rather than over the pixels, so the count
    // is a domain total; per pixel is how the caller thinks about it, and how the
    // shortwave tracer takes it.
    const long long photons_total =
            static_cast<long long>(photons_per_pixel)*grid.nx*grid.ny;

    // Enough threads to fill the machine, but never more than there are photons.
    #ifdef USEGPU
    constexpr long long target_threads = 1LL << 19;
    #else
    const long long target_threads = 16LL*Default_exec().concurrency();
    #endif

    const int nthread = static_cast<int>(std::min(photons_total, target_threads));
    const int photons_per_thread = static_cast<int>(photons_total/nthread);
    const int photons_extra = static_cast<int>(photons_total % nthread);

    const unsigned int gpt_offset = static_cast<unsigned int>(igpt*photons_total);

    const double du = 1./static_cast<double>(photons_total);

    // The seed only changes the pseudo-random draws; the emission stays stratified.
    const unsigned int seed_xor = Rand::seed_offset(seed);

    const auto args = std::make_tuple(
            scene, nthread, photons_per_thread, photons_extra, gpt_offset, seed_xor, du);

    if (independent_column && grid.dz_constant)
        std::apply(launch_photons<true, true>, args);
    else if (independent_column)
        std::apply(launch_photons<true, false>, args);
    else if (grid.dz_constant)
        std::apply(launch_photons<false, true>, args);
    else
        std::apply(launch_photons<false, false>, args);

    count_to_flux(grid, static_cast<double>(photons_total), lumped, sfc_emis, scratch, fluxes);
}
