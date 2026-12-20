#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "raytracer.h"
#include "raytracer_kernels.h"
#include "types.h"


namespace
{
    using Raytracer::Grid;
    using Raytracer::from_count;
    using Raytracer::Optics_cell;
    using Raytracer::Vector;


    // The next power of two at or above n, and never below two: a Sobol pair maps onto
    // a power-of-two lattice, so the sequence covers that rather than the grid itself.
    unsigned int next_pow2(const int n)
    {
        unsigned int p = 2;
        while (p < static_cast<unsigned int>(n))
            p *= 2;

        return p;
    }


    // The shift that maps a 32-bit draw onto a lattice of p columns, p a power of two:
    // dividing by 0xffffffff/p + 1 is exactly a shift by 32 - log2(p), and the walk
    // takes the shift so that no integer division sits in the photon launch.
    unsigned int pow2_shift(const unsigned int p)
    {
        unsigned int shift = 32;
        for (unsigned int q=1; q<p; q *= 2)
            --shift;

        return shift;
    }


    // A host vector on the device.
    template<typename T>
    Array_1d<T> to_device(const std::vector<T>& v, const std::string& name)
    {
        Array_1d<T> d(Kokkos::view_alloc(name, Kokkos::WithoutInitializing), v.size());
        const auto h = Kokkos::create_mirror_view(d);
        for (std::size_t i=0; i<v.size(); ++i)
            h(i) = v[i];
        Kokkos::deep_copy(d, h);

        return d;
    }


    // The lookup table over faces lev: for each interval [i, i+1)*lut_dz, the cell its
    // bottom is in and the face inside it. lut_dz is below the thinnest cell, so no
    // interval holds two.
    std::vector<Raytracer::Lut_entry> make_lut(
            const std::vector<TF>& lev, const int lut_size, const TF lut_dz)
    {
        const int n = static_cast<int>(lev.size()) - 1;

        std::vector<Raytracer::Lut_entry> lut(lut_size);
        int k = 0;
        for (int i=0; i<lut_size; ++i)
        {
            const TF z = i*lut_dz;
            while (k < n - 1 && z >= lev[k+1])
                ++k;

            const bool inside = k < n - 1 && lev[k+1] < (i + 1)*lut_dz;
            lut[i] = Raytracer::Lut_entry{
                    inside ? lev[k+1] : std::numeric_limits<TF>::max(), k};
        }

        return lut;
    }
}


// Extinction and the two scattering coefficients per cell, from the optical depths
// of one g-point. Gas and cloud stay apart: a scattering event has to pick which
// of the two did it, and each has its own phase function.
void Raytracer::bundle_optics(
        const Grid& grid, const bool top_at_1, const int nlay,
        const Array_map_2d<const TF>& tau_gas,
        const Array_map_2d<const TF>& ssa_gas,
        const Array_map_2d<const TF>& tau_cld,
        const Array_map_2d<const TF>& ssa_cld,
        const Array_map_2d<const TF>& asy_cld,
        const Array_2d<Optics_cell>& optics,
        const int c0,
        const int ncol_blk)
{
    const int ncol = ncol_blk < 0 ? grid.ncol() : ncol_blk;
    const auto z_lev = grid.z_lev_d;
    const bool clouds = tau_cld.size() > 0;

    // A cloud with no single-scattering albedo is one that only absorbs, which is what
    // a longwave case without scattering hands in. Its asymmetry parameter is then
    // never read, since nothing ever scatters off it. An empty ssa_gas is likewise a
    // gas that does not scatter, which is the longwave's.
    const bool cld_scatters = clouds && ssa_cld.size() > 0;
    const bool gas_scatters = ssa_gas.size() > 0;

    parallel_for_2d("rt_bundle_optics", {0, 0}, {grid.nz - 1, ncol},
        KOKKOS_LAMBDA(const int k, const int icol)
        {
            const int ilay = layer_of(k, nlay, top_at_1);
            const TF dz_inv = TF(1.)/(z_lev(k + 1) - z_lev(k));

            const TF k_gas = tau_gas(ilay, icol)*dz_inv;
            const TF k_cld = clouds ? tau_cld(ilay, icol)*dz_inv : TF(0.);

            // Written as one struct so the store is as wide as the load the
            // walk will make of it.
            optics(k, c0 + icol) = Optics_cell{
                    Kokkos::max(k_ext_min(), k_gas + k_cld),
                    gas_scatters ? k_gas*ssa_gas(ilay, icol) : TF(0.),
                    cld_scatters ? k_cld*ssa_cld(ilay, icol) : TF(0.),
                    cld_scatters ? asy_cld(ilay, icol) : TF(0.)};
        });
}


// The top cell of the box holds everything above it: the atmosphere reaches far
// higher than the part worth resolving in three dimensions, and lumping the rest
// into one homogeneous cell keeps the optical depth right without the cells.
// Reference: bundles_optical_props_tod.
void Raytracer::bundle_optics_tod(
        const Grid& grid, const bool top_at_1, const int nlay,
        const Array_map_2d<const TF>& tau_gas,
        const Array_map_2d<const TF>& ssa_gas,
        const Array_map_2d<const TF>& tau_cld,
        const Array_map_2d<const TF>& ssa_cld,
        const Array_map_2d<const TF>& asy_cld,
        const Array_2d<Optics_cell>& optics,
        const int c0,
        const int ncol_blk)
{
    const int ncol = ncol_blk < 0 ? grid.ncol() : ncol_blk;
    const int ktod = grid.nz - 1;
    const TF dz_inv = TF(1.)/grid.dz(ktod);
    const bool clouds = tau_cld.size() > 0;
    const bool cld_scatters = clouds && ssa_cld.size() > 0;
    const bool gas_scatters = ssa_gas.size() > 0;

    parallel_for_1d("rt_bundle_optics_tod", 0, ncol,
        KOKKOS_LAMBDA(const int icol)
        {
            TF tau_gas_sum = TF(0.);
            TF sca_gas_sum = TF(0.);
            TF tau_cld_sum = TF(0.);
            TF sca_cld_sum = TF(0.);
            TF scag_cld_sum = TF(0.);

            for (int k=ktod; k<nlay; ++k)
            {
                const int ilay = layer_of(k, nlay, top_at_1);

                tau_gas_sum += tau_gas(ilay, icol);
                if (gas_scatters)
                    sca_gas_sum += tau_gas(ilay, icol)*ssa_gas(ilay, icol);

                if (clouds)
                {
                    const TF sca = cld_scatters
                            ? tau_cld(ilay, icol)*ssa_cld(ilay, icol) : TF(0.);

                    tau_cld_sum += tau_cld(ilay, icol);
                    sca_cld_sum += sca;

                    if (cld_scatters)
                        scag_cld_sum += sca*asy_cld(ilay, icol);
                }
            }

            optics(ktod, c0 + icol) = Optics_cell{
                    Kokkos::max(k_ext_min(), (tau_gas_sum + tau_cld_sum)*dz_inv),
                    sca_gas_sum*dz_inv,
                    sca_cld_sum*dz_inv,
                    sca_cld_sum > TF(0.) ? scag_cld_sum/sca_cld_sum : TF(0.)};
        });
}


void Raytracer::bundle_lev_source(
        const Grid& grid, const bool top_at_1, const int nlay,
        const Array_map_2d<const TF>& lev_source,
        const Array_2d<TF>& lev_box,
        const int c0,
        const int ncol_blk)
{
    const int nz = grid.nz;
    const int ncol = ncol_blk < 0 ? grid.ncol() : ncol_blk;

    parallel_for_2d("rt_lev_source", {0, 0}, {nz + 1, ncol},
        KOKKOS_LAMBDA(const int k, const int icol)
        {
            lev_box(k, c0 + icol) = lev_source(level_of(k, nz, nlay, top_at_1), icol);
        });
}


// Largest extinction in each block of the coarse grid, which is what the
// null-collision transport marches on. Reference: create_knull_grid.
//
// Each block takes exactly the cells it overlaps, in integer arithmetic. The
// reference took one cell of the next block as well (fixed upstream in
// rte-rrtmgp-cpp #86), which raises a block's maximum wherever a cloud sits just
// beyond its face. Horizontally the blocks are equal in metres and may cut through
// cells. Vertically they hold whole cells on a stretched grid, block kn_k starting at
// cell kn_k*nz/kn_z (see Grid), but are equal in metres again on an equally spaced
// one, where the walk takes the arithmetic path; the bound below covers both, and
// takes one cell too many on a stretched grid whose nz is not a multiple of kn_z. A
// collision that rounds into a cell across the face is caught by the clamp on k_abs
// in the walks.
void Raytracer::create_knull_grid(
        const Grid& grid, const Array_map_2d<const Optics_cell>& optics,
        const Array_3d<TF>& k_null, const TF k_floor)
{
    const Vector<int> cells = grid.cells();
    const Vector<int> kn = grid.kn_cells();

    parallel_for_3d("rt_knull_grid", {0, 0, 0}, {kn.z, kn.y, kn.x},
        KOKKOS_LAMBDA(const int kn_k, const int kn_j, const int kn_i)
        {
            // First cell: floor(n*cells/kn). Last cell: ceil((n+1)*cells/kn) - 1.
            const int i0 = static_cast<int>((static_cast<long long>(kn_i)*cells.x)/kn.x);
            const int i1 = static_cast<int>((static_cast<long long>(kn_i + 1)*cells.x + kn.x - 1)/kn.x) - 1;
            const int j0 = static_cast<int>((static_cast<long long>(kn_j)*cells.y)/kn.y);
            const int j1 = static_cast<int>((static_cast<long long>(kn_j + 1)*cells.y + kn.y - 1)/kn.y) - 1;
            const int k0 = static_cast<int>((static_cast<long long>(kn_k)*cells.z)/kn.z);
            const int k1 = static_cast<int>((static_cast<long long>(kn_k + 1)*cells.z + kn.z - 1)/kn.z) - 1;

            TF k_max = k_floor;
            for (int k=k0; k<=k1; ++k)
                for (int j=j0; j<=j1; ++j)
                    for (int i=i0; i<=i1; ++i)
                        k_max = Kokkos::max(k_max, optics(k, i + j*cells.x).k_ext);

            k_null(kn_k, kn_j, kn_i) = k_max;
        });
}


namespace
{
    // One launch of the photon walk. Templated on the transport mode and on the
    // vertical spacing so that neither test is taken per step; in an anonymous
    // namespace, so the closure types cannot collide with another translation unit's.
    template<bool independent_column, bool dz_constant>
    void launch_photons(
            const Rt_kernels::Scene& scene, const int nthread,
            const int photons_per_thread, const int photons_extra,
            const unsigned int gpt_offset, const unsigned int seed_xor)
    {
        Kokkos::parallel_for("rt_trace_photons",
            Kokkos::RangePolicy<Default_exec>(0, nthread),
            KOKKOS_LAMBDA(const int n)
            {
                // The photons left over after an even split go to the first threads,
                // one each, so that the total is exactly what the caller asked for.
                const int nshoot = photons_per_thread + (n < photons_extra ? 1 : 0);
                const unsigned int start = static_cast<unsigned int>(n)*photons_per_thread
                        + static_cast<unsigned int>(n < photons_extra ? n : photons_extra);

                Rt_kernels::trace_photons<independent_column, dz_constant>(
                        scene, nshoot, gpt_offset + start, (gpt_offset + start) ^ seed_xor);
            });
    }


    // Photon counts to fluxes. Every photon carries toa_src/photons_per_pixel watts
    // per square metre; the absorbed flux is per unit height, so it is divided by the
    // cell depth as well. Reference: count_to_flux_2d and count_to_flux_3d.
    //
    // Without a lump the box top is the domain top, nothing scores the crossing, and
    // tod takes toa's counts, as in the longwave tracer.
    void count_to_flux(
            const Grid& grid, const TF flux_per_photon, const bool lumped,
            const Raytracer::Scratch& s, const Raytracer::Fluxes_rt& f)
    {
        const int ncol = grid.ncol();
        const auto z_lev = grid.z_lev_d;

        const auto toa_dn = s.toa_dn, toa_up = s.toa_up;
        const auto tod_dn = s.tod_dn, tod_up = s.tod_up;
        const auto sfc_dir = s.sfc_dir, sfc_dif = s.sfc_dif, sfc_up = s.sfc_up;
        const auto atmos_dir = s.atmos_dir, atmos_dif = s.atmos_dif;

        const auto f_toa_dn = f.toa_dn, f_toa_up = f.toa_up;
        const auto f_tod_dn = f.tod_dn, f_tod_up = f.tod_up;
        const auto f_sfc_dir = f.sfc_dir, f_sfc_dif = f.sfc_dif, f_sfc_up = f.sfc_up;
        const auto f_abs_dir = f.abs_dir, f_abs_dif = f.abs_dif;

        parallel_for_1d("rt_count_to_flux_2d", 0, ncol,
            KOKKOS_LAMBDA(const int icol)
            {
                f_toa_dn(icol) += from_count(toa_dn(icol))*flux_per_photon;
                f_toa_up(icol) += from_count(toa_up(icol))*flux_per_photon;
                f_tod_dn(icol) += from_count(lumped ? tod_dn(icol) : toa_dn(icol))*flux_per_photon;
                f_tod_up(icol) += from_count(lumped ? tod_up(icol) : toa_up(icol))*flux_per_photon;
                f_sfc_dir(icol) += from_count(sfc_dir(icol))*flux_per_photon;
                f_sfc_dif(icol) += from_count(sfc_dif(icol))*flux_per_photon;
                f_sfc_up(icol) += from_count(sfc_up(icol))*flux_per_photon;
            });

        parallel_for_2d("rt_count_to_flux_3d", {0, 0}, {grid.nz, ncol},
            KOKKOS_LAMBDA(const int k, const int icol)
            {
                const TF per_volume = flux_per_photon/(z_lev(k + 1) - z_lev(k));
                f_abs_dir(k, icol) += from_count(atmos_dir(k, icol))*per_volume;
                f_abs_dif(k, icol) += from_count(atmos_dif(k, icol))*per_volume;
            });
    }
}


Raytracer::Grid Raytracer::Grid::make(
        const int nx, const int ny, const int nz,
        const TF dx, const TF dy, const std::vector<TF>& z_lev,
        const int kn_x, const int kn_y, const int kn_z)
{
    if (static_cast<int>(z_lev.size()) != nz + 1)
        throw std::invalid_argument("z_lev must hold the nz+1 face heights of the box");

    const auto blocks = [](const int n, const int given)
    { return given > 0 ? given : std::max(1, n/4); };

    Grid grid;
    grid.nx = nx; grid.ny = ny; grid.nz = nz;
    grid.dx = dx; grid.dy = dy;
    grid.kn_x = blocks(nx, kn_x);
    grid.kn_y = blocks(ny, kn_y);
    // A block thinner than a cell would have no cell face to sit on.
    grid.kn_z = std::min(nz, blocks(nz, kn_z));

    grid.z_lev.resize(nz + 1);
    for (int k=0; k<=nz; ++k)
        grid.z_lev[k] = z_lev[k] - z_lev[0];

    for (int k=0; k<nz; ++k)
        if (!(grid.dz(k) > TF(0.)))
            throw std::invalid_argument("z_lev must increase strictly");

    // Equal spacing up to the round-off that face heights summed over nz cells
    // carry. Reference: vertical_spacing_is_constant.
    const TF dz_mean = grid.z_lev[nz]/nz;
    const TF tol = TF(4.)*std::numeric_limits<TF>::epsilon()*nz*dz_mean;
    grid.dz_constant = true;
    for (int k=0; k<nz; ++k)
        if (std::abs(grid.dz(k) - dz_mean) > tol)
            grid.dz_constant = false;

    // The null-collision blocks' faces, on cell faces.
    std::vector<TF> kn_z_lev(grid.kn_z + 1);
    for (int k=0; k<grid.kn_z; ++k)
        kn_z_lev[k] = grid.z_lev[(static_cast<long long>(k)*nz)/grid.kn_z];
    kn_z_lev[grid.kn_z] = grid.z_lev[nz];

    // A lookup table finer than the thinnest cell, so that no interval of it holds
    // more than one face.
    const TF zsize = grid.z_lev[nz];
    const int lut_size = static_cast<int>(zsize/grid.dz_min()) + 1;
    grid.lut_dz = zsize/lut_size;

    grid.z_lev_d = to_device(grid.z_lev, "rt_z_lev");
    grid.kn_z_lev_d = to_device(kn_z_lev, "rt_kn_z_lev");
    grid.z_lut = to_device(make_lut(grid.z_lev, lut_size, grid.lut_dz), "rt_z_lut");
    grid.kn_z_lut = to_device(make_lut(kn_z_lev, lut_size, grid.lut_dz), "rt_kn_z_lut");

    return grid;
}


TF Raytracer::Grid::dz_min() const
{
    TF d = dz(0);
    for (int k=1; k<nz; ++k)
        d = std::min(d, dz(k));

    return d;
}


Raytracer::Z_axis Raytracer::Grid::z_axis() const
{
    Z_axis a;
    a.lev = Array_map_1d<const TF>(z_lev_d.data(), nz + 1);
    a.lut = Array_map_1d<const Lut_entry>(z_lut.data(), z_lut.extent(0));
    a.n = nz;
    a.d = z_lev[nz]/nz;
    a.d_inv = TF(1.)/a.d;
    a.lut_d_inv = TF(1.)/lut_dz;
    a.lut_size = static_cast<int>(z_lut.extent(0));

    return a;
}


Raytracer::Z_axis Raytracer::Grid::kn_z_axis() const
{
    Z_axis a;
    a.lev = Array_map_1d<const TF>(kn_z_lev_d.data(), kn_z + 1);
    a.lut = Array_map_1d<const Lut_entry>(kn_z_lut.data(), kn_z_lut.extent(0));
    a.n = kn_z;
    a.d = z_lev[nz]/kn_z;
    a.d_inv = TF(1.)/a.d;
    a.lut_d_inv = TF(1.)/lut_dz;
    a.lut_size = static_cast<int>(kn_z_lut.extent(0));

    return a;
}


Raytracer::Fluxes_rt Raytracer::Fluxes_rt::make(const Grid& grid)
{
    const int ncol = grid.ncol();

    return Fluxes_rt{
            Array_1d<TF>("rt_toa_dn", ncol),
            Array_1d<TF>("rt_toa_up", ncol),
            Array_1d<TF>("rt_tod_dn", ncol),
            Array_1d<TF>("rt_tod_up", ncol),
            Array_1d<TF>("rt_sfc_dir", ncol),
            Array_1d<TF>("rt_sfc_dif", ncol),
            Array_1d<TF>("rt_sfc_up", ncol),
            Array_2d<TF>("rt_abs_dir", grid.nz, ncol),
            Array_2d<TF>("rt_abs_dif", grid.nz, ncol)};
}


void Raytracer::Fluxes_rt::zero() const
{
    Kokkos::deep_copy(toa_dn, TF(0.));
    Kokkos::deep_copy(toa_up, TF(0.));
    Kokkos::deep_copy(tod_dn, TF(0.));
    Kokkos::deep_copy(tod_up, TF(0.));
    Kokkos::deep_copy(sfc_dir, TF(0.));
    Kokkos::deep_copy(sfc_dif, TF(0.));
    Kokkos::deep_copy(sfc_up, TF(0.));
    Kokkos::deep_copy(abs_dir, TF(0.));
    Kokkos::deep_copy(abs_dif, TF(0.));
}


Raytracer::Scratch Raytracer::Scratch::make(const Grid& grid)
{
    const int ncol = grid.ncol();

    Scratch s;
    s.optics = Array_2d<Optics_cell>(
            Kokkos::view_alloc("rt_optics", Kokkos::WithoutInitializing), grid.nz, ncol);
    s.k_null = Array_3d<TF>(Kokkos::view_alloc("rt_k_null", Kokkos::WithoutInitializing),
                            grid.kn_z, grid.kn_y, grid.kn_x);

    s.toa_dn = Array_1d<Count>("rt_toa_dn_count", ncol);
    s.toa_up = Array_1d<Count>("rt_toa_up_count", ncol);
    s.tod_dn = Array_1d<Count>("rt_tod_dn_count", ncol);
    s.tod_up = Array_1d<Count>("rt_tod_up_count", ncol);
    s.sfc_dir = Array_1d<Count>("rt_sfc_dir_count", ncol);
    s.sfc_dif = Array_1d<Count>("rt_sfc_dif_count", ncol);
    s.sfc_up = Array_1d<Count>("rt_sfc_up_count", ncol);
    s.atmos_dir = Array_2d<Count>("rt_atmos_dir_count", grid.nz, ncol);
    s.atmos_dif = Array_2d<Count>("rt_atmos_dif_count", grid.nz, ncol);

    s.qrng = Rand::Qrng_table::make();

    return s;
}


void Raytracer::trace_rays(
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
        const Array_map_1d<const TF>& sfc_alb,
        const Array_map_1d<const int>& sfc_type,
        const TF mu0,
        const TF azi,
        const TF inc_dir,
        const TF inc_dif,
        const Fluxes_rt& fluxes,
        const Scratch& scratch,
        const unsigned int seed)
{
    const int nlay = static_cast<int>(tau_gas.extent(0));

    bundle_optics(grid, top_at_1, nlay, tau_gas, ssa_gas, tau_cld, ssa_cld, asy_cld,
                  scratch.optics);
    bundle_optics_tod(grid, top_at_1, nlay, tau_gas, ssa_gas, tau_cld, ssa_cld, asy_cld,
                      scratch.optics);

    trace_bundled(grid, top_at_1, nlay, independent_column, photons_per_pixel, igpt,
                  sfc_alb, sfc_type, mu0, azi, inc_dir, inc_dif, fluxes, scratch, seed);
}


void Raytracer::trace_bundled(
        const Grid& grid,
        const bool top_at_1,
        const int nlay,
        const bool independent_column,
        const int photons_per_pixel,
        const int igpt,
        const Array_map_1d<const TF>& sfc_alb,
        const Array_map_1d<const int>& sfc_type,
        const TF mu0,
        const TF azi,
        const TF inc_dir,
        const TF inc_dif,
        const Fluxes_rt& fluxes,
        const Scratch& scratch,
        const unsigned int seed)
{
    const int ncol = grid.ncol();

    create_knull_grid(
            grid,
            Array_map_2d<const Optics_cell>(scratch.optics.data(), grid.nz, ncol),
            scratch.k_null, k_null_min());

    Kokkos::deep_copy(scratch.toa_dn, Count(0));
    Kokkos::deep_copy(scratch.toa_up, Count(0));
    Kokkos::deep_copy(scratch.tod_dn, Count(0));
    Kokkos::deep_copy(scratch.tod_up, Count(0));
    Kokkos::deep_copy(scratch.sfc_dir, Count(0));
    Kokkos::deep_copy(scratch.sfc_dif, Count(0));
    Kokkos::deep_copy(scratch.sfc_up, Count(0));
    Kokkos::deep_copy(scratch.atmos_dir, Count(0));
    Kokkos::deep_copy(scratch.atmos_dif, Count(0));

    Rt_kernels::Scene scene;
    scene.optics = Array_map_2d<const Optics_cell>(scratch.optics.data(), grid.nz, ncol);
    scene.k_null = Array_map_3d<const TF>(
            scratch.k_null.data(), grid.kn_z, grid.kn_y, grid.kn_x);
    scene.sfc_alb = sfc_alb;
    scene.sfc_type = sfc_type;

    scene.toa_dn = Array_map_1d<Count>(scratch.toa_dn.data(), ncol);
    scene.toa_up = Array_map_1d<Count>(scratch.toa_up.data(), ncol);
    scene.tod_dn = Array_map_1d<Count>(scratch.tod_dn.data(), ncol);
    scene.tod_up = Array_map_1d<Count>(scratch.tod_up.data(), ncol);
    scene.sfc_dir = Array_map_1d<Count>(scratch.sfc_dir.data(), ncol);
    scene.sfc_dif = Array_map_1d<Count>(scratch.sfc_dif.data(), ncol);
    scene.sfc_up = Array_map_1d<Count>(scratch.sfc_up.data(), ncol);
    scene.atmos_dir = Array_map_2d<Count>(scratch.atmos_dir.data(), grid.nz, ncol);
    scene.atmos_dif = Array_map_2d<Count>(scratch.atmos_dif.data(), grid.nz, ncol);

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
    const bool lumped = nlay > grid.nz;
    scene.z_dom = lumped ? grid.z_lev[grid.nz - 1] : TF(0.);

    // The sun's direction of travel. The azimuth is measured from north and increases
    // clockwise, as the case files give it, so it turns into the mathematical
    // convention by the quarter turn below. Reference: raytracer_sw.cu.
    const TF zenith = std::acos(mu0);
    scene.sun_direction = Vector<TF>{
            TF(-std::sin(zenith)*std::cos(TF(0.5*M_PI) - azi)),
            TF(-std::sin(zenith)*std::sin(TF(0.5*M_PI) - azi)),
            TF(-mu0)};

    scene.inc_dir = inc_dir;
    scene.inc_dif = inc_dif;
    const unsigned int qrng_nx = next_pow2(grid.nx);
    const unsigned int qrng_ny = next_pow2(grid.ny);

    scene.qrng_shift_x = pow2_shift(qrng_nx);
    scene.qrng_shift_y = pow2_shift(qrng_ny);
    scene.qrng = scratch.qrng.view();
    scene.qrng_xor = Rand::qrng_shift(seed);

    // Photons are drawn over the power-of-two lattice the quasi-random sequence
    // covers, and the ones that land outside the grid are thrown away, which is what
    // leaves photons_per_pixel of them in every pixel that exists.
    const long long photons_total =
            static_cast<long long>(photons_per_pixel)*qrng_nx*qrng_ny;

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

    // The seed changes the pseudo-random draws, and shifts the quasi-random pixel
    // sequence (scene.qrng_xor above), which leaves every pixel photons_per_pixel
    // photons.
    const unsigned int seed_xor = Rand::seed_offset(seed);

    const auto args = std::make_tuple(
            scene, nthread, photons_per_thread, photons_extra, gpt_offset, seed_xor);

    if (independent_column && grid.dz_constant)
        std::apply(launch_photons<true, true>, args);
    else if (independent_column)
        std::apply(launch_photons<true, false>, args);
    else if (grid.dz_constant)
        std::apply(launch_photons<false, true>, args);
    else
        std::apply(launch_photons<false, false>, args);

    count_to_flux(grid, (inc_dir + inc_dif)/photons_per_pixel, lumped, scratch, fluxes);
}
