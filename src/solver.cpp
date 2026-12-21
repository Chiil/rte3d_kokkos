#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "fluxes.h"
#include "gas_optics.h"
#include "optical_props.h"
#include "raytracer.h"
#include "raytracer_bw.h"
#include "rte_lw.h"
#include "rte_sw.h"
#include "solver.h"


namespace
{
    const auto no_init = Kokkos::WithoutInitializing;


    // The columns of a solve in blocks of nblk, the last one padded: every block is
    // nblk wide, so that one working set serves them all, and the columns past ncol
    // repeat the last column and are never put back. One block of every column when
    // n_col_block is 0 or at least ncol.
    struct Blocks
    {
        Blocks(const int ncol, const int n_col_block) :
            ncol(ncol),
            nblk(n_col_block <= 0 || n_col_block >= ncol ? ncol : n_col_block),
            nblock((ncol + nblk - 1) / nblk)
        {}

        bool single() const { return nblock == 1; }
        int c0(const int b) const { return b*nblk; }
        int nvalid(const int b) const { return std::min(nblk, ncol - b*nblk); }

        int ncol, nblk, nblock;
    };


    // Columns c0 on of src into dst, the last column repeated past the end, and an
    // extent of 1 in src broadcast. Functors rather than lambdas, since they are
    // launched from member functions.
    struct Gather_2d
    {
        Array_2d<TF> dst;
        Array_2d<const TF> src;
        int c0;

        KOKKOS_INLINE_FUNCTION
        void operator()(const int i, const int j) const
        {
            const int n0 = static_cast<int>(src.extent(0));
            const int n1 = static_cast<int>(src.extent(1));
            dst(i, j) = src(n0 == 1 ? 0 : i, n1 == 1 ? 0 : Kokkos::min(c0 + j, n1 - 1));
        }
    };

    struct Gather_1d
    {
        Array_1d<TF> dst;
        Array_1d<const TF> src;
        int c0;

        KOKKOS_INLINE_FUNCTION
        void operator()(const int j) const
        {
            const int n = static_cast<int>(src.extent(0));
            dst(j) = src(Kokkos::min(c0 + j, n - 1));
        }
    };

    // Row `row` of an (n, ncol) or (n, 1) array, from column c0 on, into an (nblk) one.
    struct Gather_row
    {
        Array_1d<TF> dst;
        Array_2d<const TF> src;
        int row;
        int c0;

        KOKKOS_INLINE_FUNCTION
        void operator()(const int j) const
        {
            const int n1 = static_cast<int>(src.extent(1));
            dst(j) = src(row, n1 == 1 ? 0 : Kokkos::min(c0 + j, n1 - 1));
        }
    };

    // A block's columns back into the whole: the first ncol columns of src to columns
    // c0 on of dst.
    struct Scatter_2d
    {
        Array_2d<TF> dst;
        Array_2d<const TF> src;
        int c0;

        KOKKOS_INLINE_FUNCTION
        void operator()(const int i, const int j) const { dst(i, c0 + j) = src(i, j); }
    };

    struct Scatter_3d
    {
        Array_3d<TF> dst;
        Array_3d<const TF> src;
        int c0;

        KOKKOS_INLINE_FUNCTION
        void operator()(const int n, const int i, const int j) const { dst(n, i, c0 + j) = src(n, i, j); }
    };


    // An (n0, ncol) input of a solve, block by block. One block of a whole input is
    // the input itself; otherwise each block is gathered into a buffer of its own,
    // and an input with an extent of 1 is broadcast into it.
    struct Block_2d
    {
        Block_2d() = default;

        Block_2d(const Array_2d<const TF>& src, const int n0, const Blocks& blocks, const char* name) :
            src(src)
        {
            if (src.size() == 0)
                return;

            const bool whole = static_cast<int>(src.extent(0)) == n0
                    && static_cast<int>(src.extent(1)) == blocks.ncol;

            if (!(whole && blocks.single()))
                buf = Array_2d<TF>(Kokkos::view_alloc(std::string(name), no_init), n0, blocks.nblk);
        }

        Array_2d<const TF> operator()(const Blocks& blocks, const int b)
        {
            if (buf.size() == 0)
                return src;

            if (b != filled)
            {
                parallel_for_2d("gather_block_2d", {0, 0},
                        {static_cast<int>(buf.extent(0)), static_cast<int>(buf.extent(1))},
                        Gather_2d{buf, src, blocks.c0(b)});
                filled = b;
            }

            return buf;
        }

        Array_2d<const TF> src;
        Array_2d<TF> buf;
        int filled = -1;
    };

    struct Block_1d
    {
        Block_1d() = default;

        Block_1d(const Array_1d<const TF>& src, const Blocks& blocks, const char* name) :
            src(src)
        {
            if (src.size() > 0 && !blocks.single())
                buf = Array_1d<TF>(Kokkos::view_alloc(std::string(name), no_init), blocks.nblk);
        }

        Array_1d<const TF> operator()(const Blocks& blocks, const int b)
        {
            if (buf.size() == 0)
                return src;

            if (b != filled)
            {
                parallel_for_1d("gather_block_1d", 0, static_cast<int>(buf.extent(0)),
                        Gather_1d{buf, src, blocks.c0(b)});
                filled = b;
            }

            return buf;
        }

        Array_1d<const TF> src;
        Array_1d<TF> buf;
        int filled = -1;
    };


    // The atmosphere, block by block.
    struct Block_atmosphere
    {
        Block_atmosphere(const Solver::Atmosphere& atm, const Blocks& blocks)
        {
            const int nlay = static_cast<int>(atm.play.extent(0));

            play = Block_2d(atm.play, nlay, blocks, "play_block");
            plev = Block_2d(atm.plev, nlay + 1, blocks, "plev_block");
            tlay = Block_2d(atm.tlay, nlay, blocks, "tlay_block");
            tlev = Block_2d(atm.tlev, nlay + 1, blocks, "tlev_block");
            col_dry = Block_2d(atm.col_dry, nlay, blocks, "col_dry_block");
            tsfc = Block_1d(atm.tsfc, blocks, "tsfc_block");
        }

        Solver::Atmosphere operator()(const Blocks& blocks, const int b)
        {
            Solver::Atmosphere a;
            a.play = play(blocks, b);
            a.plev = plev(blocks, b);
            a.tlay = tlay(blocks, b);
            a.tlev = tlev(blocks, b);
            a.tsfc = tsfc(blocks, b);
            a.col_dry = col_dry(blocks, b);
            return a;
        }

        Block_2d play, plev, tlay, tlev, col_dry;
        Block_1d tsfc;
    };


    // The clouds, block by block, with their one-band arrays for a block.
    struct Block_clouds
    {
        Block_clouds(const Solver::Cloud_input& in, const int nlay, const Blocks& blocks) :
            c(in)
        {
            if (in.optics == nullptr)
                return;

            clwp = Block_2d(in.clwp, nlay, blocks, "clwp_block");
            ciwp = Block_2d(in.ciwp, nlay, blocks, "ciwp_block");
            reliq = Block_2d(in.reliq, nlay, blocks, "reliq_block");
            dgice = Block_2d(in.dgice, nlay, blocks, "dgice_block");

            c.tau = Array_3d<TF>(Kokkos::view_alloc("cloud_tau", no_init), 1, nlay, blocks.nblk);

            if (in.two_stream)
            {
                c.ssa = Array_3d<TF>(Kokkos::view_alloc("cloud_ssa", no_init), 1, nlay, blocks.nblk);
                c.g = Array_3d<TF>(Kokkos::view_alloc("cloud_g", no_init), 1, nlay, blocks.nblk);
            }
        }

        const Solver::Cloud_input& operator()(const Blocks& blocks, const int b)
        {
            if (c.optics != nullptr)
            {
                c.clwp = clwp(blocks, b);
                c.ciwp = ciwp(blocks, b);
                c.reliq = reliq(blocks, b);
                c.dgice = dgice(blocks, b);
            }

            return c;
        }

        Solver::Cloud_input c;
        Block_2d clwp, ciwp, reliq, dgice;
    };


    // A boundary condition of a whole-spectrum solve: the surface albedo or
    // emissivity, or the incident flux. Given per g-point and column as (ngpt, ncol),
    // or with either extent 1 to mean the same value along that dimension: (1, ncol)
    // for one value per column whatever the g-point, (ngpt, 1) for one per g-point in
    // every column, (1, 1) for a single number. A host model with a uniform surface or
    // sun then hands over a few numbers rather than ngpt*ncol of them, which at ngpt =
    // 256 is as much memory as several (nlay, ncol) fields.
    //
    // The solvers want one g-point's values for a block of columns. For one block of
    // every column that is a row of the input itself; otherwise it is broadcast or
    // gathered into a buffer of this struct's own, refilled only when the row or the
    // block changes. Empty stays empty.
    struct Gpt_bc
    {
        Gpt_bc(const Array_2d<const TF>& bc, const int ngpt, const int ncol, const char* name,
               const Blocks& blocks_in = Blocks(1, 0)) :
            bc(bc), blocks(blocks_in.ncol == ncol ? blocks_in : Blocks(ncol, 0))
        {
            if (bc.size() == 0)
                return;

            const int n0 = static_cast<int>(bc.extent(0));
            const int n1 = static_cast<int>(bc.extent(1));

            if ((n0 != ngpt && n0 != 1) || (n1 != ncol && n1 != 1))
                throw std::invalid_argument(
                        std::string(name) + " must be (ngpt, ncol), with either extent 1 "
                        "to broadcast it along that dimension.");

            if (n1 != ncol || !blocks.single())
                buf = Array_1d<TF>(Kokkos::view_alloc(std::string(name), no_init), blocks.nblk);
        }

        Array_map_1d<const TF> operator()(const int igpt, const int b = 0)
        {
            if (bc.size() == 0)
                return Array_map_1d<const TF>();

            const int row = bc.extent(0) == 1 ? 0 : igpt;

            if (buf.size() == 0)
                return slice_1d(bc, row);

            // A broadcast column is the same for every block.
            const int block = bc.extent(1) == 1 ? 0 : b;

            if (row != filled_row || block != filled_block)
            {
                parallel_for_1d("gather_gpt_bc", 0, static_cast<int>(buf.extent(0)),
                        Gather_row{buf, bc, row, blocks.c0(block)});

                filled_row = row;
                filled_block = block;
            }

            return Array_map_1d<const TF>(buf.data(), buf.extent(0));
        }

        Array_2d<const TF> bc;
        Blocks blocks;
        Array_1d<TF> buf;       // (nblk), unless a row of bc serves as it is
        int filled_row = -1;    // the row of bc that buf holds
        int filled_block = -1;  // and the block
    };


    // Where a block's fluxes accumulate: the whole ones themselves for one block of
    // every column, arrays of a block's width otherwise.
    Solver::Fluxes_out block_fluxes(const Solver::Fluxes_out& f, const Blocks& blocks)
    {
        if (blocks.single())
            return f;

        const auto b2 = [&](const Array_2d<TF>& a, const char* name)
        {
            return a.size() == 0 ? Array_2d<TF>()
                    : Array_2d<TF>(Kokkos::view_alloc(std::string(name), no_init), a.extent(0), blocks.nblk);
        };
        const auto b3 = [&](const Array_3d<TF>& a, const char* name)
        {
            return a.size() == 0 ? Array_3d<TF>()
                    : Array_3d<TF>(Kokkos::view_alloc(std::string(name), no_init), a.extent(0), a.extent(1), blocks.nblk);
        };

        Solver::Fluxes_out out;
        out.up = b2(f.up, "flux_up_block");
        out.dn = b2(f.dn, "flux_dn_block");
        out.dir = b2(f.dir, "flux_dir_block");
        out.up_jac = b2(f.up_jac, "flux_up_jac_block");
        out.up_byband = b3(f.up_byband, "flux_up_byband_block");
        out.dn_byband = b3(f.dn_byband, "flux_dn_byband_block");
        out.dir_byband = b3(f.dir_byband, "flux_dir_byband_block");
        return out;
    }

    void scatter_fluxes(
            const Solver::Fluxes_out& f, const Solver::Fluxes_out& fb,
            const Blocks& blocks, const int b)
    {
        const int c0 = blocks.c0(b);
        const int nv = blocks.nvalid(b);

        const auto s2 = [&](const Array_2d<TF>& dst, const Array_2d<TF>& src)
        {
            if (dst.size() > 0)
                parallel_for_2d("scatter_block_2d", {0, 0}, {static_cast<int>(dst.extent(0)), nv},
                        Scatter_2d{dst, src, c0});
        };
        const auto s3 = [&](const Array_3d<TF>& dst, const Array_3d<TF>& src)
        {
            if (dst.size() > 0)
                parallel_for_3d("scatter_block_3d", {0, 0, 0},
                        {static_cast<int>(dst.extent(0)), static_cast<int>(dst.extent(1)), nv},
                        Scatter_3d{dst, src, c0});
        };

        s2(f.up, fb.up); s2(f.dn, fb.dn); s2(f.dir, fb.dir); s2(f.up_jac, fb.up_jac);
        s3(f.up_byband, fb.up_byband); s3(f.dn_byband, fb.dn_byband); s3(f.dir_byband, fb.dir_byband);
    }
}


Solver::Cloud_input Solver::make_clouds(
        const Cloud_optics* optics,
        const Array_2d<const TF>& clwp,
        const Array_2d<const TF>& ciwp,
        const Array_2d<const TF>& reliq,
        const Array_2d<const TF>& dgice,
        const bool two_stream,
        const bool delta_scale)
{
    Cloud_input c;
    if (optics == nullptr)
        return c;

    c.optics = optics;
    c.clwp = clwp;
    c.ciwp = ciwp;
    c.reliq = reliq;
    c.dgice = dgice;
    c.two_stream = two_stream;
    c.delta_scale = two_stream && delta_scale;

    return c;
}


Solver::Cloud_band Solver::cloud_band(const Cloud_input& c, const int ibnd)
{
    Cloud_band band;
    if (c.optics == nullptr)
        return band;

    const auto slot = [](const Array_3d<const TF>& a) { return slice_2d(a, 0); };

    if (c.ssa.size() == 0)
    {
        Clouds::compute(*c.optics, c.clwp, c.ciwp, c.reliq, c.dgice, c.tau, ibnd);
        band.tau = slot(c.tau);
        return band;
    }

    Clouds::compute(*c.optics, c.clwp, c.ciwp, c.reliq, c.dgice, c.tau, c.ssa, c.g, ibnd);
    if (c.delta_scale)
        Optical_props::delta_scale_2str(Optical_props_2str{c.tau, c.ssa, c.g});

    band.tau = slot(c.tau);
    band.ssa = slot(c.ssa);
    band.g = slot(c.g);
    return band;
}


namespace
{
    // Every array of a Solve_state for ncol columns, without the gas optics' column
    // amounts and interpolation in them: fill_state puts those in, for one block of
    // columns after another. col_gas is the caller's to set, with make_col_gas. dry is
    // only allocated when the caller has no dry air column of its own.
    Solver::Solve_state allocate_state(
            const Kdist_gas& k,
            const int nlay,
            const int ncol,
            const bool do_lw,
            const bool do_jacobian,
            const Array_1d<const TF>& weights,
            const bool lw_scattering,
            const bool with_transport,
            const bool with_dry)
    {
        const int nlev = nlay + 1;

        Solver::Solve_state s;

        s.interp = Interp_state::create(static_cast<int>(k.flavor.extent(0)), nlay, ncol);

        if (with_dry)
            s.dry = Array_2d<TF>(Kokkos::view_alloc("col_dry", no_init), nlay, ncol);

        // One g-point's optical properties. The longwave without scattering has no use
        // for ssa and g, and only the longwave has a Planck fraction.
        const bool with_ssa = !do_lw || lw_scattering;

        s.tau = Array_2d<TF>(Kokkos::view_alloc("tau", no_init), nlay, ncol);
        s.ssa = Array_2d<TF>(Kokkos::view_alloc("ssa", no_init),
                             with_ssa ? nlay : 0, with_ssa ? ncol : 0);
        s.g = Array_2d<TF>(Kokkos::view_alloc("g", no_init),
                           with_ssa ? nlay : 0, with_ssa ? ncol : 0);

        if (do_lw)
        {
            s.lay_source = Array_2d<TF>(Kokkos::view_alloc("lay_source", no_init), nlay, ncol);
            s.pfrac = Array_2d<TF>(Kokkos::view_alloc("pfrac", no_init), nlay, ncol);
            s.lev_source = Array_2d<TF>(Kokkos::view_alloc("lev_source", no_init), nlev, ncol);
            s.sfc_source = Array_1d<TF>(Kokkos::view_alloc("sfc_source", no_init), ncol);
            s.sfc_source_jac = Array_1d<TF>(
                    Kokkos::view_alloc("sfc_source_jac", no_init), do_jacobian ? ncol : 0);
        }

        // What only the plane-parallel transport needs: a caller that traces every
        // g-point has no use for it.
        if (!with_transport)
            return s;

        s.flux_up = Array_2d<TF>(Kokkos::view_alloc("flux_up_gpt", no_init), nlev, ncol);
        s.flux_dn = Array_2d<TF>(Kokkos::view_alloc("flux_dn_gpt", no_init), nlev, ncol);
        s.flux_dir = Array_2d<TF>(
                Kokkos::view_alloc("flux_dir_gpt", no_init), do_lw ? 0 : nlev, do_lw ? 0 : ncol);

        // The solver's scratch, allocated here so the g-point loop never allocates.
        if (do_lw)
            if (lw_scattering)
                s.lw_2stream = Rte_lw::Two_stream_scratch::make(nlay, ncol);
            else
                s.lw_noscat = Rte_lw::Noscat_scratch::make(ncol, weights);
        else
            s.sw_2stream = Rte_sw::Two_stream_scratch::make(nlay, ncol);

        return s;
    }


    // Column gas amounts and the table interpolation of the block of columns atm
    // holds, the first of which is column c0 of the whole, once for the whole
    // spectrum.
    void fill_state(
            const Kdist_gas& k,
            const Solver::Atmosphere& atm,
            const int c0,
            Solver::Solve_state& s)
    {
        const int nlay = static_cast<int>(atm.play.extent(0));

        Gas_optics::set_col_gas_columns(s.col_gas, atm.plev, atm.col_dry, c0, s.dry);

        Gas_optics::interpolation(
                k.flavor, k.press_ref_log, k.temp_ref,
                k.press_ref_log_delta, k.temp_ref_min, k.temp_ref_delta,
                k.press_ref_trop_log, k.neta, k.vmr_ref,
                atm.play, atm.tlay, s.col_gas, s.interp);

        // The surface is the layer at whichever end of the array is at higher pressure.
        s.sfc_lay = Gas_optics::is_top_at_1(atm.play) ? nlay - 1 : 0;
    }
}


Solver::Solve_state Solver::prepare(
        const Kdist_gas& k,
        const Gas_concs& gas_concs,
        const Atmosphere& atm,
        const bool do_lw,
        const bool do_jacobian,
        const Array_1d<const TF>& weights,
        const bool lw_scattering,
        const bool with_transport)
{
    const int nlay = static_cast<int>(atm.play.extent(0));
    const int ncol = static_cast<int>(atm.play.extent(1));

    Solve_state s = allocate_state(
            k, nlay, ncol, do_lw, do_jacobian, weights, lw_scattering, with_transport,
            atm.col_dry.size() == 0);

    s.col_gas = Gas_optics::make_col_gas(gas_concs, k.gas_names, nlay, ncol);
    fill_state(k, atm, 0, s);

    return s;
}


void Solver::gas_optics_lw_gpt(
        const Kdist_gas& k,
        const Solve_state& state,
        const Atmosphere& atm,
        const int igpt)
{
    // The Planck fraction comes out of the same interpolation as the optical depth.
    Gas_optics::compute_tau_lw(
            k, state.interp, atm.play, atm.tlay, state.col_gas, igpt,
            state.tau, state.pfrac);
}


void Solver::gas_optics_sw_gpt(
        const Kdist_gas& k,
        const Solve_state& state,
        const Atmosphere& atm,
        const int igpt,
        const bool with_g)
{
    // Absorption, Rayleigh and the combine in one pass; the dry air column Rayleigh
    // needs is index 0 of col_gas, which the kernel reads for itself.
    Gas_optics::compute_tau_sw(
            k, state.interp, atm.play, atm.tlay, state.col_gas, igpt,
            state.tau, state.ssa, with_g ? Array_map_2d<TF>(state.g) : Array_map_2d<TF>());
}


namespace
{
    // The clouds of one band into one g-point's longwave gas optics, in place.
    // Without scattering the clouds only absorb: the solver cannot deflect anything,
    // so they enter as an optical depth and nothing else. With it the gas still only
    // absorbs, so its single-scattering albedo and asymmetry are zero and the cloud's
    // survive the combination unchanged. Zeroed rather than special-cased so that the
    // same tested increment the shortwave uses does the work here too.
    void add_clouds_lw(
            const Solver::Solve_state& state, const Solver::Cloud_band& clouds,
            const bool scattering)
    {
        const bool cloudy = clouds.tau.size() > 0;

        if (!scattering)
        {
            if (cloudy)
                Optical_props::increment_1scalar_by_1scalar(state.tau, clouds.tau);

            return;
        }

        Kokkos::deep_copy(state.ssa, TF(0.));
        Kokkos::deep_copy(state.g, TF(0.));

        if (cloudy)
            Optical_props::increment_2stream_by_2stream(
                    state.tau, state.ssa, state.g, clouds.tau, clouds.ssa, clouds.g);
    }
}


void Solver::solve_lw_gpt(
        const Kdist_gas& k,
        const Solve_state& state,
        const Atmosphere& atm,
        const bool top_at_1,
        const int igpt,
        const Array_map_2d<const TF>& secants,
        const Array_1d<const TF>& weights,
        const Array_map_1d<const TF>& sfc_emis,
        const Array_map_1d<const TF>& inc_flux,
        const Cloud_band& clouds,
        const bool scattering,
        const Flux_sink& flux_up,
        const Flux_sink& flux_dn,
        const Array_2d<TF>& flux_up_jac)
{
    // The sources come from the Planck fraction the gas optics left.
    Gas_optics::compute_planck_source(
            k, atm.tlay, atm.tlev, atm.tsfc, state.sfc_lay, igpt,
            state.sources(), state.pfrac);

    add_clouds_lw(state, clouds, scattering);

    if (!scattering)
    {
        Rte_lw::solver_noscat(
                top_at_1, secants, weights, state.tau, state.sources(), sfc_emis,
                inc_flux, flux_up, flux_dn, flux_up_jac, state.lw_noscat);

        return;
    }

    Rte_lw::solver_2stream(
            top_at_1, state.tau, state.ssa, state.g, state.sources(), sfc_emis,
            inc_flux, flux_up, flux_dn, state.lw_2stream);
}


void Solver::solve_sw_gpt(
        const Kdist_gas& k,
        const Solve_state& state,
        const Atmosphere& atm,
        const bool top_at_1,
        const int igpt,
        const Array_2d<const TF>& mu0,
        const Array_map_1d<const TF>& sfc_alb_dir,
        const Array_map_1d<const TF>& sfc_alb_dif,
        const Array_map_1d<const TF>& inc_flux_dir,
        const Array_map_1d<const TF>& inc_flux_dif,
        const Cloud_band& clouds,
        const Flux_sink& flux_up,
        const Flux_sink& flux_dn,
        const Flux_sink& flux_dir)
{
    const auto cloud_tau = clouds.tau;

    const Array_map_2d<TF> tau = state.tau;
    const Array_map_2d<TF> ssa = state.ssa;

    // The asymmetry parameter is zero for a pure gas atmosphere, so it is only worth
    // an array when clouds are going to make it something else; the solver reads an
    // empty g as isotropic. That saves writing and reading a whole (nlay, ncol) array
    // per g-point in the clear-sky case. The gas optics zeroed it if so.
    const Array_map_2d<TF> g = cloud_tau.size() > 0 ? Array_map_2d<TF>(state.g) : Array_map_2d<TF>();

    if (cloud_tau.size() > 0)
        Optical_props::increment_2stream_by_2stream(
                tau, ssa, g,
                cloud_tau, clouds.ssa, clouds.g);

    Rte_sw::solver_2stream(
            top_at_1, tau, ssa, g, mu0,
            sfc_alb_dir, sfc_alb_dif, inc_flux_dir, inc_flux_dif,
            flux_up, flux_dn, flux_dir, state.sw_2stream);
}


namespace
{
    // Where this g-point's flux is to land: the running broadband total, its band's
    // total when one was asked for, and -- only where a solver reads back what it
    // wrote -- a g-point array of its own.
    Flux_sink sink(
            const int ibnd,
            const Array_2d<TF>& broadband,
            const Array_3d<TF>& byband,
            const Array_map_2d<TF>& gpt = Array_map_2d<TF>())
    {
        return Flux_sink{
                gpt, broadband,
                byband.size() > 0 ? slice_2d(byband, ibnd) : Array_map_2d<TF>()};
    }

    // Band ibnd's clouds into band, unless they are there already: every g-point of a
    // band shares them, and the loops come to a band's g-points one after another.
    void enter_band(
            const Solver::Cloud_input& clouds, const int ibnd,
            int& ibnd_now, Solver::Cloud_band& band)
    {
        if (ibnd == ibnd_now)
            return;

        band = Solver::cloud_band(clouds, ibnd);
        ibnd_now = ibnd;
    }

    template<typename View>
    void zero(const View& a)
    {
        if (a.size() > 0)
            Kokkos::deep_copy(a, TF(0.));
    }
}


void Solver::solve_lw(
        const Kdist_gas& k,
        const Gas_concs& gas_concs,
        const Atmosphere& atm,
        const bool top_at_1,
        const Array_2d<const TF>& secants,
        const Array_1d<const TF>& weights,
        const Array_2d<const TF>& sfc_emis,
        const Array_2d<const TF>& inc_flux,
        const Cloud_input& clouds,
        const bool scattering,
        const Fluxes_out& fluxes,
        const int n_col_block)
{
    if (scattering && fluxes.up_jac.size() > 0)
        throw std::invalid_argument(
                "The longwave two-stream solver does not produce a surface Jacobian.");

    const int ngpt = static_cast<int>(k.kmajor.extent(0));
    const int nlay = static_cast<int>(atm.play.extent(0));
    const int ncol = static_cast<int>(atm.play.extent(1));

    const Blocks blocks(ncol, n_col_block);

    Solve_state state = allocate_state(
            k, nlay, blocks.nblk, true, fluxes.up_jac.size() > 0, weights, scattering, true,
            atm.col_dry.size() == 0);
    state.col_gas = Gas_optics::make_col_gas(gas_concs, k.gas_names, nlay, ncol);

    Block_atmosphere atm_blocks(atm, blocks);
    Block_2d secants_blocks(secants, static_cast<int>(secants.extent(0)), blocks, "secants_block");
    Block_clouds cloud_blocks(clouds, nlay, blocks);

    Gpt_bc sfc_emis_gpt(sfc_emis, ngpt, ncol, "sfc_emis", blocks);
    Gpt_bc inc_flux_gpt(inc_flux, ngpt, ncol, "inc_flux", blocks);

    const Fluxes_out fb = block_fluxes(fluxes, blocks);

    for (int b=0; b<blocks.nblock; ++b)
    {
        const Atmosphere atm_b = atm_blocks(blocks, b);
        const Array_2d<const TF> secants_b = secants_blocks(blocks, b);
        const Cloud_input& clouds_b = cloud_blocks(blocks, b);

        fill_state(k, atm_b, blocks.c0(b), state);

        zero(fb.up);        zero(fb.dn);        zero(fb.up_jac);
        zero(fb.up_byband); zero(fb.dn_byband);

        Cloud_band cloud;
        int cloud_ibnd = -1;

        for (int igpt=0; igpt<ngpt; ++igpt)
        {
            const int ibnd = k.gpt_band_h(igpt);

            gas_optics_lw_gpt(k, state, atm_b, igpt);
            enter_band(clouds_b, ibnd, cloud_ibnd, cloud);

            // The solver adds into the totals itself; no g-point flux is written, since
            // the no-scattering solver never reads one back.
            solve_lw_gpt(
                    k, state, atm_b, top_at_1, igpt, secants_b, weights,
                    sfc_emis_gpt(igpt, b), inc_flux_gpt(igpt, b),
                    cloud, scattering,
                    sink(ibnd, fb.up, fb.up_byband),
                    sink(ibnd, fb.dn, fb.dn_byband),
                    fb.up_jac);
        }

        if (!blocks.single())
            scatter_fluxes(fluxes, fb, blocks, b);
    }
}


void Solver::solve_sw(
        const Kdist_gas& k,
        const Gas_concs& gas_concs,
        const Atmosphere& atm,
        const bool top_at_1,
        const Array_2d<const TF>& mu0,
        const Array_2d<const TF>& sfc_alb_dir,
        const Array_2d<const TF>& sfc_alb_dif,
        const Array_2d<const TF>& inc_flux_dir,
        const Array_2d<const TF>& inc_flux_dif,
        const Cloud_input& clouds,
        const Fluxes_out& fluxes,
        const int n_col_block)
{
    const int ngpt = static_cast<int>(k.kmajor.extent(0));
    const int nlay = static_cast<int>(atm.play.extent(0));
    const int ncol = static_cast<int>(atm.play.extent(1));

    const Blocks blocks(ncol, n_col_block);

    Solve_state state = allocate_state(
            k, nlay, blocks.nblk, false, false, Array_1d<const TF>(), false, true,
            atm.col_dry.size() == 0);
    state.col_gas = Gas_optics::make_col_gas(gas_concs, k.gas_names, nlay, ncol);

    Block_atmosphere atm_blocks(atm, blocks);
    Block_2d mu0_blocks(mu0, nlay, blocks, "mu0_block");
    Block_clouds cloud_blocks(clouds, nlay, blocks);

    // g is only worth zeroing when clouds are going to add to it.
    const bool with_g = clouds.optics != nullptr;

    Gpt_bc sfc_alb_dir_gpt(sfc_alb_dir, ngpt, ncol, "sfc_alb_dir", blocks);
    Gpt_bc sfc_alb_dif_gpt(sfc_alb_dif, ngpt, ncol, "sfc_alb_dif", blocks);
    Gpt_bc inc_flux_dir_gpt(inc_flux_dir, ngpt, ncol, "inc_flux_dir", blocks);
    Gpt_bc inc_flux_dif_gpt(inc_flux_dif, ngpt, ncol, "inc_flux_dif", blocks);

    const Fluxes_out fb = block_fluxes(fluxes, blocks);

    for (int b=0; b<blocks.nblock; ++b)
    {
        const Atmosphere atm_b = atm_blocks(blocks, b);
        const Array_2d<const TF> mu0_b = mu0_blocks(blocks, b);
        const Cloud_input& clouds_b = cloud_blocks(blocks, b);

        fill_state(k, atm_b, blocks.c0(b), state);

        zero(fb.up); zero(fb.dn); zero(fb.dir);
        zero(fb.up_byband); zero(fb.dn_byband); zero(fb.dir_byband);

        Cloud_band cloud;
        int cloud_ibnd = -1;

        for (int igpt=0; igpt<ngpt; ++igpt)
        {
            const int ibnd = k.gpt_band_h(igpt);

            gas_optics_sw_gpt(k, state, atm_b, igpt, with_g);
            enter_band(clouds_b, ibnd, cloud_ibnd, cloud);

            // Only the direct beam keeps a g-point array, which the last kernel reads to
            // put it in the totals; the two diffuse fluxes go straight there.
            solve_sw_gpt(
                    k, state, atm_b, top_at_1, igpt, mu0_b,
                    sfc_alb_dir_gpt(igpt, b), sfc_alb_dif_gpt(igpt, b),
                    inc_flux_dir_gpt(igpt, b), inc_flux_dif_gpt(igpt, b),
                    cloud,
                    sink(ibnd, fb.up, fb.up_byband),
                    sink(ibnd, fb.dn, fb.dn_byband),
                    sink(ibnd, fb.dir, fb.dir_byband, state.flux_dir));
        }

        if (!blocks.single())
            scatter_fluxes(fluxes, fb, blocks, b);
    }
}


namespace
{
    // The plane-parallel solve of the air lumped into a ray-tracing box's top cell, on
    // its own, over a black floor that emits nothing: what it sends down out of its
    // bottom and up out of its top, which the tracers' lumped cell then reproduces.
    // Shared by the forward and the backward longwave tracers, which lump the same air
    // the same way. See Solver::solve_lw_rt.
    //
    // The lumped layers are nz-1 upward from the surface: the top nlump of the arrays
    // stored bottom-up, the first nlump stored top-down. The solve writes the first
    // nlump+1 rows of the state's g-point flux arrays, and dn and up are rows of them:
    // the bottom of the lumped air and its top. Both are empty when nothing is lumped.
    // Gauss-Legendre quadrature of the flux over mu in (0, 1): n secants 1/mu and the
    // weights mu*w normalized to sum to one, as the no-scattering solver takes them.
    void gauss_angles(const int n, std::vector<TF>& secants, std::vector<TF>& weights)
    {
        secants.resize(n);
        weights.resize(n);

        double wsum = 0.;
        for (int i=0; i<n; ++i)
        {
            // Newton on the Legendre polynomial P_n, from the Chebyshev estimate.
            double x = std::cos(M_PI*(i + 0.75)/(n + 0.5));
            double dp = 0.;
            for (int it=0; it<100; ++it)
            {
                double p0 = 1., p1 = x;
                for (int j=2; j<=n; ++j)
                {
                    const double p2 = ((2*j - 1)*x*p1 - (j - 1)*p0)/j;
                    p0 = p1;
                    p1 = p2;
                }
                if (n == 1)
                    p0 = 1.;
                dp = n*(x*p1 - p0)/(x*x - 1.);
                const double dx = p1/dp;
                x -= dx;
                if (std::abs(dx) < 1.e-15)
                    break;
            }
            const double w = 2./((1. - x*x)*dp*dp);
            const double mu = 0.5*(x + 1.);
            secants[i] = TF(1./mu);
            weights[i] = TF(mu*w);
            wsum += mu*w;
        }
        for (int i=0; i<n; ++i)
            weights[i] = TF(weights[i]/wsum);
    }


    struct Lumped_air
    {
        bool lumped = false;
        bool top_at_1 = false;
        int nlump = 0, nblk = 0, off = 0;
        Array_1d<TF> floor_source, floor_emis;   // (nblk) the black, cold floor
        Array_map_2d<TF> flux_up, flux_dn;        // (nlump+1, nblk)
        Array_map_1d<const TF> dn, up;            // (nblk), may be empty

        // The lumped air's own angles, when n_angles > 0: the tracer integrates the
        // radiation it sends into the box over every direction, so a single-angle
        // solve of it misses what the traced g-points of a resolved box would see.
        // Empty: the caller's secants and weights.
        Array_2d<TF> own_secants;                 // (n_angles, nblk)
        Array_1d<TF> own_weights;                 // (n_angles)
        Rte_lw::Noscat_scratch own_scratch;

        Lumped_air(const Solver::Solve_state& state, const int nlay, const int nz,
                   const int nblk, const bool top_at_1, const int n_angles = 0) :
            lumped(nlay > nz), top_at_1(top_at_1), nlump(nlay - nz + 1), nblk(nblk),
            off(top_at_1 ? 0 : nz - 1)
        {
            if (!lumped)
                return;

            floor_source = Array_1d<TF>("lump_sfc_source", nblk);
            floor_emis = Array_1d<TF>("lump_sfc_emis", nblk);
            Kokkos::deep_copy(floor_emis, TF(1.));

            if (n_angles > 0)
            {
                std::vector<TF> sec, wts;
                gauss_angles(n_angles, sec, wts);

                own_secants = Array_2d<TF>("lump_secants", n_angles, nblk);
                own_weights = Array_1d<TF>("lump_weights", n_angles);
                auto sec_h = Kokkos::create_mirror_view(own_secants);
                auto wts_h = Kokkos::create_mirror_view(own_weights);
                for (int imu=0; imu<n_angles; ++imu)
                {
                    wts_h(imu) = wts[imu];
                    for (int icol=0; icol<nblk; ++icol)
                        sec_h(imu, icol) = sec[imu];
                }
                Kokkos::deep_copy(own_secants, sec_h);
                Kokkos::deep_copy(own_weights, wts_h);
                own_scratch = Rte_lw::Noscat_scratch::make(nblk, own_weights);
            }

            flux_up = Array_map_2d<TF>(state.flux_up.data(), nlump + 1, nblk);
            flux_dn = Array_map_2d<TF>(state.flux_dn.data(), nlump + 1, nblk);

            const int lev_bot = top_at_1 ? nlump : 0;
            const int lev_top = top_at_1 ? 0 : nlump;
            dn = Array_map_1d<const TF>(state.flux_dn.data() + lev_bot*nblk, nblk);
            up = Array_map_1d<const TF>(state.flux_up.data() + lev_top*nblk, nblk);
        }

        // The lumped rows of one of the state's (nlay, nblk) or (nlev, nblk) arrays.
        template<typename View>
        auto rows(const View& v, const int n) const
        {
            using T = typename View::value_type;
            return v.size() > 0 ? Array_map_2d<T>(v.data() + off*nblk, n, nblk)
                                : Array_map_2d<T>();
        }

        // Solve one g-point, whose gas optics and Planck sources are in the state. The
        // clouds go into the optical depth for the solve and come out again for the
        // tracer, which keeps gas and cloud apart.
        void solve(
                const Kdist_gas& k, const Solver::Solve_state& state,
                const Solver::Atmosphere& atm, const int igpt,
                const Solver::Cloud_band& cloud, const bool scattering,
                const Array_2d<const TF>& secants, const Array_1d<const TF>& weights) const
        {
            if (!lumped)
                return;

            const bool cloudy = cloud.tau.size() > 0;
            add_clouds_lw(state, cloud, scattering);

            const Source_func_lw sources{
                    rows(state.lay_source, nlump), rows(state.lev_source, nlump + 1),
                    Array_map_1d<TF>(floor_source.data(), nblk), Array_map_1d<TF>()};
            const auto emis = Array_map_1d<const TF>(floor_emis.data(), nblk);

            if (scattering)
                Rte_lw::solver_2stream(
                        top_at_1, rows(state.tau, nlump), rows(state.ssa, nlump),
                        rows(state.g, nlump), sources,
                        emis, Array_map_1d<const TF>(),
                        Flux_sink{flux_up}, Flux_sink{flux_dn},
                        state.lw_2stream);
            else if (own_weights.size() > 0)
                Rte_lw::solver_noscat(
                        top_at_1, own_secants, own_weights, rows(state.tau, nlump), sources,
                        emis, Array_map_1d<const TF>(),
                        Flux_sink{flux_up}, Flux_sink{flux_dn},
                        Array_2d<TF>(), own_scratch);
            else
                Rte_lw::solver_noscat(
                        top_at_1, secants, weights, rows(state.tau, nlump), sources,
                        emis, Array_map_1d<const TF>(),
                        Flux_sink{flux_up}, Flux_sink{flux_dn},
                        Array_2d<TF>(), state.lw_noscat);

            if (cloudy)
                Gas_optics::compute_tau_lw(
                        k, state.interp, atm.play, atm.tlay, state.col_gas, igpt,
                        state.tau, state.pfrac);
        }
    };
}


void Solver::solve_sw_rt(
        const Kdist_gas& k,
        const Gas_concs& gas_concs,
        const Atmosphere& atm,
        const bool top_at_1,
        const Raytracer::Grid& grid,
        const int photons_per_pixel,
        const bool independent_column,
        const TF mu0,
        const TF azi,
        const Array_1d_h<const TF>& toa_src,
        const Array_2d<const TF>& sfc_alb_dir,
        const Array_1d<const int>& sfc_type,
        const Cloud_input& clouds,
        const Raytracer::Fluxes_rt& fluxes,
        const unsigned int seed,
        const int n_col_block)
{
    const int ngpt = static_cast<int>(k.kmajor.extent(0));
    const int nlay = static_cast<int>(atm.play.extent(0));
    const int ncol = static_cast<int>(atm.play.extent(1));

    const Blocks blocks(ncol, n_col_block);

    // Every g-point is traced, so there is no plane-parallel solve to prepare for.
    Solve_state state = allocate_state(
            k, nlay, blocks.nblk, false, false, Array_1d<const TF>(), false, false,
            atm.col_dry.size() == 0);
    state.col_gas = Gas_optics::make_col_gas(gas_concs, k.gas_names, nlay, ncol);
    const auto scratch = Raytracer::Scratch::make(grid);

    Block_atmosphere atm_blocks(atm, blocks);
    Block_clouds cloud_blocks(clouds, nlay, blocks);

    // One block of every column needs its gas optics' interpolation only once.
    if (blocks.single())
        fill_state(k, atm, 0, state);

    fluxes.zero();

    Cloud_band cloud;
    int cloud_ibnd = -1;

    // The tracer reads the surface of the whole box.
    Gpt_bc sfc_alb_dir_gpt(sfc_alb_dir, ngpt, ncol, "sfc_alb_dir");

    for (int igpt=0; igpt<ngpt; ++igpt)
    {
        for (int b=0; b<blocks.nblock; ++b)
        {
            const Atmosphere atm_b = atm_blocks(blocks, b);
            const Cloud_input& clouds_b = cloud_blocks(blocks, b);

            if (!blocks.single())
            {
                fill_state(k, atm_b, blocks.c0(b), state);
                cloud_ibnd = -1;
            }

            // Absorption and Rayleigh scattering, as the two-stream path computes them.
            // The asymmetry parameter is not asked for: the gas scatters by the Rayleigh
            // phase function, which the tracer samples directly.
            gas_optics_sw_gpt(k, state, atm_b, igpt, false);
            enter_band(clouds_b, k.gpt_band_h(igpt), cloud_ibnd, cloud);

            Raytracer::bundle_optics(
                    grid, top_at_1, nlay, state.tau, state.ssa, cloud.tau, cloud.ssa, cloud.g,
                    scratch.optics, blocks.c0(b), blocks.nvalid(b));
            Raytracer::bundle_optics_tod(
                    grid, top_at_1, nlay, state.tau, state.ssa, cloud.tau, cloud.ssa, cloud.g,
                    scratch.optics, blocks.c0(b), blocks.nvalid(b));
        }

        Raytracer::trace_bundled(
                grid, top_at_1, nlay, independent_column, photons_per_pixel, igpt,
                sfc_alb_dir_gpt(igpt),
                Array_map_1d<const int>(sfc_type.data(), sfc_type.extent(0)),
                mu0, azi, toa_src(igpt)*mu0, TF(0.),
                fluxes, scratch, seed);
    }
}


int Solver::solve_lw_rt(
        const Kdist_gas& k,
        const Gas_concs& gas_concs,
        const Atmosphere& atm,
        const bool top_at_1,
        const Raytracer_lw::Grid& grid,
        const int photons_per_pixel,
        const bool independent_column,
        const Array_2d<const TF>& sfc_emis,
        const Array_2d<const TF>& secants,
        const Array_1d<const TF>& weights,
        const TF min_mfp_grid_ratio,
        const Cloud_input& clouds,
        const bool scattering,
        const Raytracer_lw::Fluxes_lw& fluxes,
        const unsigned int seed,
        const int n_col_block,
        const int n_lump_angles)
{
    const int ngpt = static_cast<int>(k.kmajor.extent(0));
    const int nlay = static_cast<int>(atm.play.extent(0));
    const int ncol = static_cast<int>(atm.play.extent(1));

    const Blocks blocks(ncol, n_col_block);
    const int nblk = blocks.nblk;

    Solve_state state = allocate_state(
            k, nlay, nblk, true, false, weights, scattering, true, atm.col_dry.size() == 0);
    state.col_gas = Gas_optics::make_col_gas(gas_concs, k.gas_names, nlay, ncol);
    const auto scratch = Raytracer_lw::Scratch::make(grid);

    Block_atmosphere atm_blocks(atm, blocks);
    Block_2d secants_blocks(secants, static_cast<int>(secants.extent(0)), blocks, "secants_block");
    Block_clouds cloud_blocks(clouds, nlay, blocks);

    // The surface of a block for the plane-parallel solves, and of the whole box for
    // the tracer.
    Gpt_bc sfc_emis_gpt(sfc_emis, ngpt, ncol, "sfc_emis", blocks);
    Gpt_bc sfc_emis_box(
            blocks.single() ? Array_2d<const TF>() : sfc_emis, ngpt, ncol, "sfc_emis_box");

    // The shortest gas mean free path the box may hold before the tracer gives up on
    // it, as an extinction: a mean free path of ratio*min(dx, dy) is an extinction of
    // 1/(ratio*min(dx, dy)). An extinction rather than an optical depth per cell, so
    // that a thin cell is not let through for being thin. Reference: 04913ac in
    // rte-rrtmgp-cpp.
    const TF d_xy_min = std::min(grid.dx, grid.dy);
    const TF k_max_traced = min_mfp_grid_ratio > TF(0.)
            ? TF(1.)/(min_mfp_grid_ratio*d_xy_min)
            : std::numeric_limits<TF>::infinity();

    // The cells the threshold may ask about: those that stand for one layer each. When
    // the atmosphere runs deeper than the box the top cell is not one of them -- it
    // holds every layer above the box at once, so neither the single layer that shares
    // its index nor its own summed optical depth says anything about whether a photon
    // could cross a *resolved* cell sideways. Leaving it in made the choice of
    // g-points depend on how much atmosphere was handed in above the same box.
    const int nz_scan = nlay > grid.nz ? grid.nz - 1 : grid.nz;
    const auto z_lev = grid.z_lev_d;

    const int nz = grid.nz;

    // The largest gas extinction in a cell of the resolved box, which is where the
    // shortest mean free path is. Clouds are left out of it, as the reference leaves
    // them out: the threshold asks whether the *gas* alone already closes the cell.
    // Reference: max_kext_gas. The padding of the last block repeats a column, which
    // leaves the maximum as it is.
    const auto max_k_ext = [&]()
    {
        const auto tau = state.tau;

        TF k_max = TF(0.);
        Kokkos::parallel_reduce("lw_rt_max_k_ext",
            Kokkos::MDRangePolicy<Default_exec, Kokkos::Rank<2>>({0, 0}, {nz_scan, nblk}),
            KOKKOS_LAMBDA(const int kc, const int icol, TF& acc)
            {
                const TF k_ext = tau(Raytracer::layer_of(kc, nlay, top_at_1), icol)
                        /(z_lev(kc + 1) - z_lev(kc));
                if (k_ext > acc)
                    acc = k_ext;
            },
            Kokkos::Max<TF>(k_max));

        return k_max;
    };

    // With one block the gas optics' interpolation is done once, and each g-point's
    // optical depth serves both the threshold and the solve. With more, the threshold
    // needs every block's before the g-point's first block is bundled, so it gets a
    // sweep over the gas optics of its own.
    std::vector<TF> k_max_gpt;

    if (blocks.single())
        fill_state(k, atm, 0, state);
    else if (min_mfp_grid_ratio > TF(0.))
    {
        k_max_gpt.assign(ngpt, TF(0.));

        for (int b=0; b<blocks.nblock; ++b)
        {
            const Atmosphere atm_b = atm_blocks(blocks, b);
            fill_state(k, atm_b, blocks.c0(b), state);

            for (int igpt=0; igpt<ngpt; ++igpt)
            {
                gas_optics_lw_gpt(k, state, atm_b, igpt);
                k_max_gpt[igpt] = std::max(k_max_gpt[igpt], max_k_ext());
            }
        }
    }

    // The plane-parallel solves write their g-point's fluxes and nothing else.
    const Flux_sink up{state.flux_up};
    const Flux_sink dn{state.flux_dn};

    // The air lumped into the box's top cell is warm at its bottom and cold at its
    // top, and the tracer's lumped cell can only reproduce what it emits out of each
    // end if it is told: so every traced g-point first solves that air on its
    // own, over a black surface that emits nothing, and hands the tracer the flux
    // leaving its bottom and its top. Without scattering that is exact, since what
    // the air emits does not depend on what passes through it; with scattering clouds
    // above the box it leaves out what they would send back of the box's own
    // radiation, which the tracer's lumped cell then scatters itself.
    const Lumped_air lump(state, nlay, nz, nblk, top_at_1, n_lump_angles);

    fluxes.zero();

    int traced = 0;

    Cloud_band cloud;
    int cloud_ibnd = -1;

    for (int igpt=0; igpt<ngpt; ++igpt)
    {
        TF k_max = TF(0.);

        if (blocks.single())
        {
            // The sources come out of the gas optics' Planck fraction, exactly as
            // solve_lw_gpt does it.
            gas_optics_lw_gpt(k, state, atm, igpt);

            if (min_mfp_grid_ratio > TF(0.))
                k_max = max_k_ext();
        }
        else if (min_mfp_grid_ratio > TF(0.))
            k_max = k_max_gpt[igpt];

        const bool trace = k_max < k_max_traced;
        if (trace)
            ++traced;

        for (int b=0; b<blocks.nblock; ++b)
        {
            const int c0 = blocks.c0(b);
            const int nvalid = blocks.nvalid(b);

            const Atmosphere atm_b = atm_blocks(blocks, b);
            const Array_2d<const TF> secants_b = secants_blocks(blocks, b);
            const Cloud_input& clouds_b = cloud_blocks(blocks, b);

            if (!blocks.single())
            {
                fill_state(k, atm_b, c0, state);
                gas_optics_lw_gpt(k, state, atm_b, igpt);
                cloud_ibnd = -1;
            }

            enter_band(clouds_b, k.gpt_band_h(igpt), cloud_ibnd, cloud);

            if (trace)
            {
                // The sources come out of the gas optics' Planck fraction, exactly as
                // solve_lw_gpt does it.
                Gas_optics::compute_planck_source(
                        k, atm_b.tlay, atm_b.tlev, atm_b.tsfc, state.sfc_lay, igpt,
                        state.sources(), state.pfrac);

                lump.solve(k, state, atm_b, igpt, cloud, scattering, secants_b, weights);

                Raytracer_lw::bundle(
                        grid, top_at_1, nlay,
                        state.tau, Array_map_2d<const TF>(),
                        cloud.tau, cloud.ssa, cloud.g,
                        state.lev_source, state.sfc_source,
                        sfc_emis_gpt(igpt, b),
                        TF(0.), lump.dn, lump.up,
                        scratch, c0, nvalid);
            }
            else
            {
                // Opaque within a cell: solve the whole column plane-parallel instead,
                // with whichever solver a plane-parallel run of this case would have
                // used, and give the box what that solve has in it. The air above needs
                // no lump here: its cell's net flux is simply what the column loses
                // between the box's top cell and the top of the atmosphere.
                solve_lw_gpt(k, state, atm_b, top_at_1, igpt, secants_b, weights,
                             sfc_emis_gpt(igpt, b), Array_map_1d<const TF>(),
                             cloud, scattering, up, dn, Array_2d<TF>());

                Raytracer_lw::add_plane_parallel(
                        grid, top_at_1, nlay, state.flux_up, state.flux_dn, fluxes,
                        c0, nvalid);
            }
        }

        if (trace)
            Raytracer_lw::trace_bundled(
                    grid, top_at_1, nlay, independent_column, photons_per_pixel, igpt,
                    blocks.single() ? sfc_emis_gpt(igpt) : sfc_emis_box(igpt),
                    fluxes, scratch, seed);
    }

    return traced;
}


void Solver::solve_sw_bw(
        const Kdist_gas& k,
        const Gas_concs& gas_concs,
        const Atmosphere& atm,
        const bool top_at_1,
        const Raytracer::Grid& grid,
        const Raytracer_bw::Camera& camera,
        const int photons_per_pixel,
        const TF mu0,
        const TF azi,
        const Array_1d_h<const TF>& toa_src,
        const Array_2d<const TF>& sfc_alb_dir,
        const Array_1d<const int>& sfc_type,
        const Cloud_input& clouds,
        const Array_2d<TF>& radiance,
        const unsigned int seed,
        const int n_col_block,
        const TF q_estimate)
{
    const int ngpt = static_cast<int>(k.kmajor.extent(0));
    const int nlay = static_cast<int>(atm.play.extent(0));
    const int ncol = static_cast<int>(atm.play.extent(1));

    const Blocks blocks(ncol, n_col_block);

    Solve_state state = allocate_state(
            k, nlay, blocks.nblk, false, false, Array_1d<const TF>(), false, false,
            atm.col_dry.size() == 0);
    state.col_gas = Gas_optics::make_col_gas(gas_concs, k.gas_names, nlay, ncol);
    const auto scratch = Raytracer_bw::Scratch::make(grid);

    Block_atmosphere atm_blocks(atm, blocks);
    Block_clouds cloud_blocks(clouds, nlay, blocks);

    if (blocks.single())
        fill_state(k, atm, 0, state);

    Kokkos::deep_copy(radiance, TF(0.));

    Cloud_band cloud;
    int cloud_ibnd = -1;

    Gpt_bc sfc_alb_dir_gpt(sfc_alb_dir, ngpt, ncol, "sfc_alb_dir");

    for (int igpt=0; igpt<ngpt; ++igpt)
    {
        for (int b=0; b<blocks.nblock; ++b)
        {
            const Atmosphere atm_b = atm_blocks(blocks, b);
            const Cloud_input& clouds_b = cloud_blocks(blocks, b);

            if (!blocks.single())
            {
                fill_state(k, atm_b, blocks.c0(b), state);
                cloud_ibnd = -1;
            }

            gas_optics_sw_gpt(k, state, atm_b, igpt, false);
            enter_band(clouds_b, k.gpt_band_h(igpt), cloud_ibnd, cloud);

            Raytracer::bundle_optics(
                    grid, top_at_1, nlay, state.tau, state.ssa, cloud.tau, cloud.ssa, cloud.g,
                    scratch.optics, blocks.c0(b), blocks.nvalid(b));
            Raytracer::bundle_optics_tod(
                    grid, top_at_1, nlay, state.tau, state.ssa, cloud.tau, cloud.ssa, cloud.g,
                    scratch.optics, blocks.c0(b), blocks.nvalid(b));
        }

        Raytracer_bw::trace_bundled_sw(
                grid, camera, photons_per_pixel, igpt,
                sfc_alb_dir_gpt(igpt),
                Array_map_1d<const int>(sfc_type.data(), sfc_type.extent(0)),
                mu0, azi, toa_src(igpt)*mu0, TF(0.),
                radiance, scratch, seed, q_estimate);
    }
}


void Solver::solve_lw_bw(
        const Kdist_gas& k,
        const Gas_concs& gas_concs,
        const Atmosphere& atm,
        const bool top_at_1,
        const Raytracer::Grid& grid,
        const Raytracer_bw::Camera& camera,
        const int photons_per_pixel,
        const Array_2d<const TF>& sfc_emis,
        const Array_2d<const TF>& secants,
        const Array_1d<const TF>& weights,
        const Cloud_input& clouds,
        const bool scattering,
        const Array_2d<TF>& radiance,
        const unsigned int seed,
        const int n_col_block,
        const std::vector<int>& bands,
        const int n_lump_angles)
{
    const int ngpt = static_cast<int>(k.kmajor.extent(0));
    const int nlay = static_cast<int>(atm.play.extent(0));
    const int ncol = static_cast<int>(atm.play.extent(1));
    const int nbnd = static_cast<int>(k.band_lims_gpt.extent(0));

    // Which bands go into the image: all of them, or those asked for.
    std::vector<bool> traced(nbnd, bands.empty());
    for (const int ibnd : bands)
    {
        if (ibnd < 0 || ibnd >= nbnd)
            throw std::invalid_argument(
                    "Band " + std::to_string(ibnd) + " is not one of the "
                    + std::to_string(nbnd) + " bands of the k-distribution");
        traced[ibnd] = true;
    }

    const Blocks blocks(ncol, n_col_block);
    const int nblk = blocks.nblk;

    // The plane-parallel solver is only for the air lumped into the top cell, so its
    // working set is only wanted when there is any.
    const bool lumped = nlay > grid.nz;
    Solve_state state = allocate_state(
            k, nlay, nblk, true, false, weights, scattering, lumped, atm.col_dry.size() == 0);
    state.col_gas = Gas_optics::make_col_gas(gas_concs, k.gas_names, nlay, ncol);
    const auto scratch = Raytracer_bw::Scratch::make(grid);

    Block_atmosphere atm_blocks(atm, blocks);
    Block_2d secants_blocks(secants, static_cast<int>(secants.extent(0)), blocks, "secants_block");
    Block_clouds cloud_blocks(clouds, nlay, blocks);

    // The tracer reads the surface of the whole box.
    Gpt_bc sfc_emis_box(sfc_emis, ngpt, ncol, "sfc_emis");

    const Lumped_air lump(state, nlay, grid.nz, nblk, top_at_1, n_lump_angles);

    if (blocks.single())
        fill_state(k, atm, 0, state);

    Kokkos::deep_copy(radiance, TF(0.));

    Cloud_band cloud;
    int cloud_ibnd = -1;

    for (int igpt=0; igpt<ngpt; ++igpt)
    {
        if (!traced[k.gpt_band_h(igpt)])
            continue;

        for (int b=0; b<blocks.nblock; ++b)
        {
            const int c0 = blocks.c0(b);
            const int nvalid = blocks.nvalid(b);

            const Atmosphere atm_b = atm_blocks(blocks, b);
            const Array_2d<const TF> secants_b = secants_blocks(blocks, b);
            const Cloud_input& clouds_b = cloud_blocks(blocks, b);

            if (!blocks.single())
            {
                fill_state(k, atm_b, c0, state);
                cloud_ibnd = -1;
            }

            gas_optics_lw_gpt(k, state, atm_b, igpt);
            enter_band(clouds_b, k.gpt_band_h(igpt), cloud_ibnd, cloud);

            Gas_optics::compute_planck_source(
                    k, atm_b.tlay, atm_b.tlev, atm_b.tsfc, state.sfc_lay, igpt,
                    state.sources(), state.pfrac);

            lump.solve(k, state, atm_b, igpt, cloud, scattering, secants_b, weights);

            Raytracer_bw::bundle_lw(
                    grid, top_at_1, nlay,
                    state.tau, Array_map_2d<const TF>(),
                    cloud.tau, cloud.ssa, cloud.g,
                    state.lev_source, state.sfc_source,
                    lump.dn, lump.up,
                    scratch, c0, nvalid);
        }

        Raytracer_bw::trace_bundled_lw(
                grid, nlay, camera, photons_per_pixel, igpt, sfc_emis_box(igpt), TF(0.),
                radiance, scratch, seed);
    }
}


namespace
{
    // One g-point's gas optics with its Rayleigh scattering replaced by a mean
    // cross-section over a narrower interval, times the column of air molecules, dry
    // and water vapour, as bundles_optical_props_xyz in rte-rrtmgp-cpp: the absorption
    // stays RRTMGP's. Into tau and ssa, from the state's.
    void override_rayleigh(
            const Kdist_gas& k, const Solver::Solve_state& state, const TF rayleigh,
            const Array_2d<TF>& tau, const Array_2d<TF>& ssa)
    {
        const auto tau_in = state.tau;
        const auto ssa_in = state.ssa;
        const auto col_gas = state.col_gas;
        const int idx_h2o = k.idx_h2o;

        parallel_for_2d("override_rayleigh", {0, 0},
                {static_cast<int64_t>(tau.extent(0)), static_cast<int64_t>(tau.extent(1))},
                KOKKOS_LAMBDA(const int ilay, const int icol)
                {
                    const TF tau_abs = tau_in(ilay, icol)*(TF(1.) - ssa_in(ilay, icol));
                    const TF tau_ray = rayleigh
                            *(col_gas(0, ilay, icol) + col_gas(idx_h2o, ilay, icol));
                    const TF tau_tot = tau_abs + tau_ray;

                    tau(ilay, icol) = tau_tot;
                    ssa(ilay, icol) = tau_tot > TF(0.) ? tau_ray/tau_tot : TF(0.);
                });
    }
}


void Solver::solve_sw_bw_xyz(
        const Kdist_gas& k,
        const Gas_concs& gas_concs,
        const Atmosphere& atm,
        const bool top_at_1,
        const Raytracer::Grid& grid,
        const Raytracer_bw::Camera& camera,
        const int photons_per_pixel,
        const TF mu0,
        const TF azi,
        const Array_1d_h<const TF>& toa_src,
        const Array_2d_h<const TF>& band_lims_wavenum,
        const Array_2d<const TF>& sfc_alb_dir,
        const Array_1d<const int>& sfc_type,
        const Cloud_input& clouds,
        const Array_3d<TF>& xyz,
        const int n_sub,
        const unsigned int seed,
        const int n_col_block,
        const TF q_estimate)
{
    const int ngpt = static_cast<int>(k.kmajor.extent(0));
    const int nlay = static_cast<int>(atm.play.extent(0));
    const int ncol = static_cast<int>(atm.play.extent(1));
    const int nbnd = static_cast<int>(band_lims_wavenum.extent(0));

    if (xyz.extent(0) != 3 || int(xyz.extent(1)) != camera.ny || int(xyz.extent(2)) != camera.nx)
        throw std::invalid_argument("xyz must be (3, camera.ny, camera.nx)");
    if (nbnd != int(k.band_lims_gpt.extent(0)))
        throw std::invalid_argument("band_lims_wavenum must have a row for every band");

    // The wavelength intervals to trace, by band.
    std::vector<std::vector<Raytracer_bw::Xyz::Interval>> band_intervals(nbnd);
    for (const auto& iv : Raytracer_bw::Xyz::intervals(band_lims_wavenum, n_sub))
        band_intervals[iv.ibnd].push_back(iv);

    // Each band's solar source, unscaled, as the reference divides by: its g-points
    // then sum to the band's share of a 5778 K sun however the case scales it.
    const auto solar = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), k.solar_source);
    std::vector<double> band_source(nbnd, 0.);
    for (int igpt=0; igpt<ngpt; ++igpt)
        band_source[k.gpt_band_h(igpt)] += solar(igpt);

    const Blocks blocks(ncol, n_col_block);
    const int nblk = blocks.nblk;

    Solve_state state = allocate_state(
            k, nlay, nblk, false, false, Array_1d<const TF>(), false, false,
            atm.col_dry.size() == 0);
    state.col_gas = Gas_optics::make_col_gas(gas_concs, k.gas_names, nlay, ncol);
    const auto scratch = Raytracer_bw::Scratch::make(grid);

    const bool own_rayleigh = n_sub > 1;
    Array_2d<TF> tau_x, ssa_x;
    if (own_rayleigh)
    {
        tau_x = Array_2d<TF>(Kokkos::view_alloc("tau_xyz", no_init), nlay, nblk);
        ssa_x = Array_2d<TF>(Kokkos::view_alloc("ssa_xyz", no_init), nlay, nblk);
    }

    Block_atmosphere atm_blocks(atm, blocks);
    Block_clouds cloud_blocks(clouds, nlay, blocks);

    if (blocks.single())
        fill_state(k, atm, 0, state);

    Kokkos::deep_copy(xyz, TF(0.));
    Array_2d<TF> radiance("sw_radiance_interval", camera.ny, camera.nx);

    Cloud_band cloud;
    int cloud_ibnd = -1;

    Gpt_bc sfc_alb_dir_gpt(sfc_alb_dir, ngpt, ncol, "sfc_alb_dir");

    for (int igpt=0; igpt<ngpt; ++igpt)
    {
        const int ibnd = k.gpt_band_h(igpt);
        const auto& ivs = band_intervals[ibnd];

        for (int isub=0; isub<int(ivs.size()); ++isub)
        {
            const auto& iv = ivs[isub];

            for (int b=0; b<blocks.nblock; ++b)
            {
                const Atmosphere atm_b = atm_blocks(blocks, b);
                const Cloud_input& clouds_b = cloud_blocks(blocks, b);

                // One block keeps its gas optics from one interval to the next.
                if (!blocks.single())
                {
                    fill_state(k, atm_b, blocks.c0(b), state);
                    cloud_ibnd = -1;
                }

                if (!blocks.single() || isub == 0)
                    gas_optics_sw_gpt(k, state, atm_b, igpt, false);

                enter_band(clouds_b, ibnd, cloud_ibnd, cloud);

                if (own_rayleigh)
                    override_rayleigh(k, state, TF(iv.rayleigh), tau_x, ssa_x);

                const Array_2d<TF>& tau = own_rayleigh ? tau_x : state.tau;
                const Array_2d<TF>& ssa = own_rayleigh ? ssa_x : state.ssa;

                Raytracer::bundle_optics(
                        grid, top_at_1, nlay, tau, ssa, cloud.tau, cloud.ssa, cloud.g,
                        scratch.optics, blocks.c0(b), blocks.nvalid(b));
                Raytracer::bundle_optics_tod(
                        grid, top_at_1, nlay, tau, ssa, cloud.tau, cloud.ssa, cloud.g,
                        scratch.optics, blocks.c0(b), blocks.nvalid(b));
            }

            // The g-point's sunlight, cut to the interval's share of the band's.
            const TF toa_factor = TF(iv.planck_share/band_source[ibnd]);

            Kokkos::deep_copy(radiance, TF(0.));
            Raytracer_bw::trace_bundled_sw(
                    grid, camera, photons_per_pixel, igpt,
                    sfc_alb_dir_gpt(igpt),
                    Array_map_1d<const int>(sfc_type.data(), sfc_type.extent(0)),
                    mu0, azi, toa_src(igpt)*mu0*toa_factor, TF(0.),
                    radiance, scratch, seed*unsigned(n_sub) + unsigned(isub), q_estimate);

            const TF fx = TF(iv.xyz[0]);
            const TF fy = TF(iv.xyz[1]);
            const TF fz = TF(iv.xyz[2]);
            parallel_for_2d("add_xyz", {0, 0}, {camera.ny, camera.nx},
                    KOKKOS_LAMBDA(const int iy, const int ix)
                    {
                        const TF r = radiance(iy, ix);
                        xyz(0, iy, ix) += fx*r;
                        xyz(1, iy, ix) += fy*r;
                        xyz(2, iy, ix) += fz*r;
                    });
        }
    }
}
