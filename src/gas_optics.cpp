#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gas_optics.h"
#include "gas_optics_kernels.h"


Interp_state Interp_state::create(
        const int nflav, const int nlay, const int ncol, const bool store_eta)
{
    const auto no_init = Kokkos::WithoutInitializing;

    Interp_state s;
    s.jtemp = Array_2d<int>(Kokkos::view_alloc("jtemp", no_init), nlay, ncol);
    s.ftemp = Array_2d<TF>(Kokkos::view_alloc("ftemp", no_init), nlay, ncol);
    s.jpress = Array_2d<int>(Kokkos::view_alloc("jpress", no_init), nlay, ncol);
    s.fpress = Array_2d<TF>(Kokkos::view_alloc("fpress", no_init), nlay, ncol);
    s.tropo = Array_2d<Bool>(Kokkos::view_alloc("tropo", no_init), nlay, ncol);

    // Empty unless asked for; the kernels rebuild the flavour they need. See the note
    // on Interp_state.
    const int nflav_s = store_eta ? nflav : 0;
    const int nlay_s = store_eta ? nlay : 0;
    const int ncol_s = store_eta ? ncol : 0;

    s.jeta = Array_4d<int>(Kokkos::view_alloc("jeta", no_init), nflav_s, 2, nlay_s, ncol_s);
    s.feta = Array_4d<TF>(Kokkos::view_alloc("feta", no_init), nflav_s, 2, nlay_s, ncol_s);
    s.col_mix = Array_4d<TF>(Kokkos::view_alloc("col_mix", no_init), nflav_s, 2, nlay_s, ncol_s);

    s.lower_limits = Array_2d<int>(Kokkos::view_alloc("lower_limits", no_init), ncol, 2);
    s.upper_limits = Array_2d<int>(Kokkos::view_alloc("upper_limits", no_init), ncol, 2);

    return s;
}


bool Gas_optics::is_top_at_1(const Array_2d<const TF>& play)
{
    const int nlay = static_cast<int>(play.extent(0));

    // Two numbers, not the column: a strided view cannot be copied off a GPU.
    TF p_first, p_last;
    Kokkos::deep_copy(p_first, Kokkos::subview(play, 0, 0));
    Kokkos::deep_copy(p_last, Kokkos::subview(play, nlay - 1, 0));

    return p_first < p_last;
}


void Gas_optics::interpolation(
        const Array_2d<const int>& flavor,
        const Array_1d<const TF>& press_ref_log,
        const Array_1d<const TF>& temp_ref,
        const TF press_ref_log_delta,
        const TF temp_ref_min,
        const TF temp_ref_delta,
        const TF press_ref_trop_log,
        const int neta,
        const Array_3d<const TF>& vmr_ref,
        const Array_2d<const TF>& play,
        const Array_2d<const TF>& tlay,
        const Col_gas& col_gas,
        const Interp_state& state)
{
    const int nlay = static_cast<int>(play.extent(0));
    const int ncol = static_cast<int>(play.extent(1));
    const int nflav = static_cast<int>(flavor.extent(0));
    const int ntemp = static_cast<int>(temp_ref.extent(0));
    const int npres = static_cast<int>(press_ref_log.extent(0));

    const auto jtemp = state.jtemp;
    const auto ftemp = state.ftemp;
    const auto jpress = state.jpress;
    const auto fpress = state.fpress;
    const auto tropo = state.tropo;
    const auto jeta = state.jeta;
    const auto feta = state.feta;
    const auto col_mix = state.col_mix;

    // Temperature and pressure location, and which half of the atmosphere we are in.
    parallel_for_2d("interpolation_grid", {0, 0}, {nlay, ncol},
        KOKKOS_LAMBDA(const int ilay, const int icol)
        {
            const TF t = tlay(ilay, icol);
            const TF log_p = Kokkos::log(play(ilay, icol));

            // The reference clamps a 1-based index into [1, ntemp-1]. We store it
            // 0-based, so the stored range is [0, ntemp-2].
            const int jt = Kokkos::min(ntemp - 1, Kokkos::max(1,
                    static_cast<int>((t - (temp_ref_min - temp_ref_delta)) / temp_ref_delta)));
            jtemp(ilay, icol) = jt - 1;
            ftemp(ilay, icol) = (t - temp_ref(jt - 1)) / temp_ref_delta;

            // locpress stays 1-based, since fpress is its fractional part relative to
            // the 1-based index.
            const TF locpress = TF(1.) + (log_p - press_ref_log(0)) / press_ref_log_delta;
            const int jp = Kokkos::min(npres - 1, Kokkos::max(1, static_cast<int>(locpress)));
            jpress(ilay, icol) = jp - 1;
            fpress(ilay, icol) = locpress - static_cast<TF>(jp);

            tropo(ilay, icol) = log_p > press_ref_trop_log ? Bool(1) : Bool(0);
        });

    // Binary species parameter, per flavour. Only materialised when the caller asked
    // for it: the g-point kernels rebuild the one flavour they need with the same
    // helper, and pay no memory for the other nine.
    if (jeta.size() > 0)
        parallel_for_3d("interpolation_eta", {0, 0, 0}, {nflav, nlay, ncol},
            KOKKOS_LAMBDA(const int iflav, const int ilay, const int icol)
            {
                // itropo = 0 lower atmosphere, 1 upper.
                const int itropo = tropo(ilay, icol) ? 0 : 1;

                TF col_mix_l[2], feta_l[2];
                int jeta_l[2];
                Gas_optics_kernels::eta_interp(
                        flavor, vmr_ref, col_gas, neta, iflav, itropo,
                        jtemp(ilay, icol), ilay, icol, col_mix_l, jeta_l, feta_l);

                for (int itemp=0; itemp<2; ++itemp)
                {
                    col_mix(iflav, itemp, ilay, icol) = col_mix_l[itemp];
                    jeta(iflav, itemp, ilay, icol) = jeta_l[itemp];
                    feta(iflav, itemp, ilay, icol) = feta_l[itemp];
                }
            });

    // Layer limits of the lower and upper atmosphere, per column, which the
    // minor-absorber loop of compute_tau_absorption walks. The reference finds the
    // extreme pressure among the layers on each side of the tropopause and treats
    // everything between there and the domain edge as belonging to that side. For a
    // monotonic pressure profile that is exactly the set of layers where tropo holds,
    // but we reproduce the range form so non-monotonic input matches too.
    //
    // This has no g-point dimension, so it is built here, once, rather than inside the
    // g-point loop that follows.
    const auto lower_limits = state.lower_limits;
    const auto upper_limits = state.upper_limits;

    const bool top_at_1 = is_top_at_1(play);

    parallel_for_1d("interpolation_limits", 0, ncol,
        KOKKOS_LAMBDA(const int icol)
        {
            // minloc over layers where tropo holds, maxloc where it does not. Zero
            // means no such layer, matching the reference's guard value.
            int arg_min = 0;
            int arg_max = 0;
            TF p_min = TF(0.);
            TF p_max = TF(0.);

            for (int ilay=0; ilay<nlay; ++ilay)
            {
                const TF p = play(ilay, icol);

                if (tropo(ilay, icol))
                {
                    if (arg_min == 0 || p < p_min) { p_min = p; arg_min = ilay + 1; }
                }
                else
                {
                    if (arg_max == 0 || p > p_max) { p_max = p; arg_max = ilay + 1; }
                }
            }

            if (top_at_1)
            {
                lower_limits(icol, 0) = arg_min;  lower_limits(icol, 1) = nlay;
                upper_limits(icol, 0) = 1;        upper_limits(icol, 1) = arg_max;
            }
            else
            {
                lower_limits(icol, 0) = 1;        lower_limits(icol, 1) = arg_min;
                upper_limits(icol, 0) = arg_max;  upper_limits(icol, 1) = nlay;
            }
        });
}


void Gas_optics::expand_weights(
        const Interp_state& state,
        const Array_5d<TF>& fminor,
        const Array_6d<TF>& fmajor)
{
    const int nflav = static_cast<int>(fminor.extent(0));
    const int nlay = static_cast<int>(fminor.extent(3));
    const int ncol = static_cast<int>(fminor.extent(4));

    const auto ftemp = state.ftemp;
    const auto fpress = state.fpress;
    const auto feta = state.feta;

    parallel_for_3d("expand_weights", {0, 0, 0}, {nflav, nlay, ncol},
        KOKKOS_LAMBDA(const int iflav, const int ilay, const int icol)
        {
            TF fmin[2][2], fmaj[2][2][2];
            Gas_optics_kernels::interp_weights(
                    ftemp(ilay, icol), fpress(ilay, icol),
                    feta(iflav, 0, ilay, icol), feta(iflav, 1, ilay, icol),
                    fmin, fmaj);

            for (int itemp=0; itemp<2; ++itemp)
                for (int ieta=0; ieta<2; ++ieta)
                {
                    fminor(iflav, itemp, ieta, ilay, icol) = fmin[itemp][ieta];

                    for (int ipress=0; ipress<2; ++ipress)
                        fmajor(iflav, itemp, ipress, ieta, ilay, icol) = fmaj[itemp][ipress][ieta];
                }
        });
}


void Minor_absorbers::build_map(
        const Array_2d<const int>& gpoint_flavor, const int ngpt, const int itropo)
{
    const int nminor = static_cast<int>(minor_limits_gpt.extent(0));

    auto limits_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, minor_limits_gpt);
    auto gpt_flavor_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, gpoint_flavor);

    // Count contributors per g-point, then fill. A minor absorber covers a contiguous
    // g-point range, and ranges from different absorbers may overlap.
    std::vector<int> count(ngpt + 1, 0);
    for (int imnr=0; imnr<nminor; ++imnr)
        for (int igpt=limits_h(imnr, 0); igpt<=limits_h(imnr, 1); ++igpt)
            ++count[igpt + 1];

    for (int igpt=0; igpt<ngpt; ++igpt)
        count[igpt + 1] += count[igpt];

    const int nnz = count[ngpt];

    gpt_offset = Array_1d<int>(Kokkos::view_alloc("gpt_offset", Kokkos::WithoutInitializing), ngpt + 1);
    gpt_minor = Array_1d<int>(Kokkos::view_alloc("gpt_minor", Kokkos::WithoutInitializing), nnz);
    flavor = Array_1d<int>(Kokkos::view_alloc("minor_flavor", Kokkos::WithoutInitializing), nminor);

    auto offset_h = Kokkos::create_mirror_view(gpt_offset);
    auto minor_h = Kokkos::create_mirror_view(gpt_minor);
    auto flavor_h = Kokkos::create_mirror_view(flavor);

    for (int igpt=0; igpt<=ngpt; ++igpt)
        offset_h(igpt) = count[igpt];

    std::vector<int> fill(ngpt, 0);
    for (int imnr=0; imnr<nminor; ++imnr)
    {
        // The reference takes the flavour from the first g-point of the absorber's
        // range, not from each g-point separately.
        flavor_h(imnr) = gpt_flavor_h(limits_h(imnr, 0), itropo);

        for (int igpt=limits_h(imnr, 0); igpt<=limits_h(imnr, 1); ++igpt)
            minor_h(offset_h(igpt) + fill[igpt]++) = imnr;
    }

    Kokkos::deep_copy(gpt_offset, offset_h);
    Kokkos::deep_copy(gpt_minor, minor_h);
    Kokkos::deep_copy(flavor, flavor_h);

}


namespace
{
    // Absorption optical depth, and for the shortwave the Rayleigh scattering that
    // goes with it. One kernel for both because the two read the same interpolation
    // state and, since Rayleigh takes the same flavour as the major species, the same
    // reconstructed weights: the scattering costs one more table interpolation and no
    // extra memory traffic at all.
    //
    // With do_rayleigh, tau comes out as the total extinction and ssa as the Rayleigh
    // fraction of it, and g is zeroed -- what combine_abs_and_rayleigh does in the
    // reference. Without it, ssa and g are unused and tau is absorption alone.
    template<bool do_rayleigh, bool do_pfrac>
    void compute_tau_impl(
            const Kdist_gas& k,
            const Interp_state& state,
            const Array_2d<const TF>& play,
            const Array_2d<const TF>& tlay,
            const Col_gas& col_gas,
            const int igpt,
            const Array_map_2d<TF>& tau,
            const Array_map_2d<TF>& ssa,
            const Array_map_2d<TF>& g,
            const Array_map_2d<TF>& pfrac)
    {
        const bool write_g = g.size() > 0;

        const int nlay = static_cast<int>(tau.extent(0));
        const int ncol = static_cast<int>(tau.extent(1));

        const auto jtemp = state.jtemp;
        const auto ftemp = state.ftemp;
        const auto jpress = state.jpress;
        const auto fpress = state.fpress;
        const auto tropo = state.tropo;
        const auto lower_limits = state.lower_limits;
        const auto upper_limits = state.upper_limits;

        // The binary-species interpolation is rebuilt per flavour rather than read from
        // memory; see the note on Interp_state.
        const auto flavor = k.flavor;
        const auto vmr_ref = k.vmr_ref;
        const int neta = k.neta;

        const auto gpoint_flavor = k.gpoint_flavor;
        const auto band_gpt_start = k.band_gpt_start;
        const auto gpt_band = k.gpt_band;
        const auto kmajor = k.kmajor;
        const int idx_h2o = k.idx_h2o;

        // One of these is empty: krayl in the longwave, pfracin in the shortwave.
        const auto krayl = k.krayl;
        const auto pfracin = k.pfracin;

        const Minor_absorbers lower = k.lower;
        const Minor_absorbers upper = k.upper;

        const char* name = do_rayleigh ? "compute_tau_sw"
                         : do_pfrac ? "compute_tau_lw" : "compute_tau_absorption";

        parallel_for_2d(name, {0, 0}, {nlay, ncol},
            KOKKOS_LAMBDA(const int ilay, const int icol)
            {
                const int itropo = tropo(ilay, icol) ? 0 : 1;
                const int jt = jtemp(ilay, icol);
                const TF ft = ftemp(ilay, icol);
                const TF fp = fpress(ilay, icol);

                TF tau_l;
                TF tau_rayleigh_l = TF(0.);

                // The binary-species interpolation for the flavour in hand. Held across
                // the minor-absorber loop below, which mostly asks for the same flavour
                // again, and rebuilt when it does not.
                TF col_mix[2], feta[2];
                int jeta[2];
                int iflav_have = -1;

                // ---- major species -------------------------------------------------
                // The flavour comes from the first g-point of this g-point's band.
                {
                    const int iflav = gpoint_flavor(band_gpt_start(gpt_band(igpt)), itropo);

                    Gas_optics_kernels::eta_interp(
                            flavor, vmr_ref, col_gas, neta, iflav, itropo, jt, ilay, icol,
                            col_mix, jeta, feta);
                    iflav_have = iflav;

                    TF fmin[2][2], fmaj[2][2][2];
                    Gas_optics_kernels::interp_weights(ft, fp, feta[0], feta[1], fmin, fmaj);

                    // The reference indexes kmajor at jpress-1 and jpress with a 1-based
                    // jpress+itropo; 0-based that is jpress+itropo and one beyond.
                    const int jp0 = jpress(ilay, icol) + itropo;

                    tau_l = Gas_optics_kernels::interp_major(
                            kmajor, igpt, jp0, jt, jeta, fmaj, col_mix);

                    // The Planck fraction is that same interpolation of another table,
                    // with unit column mixing: this g-point's share of its band's
                    // Planck irradiance.
                    if (do_pfrac)
                    {
                        const TF unit_weight[2] = {TF(1.), TF(1.)};

                        pfrac(ilay, icol) = Gas_optics_kernels::interp_major(
                                pfracin, igpt, jp0, jt, jeta, fmaj, unit_weight);
                    }

                    // A plain if, not if constexpr: nvcc will not let an extended
                    // device lambda first-capture a variable inside a constexpr-if,
                    // and do_rayleigh is a compile-time constant either way, so the
                    // dead branch still costs nothing.
                    if (do_rayleigh)
                        tau_rayleigh_l = Gas_optics_kernels::interp_minor(
                                krayl, jt, jeta, fmin, itropo, igpt)
                                * (col_gas(idx_h2o, ilay, icol) + col_gas(0, ilay, icol));
                }

                // ---- minor species -------------------------------------------------
                for (int side=0; side<2; ++side)
                {
                    const Minor_absorbers& m = side == 0 ? lower : upper;
                    const auto& limits = side == 0 ? lower_limits : upper_limits;

                    // The reference walks a per-column layer range; a zero start means
                    // this column has no layers on this side of the tropopause.
                    if (limits(icol, 0) == 0)
                        continue;
                    if (ilay + 1 < limits(icol, 0) || ilay + 1 > limits(icol, 1))
                        continue;

                    for (int i=m.gpt_offset(igpt); i<m.gpt_offset(igpt + 1); ++i)
                    {
                        const int imnr = m.gpt_minor(i);

                        TF scaling = col_gas(m.idx_minor(imnr), ilay, icol);

                        if (m.scales_with_density(imnr))
                        {
                            // Pressure in hPa, as the density scaling expects.
                            scaling *= TF(0.01) * play(ilay, icol) / tlay(ilay, icol);

                            const int idx_scaling = m.idx_minor_scaling(imnr);
                            if (idx_scaling > 0)
                            {
                                const TF vmr_fact = TF(1.) / col_gas(0, ilay, icol);
                                const TF dry_fact =
                                        TF(1.) / (TF(1.) + col_gas(idx_h2o, ilay, icol) * vmr_fact);

                                const TF f = col_gas(idx_scaling, ilay, icol) * vmr_fact * dry_fact;
                                scaling *= m.scale_by_complement(imnr) ? TF(1.) - f : f;
                            }
                        }

                        const int iflav = m.flavor(imnr);
                        const int ik = m.kminor_start(imnr) + (igpt - m.minor_limits_gpt(imnr, 0));

                        if (iflav != iflav_have)
                        {
                            Gas_optics_kernels::eta_interp(
                                    flavor, vmr_ref, col_gas, neta, iflav, itropo, jt,
                                    ilay, icol, col_mix, jeta, feta);
                            iflav_have = iflav;
                        }

                        TF fmin[2][2], fmaj[2][2][2];
                        Gas_optics_kernels::interp_weights(ft, fp, feta[0], feta[1], fmin, fmaj);

                        tau_l += scaling * Gas_optics_kernels::interp_minor(
                                m.kminor, jt, jeta, fmin, ik);
                    }
                }

                if (do_rayleigh)
                {
                    // Combine, as combine_abs_and_rayleigh does: tau becomes the total
                    // extinction and ssa the scattering fraction of it. g is zero for a
                    // pure gas atmosphere.
                    const TF t = tau_l + tau_rayleigh_l;

                    tau(ilay, icol) = t;
                    ssa(ilay, icol) = t > TF(2.) * Gas_optics_kernels::tiny()
                            ? tau_rayleigh_l / t : TF(0.);

                    // Zero for a pure gas atmosphere, and left empty when nothing
                    // downstream is going to add to it.
                    if (write_g)
                        g(ilay, icol) = TF(0.);
                }
                else
                    tau(ilay, icol) = tau_l;
            });
    }
}


void Gas_optics::compute_tau_absorption(
        const Kdist_gas& k,
        const Interp_state& state,
        const Array_2d<const TF>& play,
        const Array_2d<const TF>& tlay,
        const Col_gas& col_gas,
        const int igpt,
        const Array_map_2d<TF>& tau)
{
    compute_tau_impl<false, false>(
            k, state, play, tlay, col_gas, igpt, tau,
            Array_map_2d<TF>(), Array_map_2d<TF>(), Array_map_2d<TF>());
}


void Gas_optics::compute_tau_lw(
        const Kdist_gas& k,
        const Interp_state& state,
        const Array_2d<const TF>& play,
        const Array_2d<const TF>& tlay,
        const Col_gas& col_gas,
        const int igpt,
        const Array_map_2d<TF>& tau,
        const Array_map_2d<TF>& pfrac)
{
    compute_tau_impl<false, true>(
            k, state, play, tlay, col_gas, igpt, tau,
            Array_map_2d<TF>(), Array_map_2d<TF>(), pfrac);
}


void Gas_optics::compute_tau_sw(
        const Kdist_gas& k,
        const Interp_state& state,
        const Array_2d<const TF>& play,
        const Array_2d<const TF>& tlay,
        const Col_gas& col_gas,
        const int igpt,
        const Array_map_2d<TF>& tau,
        const Array_map_2d<TF>& ssa,
        const Array_map_2d<TF>& g)
{
    compute_tau_impl<true, false>(
            k, state, play, tlay, col_gas, igpt, tau, ssa, g, Array_map_2d<TF>());
}


namespace
{
    // The Rayleigh optical depth or the Planck fraction on its own, each of which
    // compute_tau_impl otherwise computes alongside the absorption. Test support: the
    // kernel-by-kernel tests compare them against the reference's separate routines.
    template<bool do_rayleigh>
    void compute_major_alone(
            const Kdist_gas& k,
            const Interp_state& state,
            const Array_2d<const TF>& col_dry,
            const Col_gas& col_gas,
            const int igpt,
            const Array_map_2d<TF>& out)
    {
        const int nlay = static_cast<int>(out.extent(0));
        const int ncol = static_cast<int>(out.extent(1));

        const auto jtemp = state.jtemp;
        const auto ftemp = state.ftemp;
        const auto jpress = state.jpress;
        const auto fpress = state.fpress;
        const auto tropo = state.tropo;

        const auto flavor = k.flavor;
        const auto vmr_ref = k.vmr_ref;
        const int neta = k.neta;

        const auto gpoint_flavor = k.gpoint_flavor;
        const auto band_gpt_start = k.band_gpt_start;
        const auto gpt_band = k.gpt_band;
        const auto krayl = k.krayl;
        const auto pfracin = k.pfracin;
        const int idx_h2o = k.idx_h2o;

        parallel_for_2d(do_rayleigh ? "compute_tau_rayleigh" : "planck_pfrac",
            {0, 0}, {nlay, ncol},
            KOKKOS_LAMBDA(const int ilay, const int icol)
            {
                const int itropo = tropo(ilay, icol) ? 0 : 1;
                const int jt = jtemp(ilay, icol);

                // As for the major species, the flavour comes from the first g-point
                // of this g-point's band.
                const int iflav = gpoint_flavor(band_gpt_start(gpt_band(igpt)), itropo);

                TF col_mix[2], feta[2];
                int jeta[2];
                Gas_optics_kernels::eta_interp(
                        flavor, vmr_ref, col_gas, neta, iflav, itropo, jt, ilay, icol,
                        col_mix, jeta, feta);

                TF fmin[2][2], fmaj[2][2][2];
                Gas_optics_kernels::interp_weights(
                        ftemp(ilay, icol), fpress(ilay, icol), feta[0], feta[1], fmin, fmaj);

                if (do_rayleigh)
                    out(ilay, icol) = Gas_optics_kernels::interp_minor(
                            krayl, jt, jeta, fmin, itropo, igpt)
                            * (col_gas(idx_h2o, ilay, icol) + col_dry(ilay, icol));
                else
                {
                    const TF unit_weight[2] = {TF(1.), TF(1.)};

                    out(ilay, icol) = Gas_optics_kernels::interp_major(
                            pfracin, igpt, jpress(ilay, icol) + itropo, jt, jeta, fmaj,
                            unit_weight);
                }
            });
    }
}


void Gas_optics::compute_tau_rayleigh(
        const Kdist_gas& k,
        const Interp_state& state,
        const Array_2d<const TF>& col_dry,
        const Col_gas& col_gas,
        const int igpt,
        const Array_map_2d<TF>& tau_rayleigh)
{
    compute_major_alone<true>(k, state, col_dry, col_gas, igpt, tau_rayleigh);
}


void Gas_optics::compute_pfrac(
        const Kdist_gas& k,
        const Interp_state& state,
        const Col_gas& col_gas,
        const int igpt,
        const Array_map_2d<TF>& pfrac)
{
    compute_major_alone<false>(k, state, Array_2d<const TF>(), col_gas, igpt, pfrac);
}


void Gas_optics::compute_planck_source(
        const Kdist_gas& k,
        const Array_2d<const TF>& tlay,
        const Array_2d<const TF>& tlev,
        const Array_1d<const TF>& tsfc,
        const int sfc_lay,
        const int igpt,
        const Source_func_lw& sources,
        const Array_map_2d<const TF>& pfrac)
{
    const int nlay = static_cast<int>(sources.lay_source.extent(0));
    const int ncol = static_cast<int>(sources.lay_source.extent(1));
    const int nlev = nlay + 1;
    const int nplancktemp = static_cast<int>(k.totplnk.extent(1));

    const auto gpt_band = k.gpt_band;
    const auto totplnk = k.totplnk;
    const TF temp_ref_min = k.temp_ref_min;
    const TF totplnk_delta = k.totplnk_delta;

    const auto lay_source = sources.lay_source;
    const auto lev_source = sources.lev_source;
    const auto sfc_source = sources.sfc_source;
    const auto sfc_source_jac = sources.sfc_source_jac;
    const bool do_jacobian = sfc_source_jac.size() > 0;

    // The band Planck function is cheap to interpolate, so it is recomputed per
    // g-point rather than stored as (nbnd, nlev, ncol). One kernel over levels writes
    // both sources: the layer below each level and the level itself read the same two
    // Planck fractions.
    parallel_for_2d("planck_source", {0, 0}, {nlev, ncol},
        KOKKOS_LAMBDA(const int ilev, const int icol)
        {
            const TF planck_lev = Gas_optics_kernels::interpolate_1d(
                    tlev(ilev, icol), temp_ref_min, totplnk_delta,
                    totplnk, gpt_band(igpt), nplancktemp);

            // The two array ends take the adjacent layer's fraction; interior levels
            // take the geometric mean of the layers either side. These are array
            // positions, not physical top and surface, so this is orientation-agnostic.
            TF frac;
            if (ilev == 0)
                frac = pfrac(0, icol);
            else if (ilev == nlay)
                frac = pfrac(nlay - 1, icol);
            else
                frac = Kokkos::sqrt(pfrac(ilev - 1, icol) * pfrac(ilev, icol));

            lev_source(ilev, icol) = frac * planck_lev;

            // The layer at this array position, where there is one; the level loop is
            // one longer.
            if (ilev < nlay)
            {
                const TF planck_lay = Gas_optics_kernels::interpolate_1d(
                        tlay(ilev, icol), temp_ref_min, totplnk_delta,
                        totplnk, gpt_band(igpt), nplancktemp);

                lay_source(ilev, icol) = pfrac(ilev, icol) * planck_lay;
            }
        });

    parallel_for_1d("planck_sfc_source", 0, ncol,
        KOKKOS_LAMBDA(const int icol)
        {
            const TF planck = Gas_optics_kernels::interpolate_1d(
                    tsfc(icol), temp_ref_min, totplnk_delta, totplnk,
                    gpt_band(igpt), nplancktemp);

            const TF frac = pfrac(sfc_lay, icol);
            sfc_source(icol) = frac * planck;

            if (do_jacobian)
            {
                // The Jacobian is a one-Kelvin finite difference, as in the reference.
                const TF planck_up = Gas_optics_kernels::interpolate_1d(
                        tsfc(icol) + TF(1.), temp_ref_min, totplnk_delta,
                        totplnk, gpt_band(igpt), nplancktemp);

                sfc_source_jac(icol) = frac * (planck_up - planck);
            }
        });
}


namespace
{
    // Physical constants, from mo_gas_optics_constants. m_dry and grav are runtime
    // settable in the reference; here they are the documented defaults.
    constexpr TF m_h2o = TF(0.018016);
    constexpr TF m_dry = TF(0.028964);
    constexpr TF avogad = TF(6.02214076e23);
    constexpr TF grav = TF(9.80665);

    // The dry air column of one layer [molecules/cm2] from its pressure thickness and
    // water vapour mixing ratio: get_layer_number gives molecules/m2, in this order of
    // operations; the reference then converts to molecules/cm2.
    KOKKOS_INLINE_FUNCTION
    TF col_dry_cell(const TF delta_plev, const TF vmr)
    {
        const TF fact = TF(1.) / (TF(1.) + vmr);
        const TF m_air = (m_dry + m_h2o * vmr) * fact;

        return delta_plev / grav * avogad * fact / m_air * TF(1.e-4);
    }
}


void Gas_optics::compute_col_dry(
        const Array_map_2d<const TF>& vmr_h2o,
        const Array_2d<const TF>& plev,
        const Array_map_2d<TF>& col_dry)
{
    const int nlay = static_cast<int>(col_dry.extent(0));
    const int ncol = static_cast<int>(col_dry.extent(1));

    parallel_for_2d("compute_col_dry", {0, 0}, {nlay, ncol},
        KOKKOS_LAMBDA(const int ilay, const int icol)
        {
            const TF delta_plev = Kokkos::abs(plev(ilay, icol) - plev(ilay + 1, icol));
            col_dry(ilay, icol) = col_dry_cell(delta_plev, vmr_h2o(ilay, icol));
        });
}


Col_gas Col_gas::from_full(const Array_3d<const TF>& col_gas)
{
    const int ngas1 = static_cast<int>(col_gas.extent(0));
    const int nlay = static_cast<int>(col_gas.extent(1));
    const int ncol = static_cast<int>(col_gas.extent(2));

    Array_2d<TF> dry(Kokkos::view_alloc("col_dry", Kokkos::WithoutInitializing), nlay, ncol);
    Kokkos::deep_copy(dry, slice_2d(col_gas, 0));

    // Every gas is a field: its own slice of the full array. Slot and field 0 are never
    // looked up.
    Array_1d_h<int> slot_h("col_gas_slot_h", ngas1);
    Array_1d_h<Field> field_h("col_gas_field_h", ngas1);
    for (int igas=0; igas<ngas1; ++igas)
    {
        slot_h(igas) = igas;
        field_h(igas).data = col_gas.data() + std::size_t(igas)*nlay*ncol;
    }

    Array_1d<int> slot(Kokkos::view_alloc("col_gas_slot", Kokkos::WithoutInitializing), ngas1);
    Array_1d<Field> field(Kokkos::view_alloc("col_gas_field", Kokkos::WithoutInitializing), ngas1);
    Kokkos::deep_copy(slot, slot_h);
    Kokkos::deep_copy(field, field_h);

    Col_gas c;
    c.dry = dry;
    c.field = field;
    c.vmr = Array_2d<TF>("col_gas_vmr", ngas1, nlay);
    c.slot = slot;
    c.field_ncol = ncol;
    c.fields_are_vmr = false;
    c.owned = col_gas;

    return c;
}


Array_3d<TF> Col_gas::to_full() const
{
    Array_3d<TF> out(Kokkos::view_alloc("col_gas", Kokkos::WithoutInitializing),
                     ngas_plus_1(), nlay(), ncol());

    const Col_gas c = *this;
    parallel_for_3d("col_gas_to_full", {0, 0, 0}, {ngas_plus_1(), nlay(), ncol()},
        KOKKOS_LAMBDA(const int igas, const int ilay, const int icol)
        {
            out(igas, ilay, icol) = c(igas, ilay, icol);
        });

    return out;
}


Col_gas Gas_optics::make_col_gas(
        const Gas_concs& gas_concs,
        const std::vector<std::string>& gas_names,
        const int nlay,
        const int ncol)
{
    const int ngas = static_cast<int>(gas_names.size());

    // The gases given as fields are read from Gas_concs, the others from a row per gas
    // of the (ngas+1, nlay) table. Row 0 and the rows of the fields stay zero and are
    // never read.
    Array_1d_h<int> slot_h("col_gas_slot_h", ngas + 1);
    std::vector<const TF*> fields;
    Array_2d<TF> vmr("col_gas_vmr", ngas + 1, nlay);

    const auto check_field = [&](const std::string& name)
    {
        const Array_2d<const TF> f = gas_concs.get_field(name);
        if (static_cast<int>(f.extent(0)) != nlay || static_cast<int>(f.extent(1)) != ncol)
            throw std::invalid_argument("Field for gas '" + name + "' has the wrong shape.");
        return f.data();
    };

    slot_h(0) = -1;
    for (int igas=0; igas<ngas; ++igas)
    {
        if (gas_concs.is_field(gas_names[igas]))
        {
            slot_h(igas + 1) = static_cast<int>(fields.size());
            fields.push_back(check_field(gas_names[igas]));
        }
        else
        {
            slot_h(igas + 1) = -1;
            gas_concs.get_vmr_profile(gas_names[igas], slice_1d(vmr, igas + 1));
        }
    }

    const int nfield = static_cast<int>(fields.size());

    Array_1d_h<Col_gas::Field> field_h("col_gas_field_h", nfield);
    for (int i=0; i<nfield; ++i)
        field_h(i).data = fields[i];

    Array_1d<int> slot(Kokkos::view_alloc("col_gas_slot", Kokkos::WithoutInitializing), ngas + 1);
    Array_1d<Col_gas::Field> field(
            Kokkos::view_alloc("col_gas_field", Kokkos::WithoutInitializing), nfield);
    Kokkos::deep_copy(slot, slot_h);
    Kokkos::deep_copy(field, field_h);

    Col_gas c;
    c.field = field;
    c.vmr = vmr;
    c.slot = slot;
    c.field_ncol = ncol;

    // The water vapour, for a dry air column the caller does not give.
    if (gas_concs.contains("h2o"))
    {
        if (gas_concs.is_field("h2o"))
            c.h2o_field = check_field("h2o");
        else
        {
            Array_1d<TF> profile(Kokkos::view_alloc("h2o_profile", Kokkos::WithoutInitializing), nlay);
            gas_concs.get_vmr_profile("h2o", Array_map_1d<TF>(profile.data(), nlay));
            c.h2o_profile = profile;
        }
    }

    return c;
}


void Gas_optics::set_col_gas_columns(
        Col_gas& c,
        const Array_2d<const TF>& plev,
        const Array_2d<const TF>& col_dry,
        const int c0,
        const Array_2d<TF>& dry)
{
    c.col_offset = c0;

    if (col_dry.size() > 0)
    {
        c.dry = col_dry;
        return;
    }

    if (c.h2o_field == nullptr && c.h2o_profile.size() == 0)
        throw std::invalid_argument("Gas 'h2o' is not in the concentrations.");

    const int nlay = static_cast<int>(dry.extent(0));
    const int ncol = static_cast<int>(dry.extent(1));

    const TF* h2o_field = c.h2o_field;
    const auto h2o_profile = c.h2o_profile;
    const int field_ncol = c.field_ncol;

    parallel_for_2d("compute_col_dry_block", {0, 0}, {nlay, ncol},
        KOKKOS_LAMBDA(const int ilay, const int icol)
        {
            const TF vmr = h2o_field != nullptr
                    ? h2o_field[std::size_t(ilay)*field_ncol + Kokkos::min(c0 + icol, field_ncol - 1)]
                    : h2o_profile(ilay);

            const TF delta_plev = Kokkos::abs(plev(ilay, icol) - plev(ilay + 1, icol));
            dry(ilay, icol) = col_dry_cell(delta_plev, vmr);
        });

    c.dry = dry;
}


Col_gas Gas_optics::compute_col_gas(
        const Gas_concs& gas_concs,
        const std::vector<std::string>& gas_names,
        const Array_2d<const TF>& plev,
        const Array_2d<const TF>& col_dry)
{
    const int nlay = static_cast<int>(plev.extent(0)) - 1;
    const int ncol = static_cast<int>(plev.extent(1));

    Col_gas c = make_col_gas(gas_concs, gas_names, nlay, ncol);

    const Array_2d<TF> dry = col_dry.size() > 0 ? Array_2d<TF>()
            : Array_2d<TF>(Kokkos::view_alloc("col_dry", Kokkos::WithoutInitializing), nlay, ncol);
    set_col_gas_columns(c, plev, col_dry, 0, dry);

    return c;
}


Interp_state Gas_optics::interpolate(
        const Kdist_gas& k,
        const Array_2d<const TF>& play,
        const Array_2d<const TF>& tlay,
        const Col_gas& col_gas)
{
    const int nflav = static_cast<int>(k.flavor.extent(0));
    const int nlay = static_cast<int>(play.extent(0));
    const int ncol = static_cast<int>(play.extent(1));

    Interp_state state = Interp_state::create(nflav, nlay, ncol);

    interpolation(
            k.flavor, k.press_ref_log, k.temp_ref,
            k.press_ref_log_delta, k.temp_ref_min, k.temp_ref_delta,
            k.press_ref_trop_log, k.neta, k.vmr_ref,
            play, tlay, col_gas, state);

    return state;
}


void Gas_optics::gas_optics_lw(
        const Kdist_gas& k,
        const Gas_concs& gas_concs,
        const Array_2d<const TF>& play,
        const Array_2d<const TF>& plev,
        const Array_2d<const TF>& tlay,
        const Array_2d<const TF>& tlev,
        const Array_1d<const TF>& tsfc,
        const Array_2d<const TF>& col_dry,
        const Array_3d<TF>& tau,
        const Source_func_lw_spectral& sources)
{
    const int nlay = static_cast<int>(play.extent(0));
    const int ncol = static_cast<int>(play.extent(1));

    const Col_gas col_gas = compute_col_gas(gas_concs, k.gas_names, plev, col_dry);

    const Interp_state state = interpolate(k, play, tlay, col_gas);

    // The surface is the layer at whichever end of the array is at higher pressure.
    const int sfc_lay = is_top_at_1(play) ? nlay - 1 : 0;

    // One g-point's Planck fraction, allocated once.
    Array_2d<TF> pfrac(Kokkos::view_alloc("pfrac", Kokkos::WithoutInitializing), nlay, ncol);

    const int ngpt = static_cast<int>(tau.extent(0));

    for (int igpt=0; igpt<ngpt; ++igpt)
    {
        compute_tau_lw(k, state, play, tlay, col_gas, igpt, slice_2d(tau, igpt), pfrac);
        compute_planck_source(
                k, tlay, tlev, tsfc, sfc_lay, igpt, sources.gpt(igpt), pfrac);
    }
}


void Gas_optics::gas_optics_sw(
        const Kdist_gas& k,
        const Gas_concs& gas_concs,
        const Array_2d<const TF>& play,
        const Array_2d<const TF>& plev,
        const Array_2d<const TF>& tlay,
        const Array_2d<const TF>& col_dry,
        const Array_3d<TF>& tau,
        const Array_3d<TF>& ssa)
{
    const Col_gas col_gas = compute_col_gas(gas_concs, k.gas_names, plev, col_dry);

    const Interp_state state = interpolate(k, play, tlay, col_gas);

    // Absorption, Rayleigh and their combination in one pass, as the solver does it.
    const int ngpt = static_cast<int>(tau.extent(0));

    for (int igpt=0; igpt<ngpt; ++igpt)
        compute_tau_sw(
                k, state, play, tlay, col_gas, igpt,
                slice_2d(tau, igpt), slice_2d(ssa, igpt), Array_map_2d<TF>());
}
