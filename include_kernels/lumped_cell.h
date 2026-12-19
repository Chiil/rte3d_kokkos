#pragma once

#include "exp_int.h"
#include "raytracer.h"
#include "raytracer_common.h"
#include "types.h"


// The box's top cell when it stands in for every layer above the box: what it emits and
// from which sources, shared by the forward and the backward longwave tracers, which
// lump the same air the same way.
namespace Lumped_cell
{
    struct Lump
    {
        TF tau = TF(0.);    // the summed absorption optical depth
        TF power = TF(0.);  // the summed tau*mean source, a quarter pi of the emission

        // The face sources the cell's emission is linear in height between, a pair per
        // direction: the downward emission's bottom and top, then the upward's. See
        // Raytracer::face_sources.
        TF b[4] = {TF(0.), TF(0.), TF(0.), TF(0.)};
    };


    // The lump of column icol: layers ktop = nz-1 upward, of nlay, in the caller's
    // own orientation.
    //
    // Without lump_dn and lump_up the cell is homogeneous at the optical-depth-weighted
    // mean source of the layers, which makes its emission their summed emission. With
    // them -- what those layers emit down out of their bottom and up out of their top,
    // from the caller's plane-parallel solve -- each direction gets a source linear in
    // height that matches two moments of what the layers themselves emit out of the
    // face that direction leaves through, the flux and the radiance averaged over the
    // cosine, and sends that flux out (Exp_int::slab_moment_sources). The flux is how
    // much leaves the face; the mean, which weights grazing angles, is how much of it
    // the cells beyond the face absorb. A source per direction constant in height gets
    // the first and not the second: it put the bottom face too dim at grazing angles,
    // and the four cells beneath a lump in the tests cooled 4 percent too much. The
    // layers' moments are those of their absorption alone, as a solve without
    // scattering would give them; what scattering changes enters through the scaling
    // to lump_dn and lump_up.
    KOKKOS_INLINE_FUNCTION
    Lump make(
            const Array_map_2d<const TF>& tau_gas, const Array_map_2d<const TF>& ssa_gas,
            const Array_map_2d<const TF>& tau_cld, const Array_map_2d<const TF>& ssa_cld,
            const bool clouds, const bool cld_scatters,
            const Array_map_2d<const TF>& lev_source,
            const Array_map_1d<const TF>& lump_dn, const Array_map_1d<const TF>& lump_up,
            const int nz, const int nlay, const bool top_at_1, const int icol)
    {
        const int ktop = nz - 1;
        Lump l;

        for (int k=ktop; k<nlay; ++k)
        {
            const int ilay = Raytracer::layer_of(k, nlay, top_at_1);
            const TF t = Rt_common::tau_abs(tau_gas, ssa_gas, tau_cld, ssa_cld, clouds, cld_scatters, ilay, icol);
            l.tau += t;
            l.power += t*Raytracer::mean_source(lev_source, ilay, icol);
        }

        // A cell that absorbs nothing emits nothing whatever its source; the bottom
        // layer's is as good as any.
        const TF b_mean = l.tau > TF(0.)
                ? l.power/l.tau
                : Raytracer::mean_source(lev_source, Raytracer::layer_of(ktop, nlay, top_at_1), icol);

        for (int i=0; i<4; ++i)
            l.b[i] = b_mean;

        if (lump_dn.size() == 0)
            return l;

        // The two moments out of the bottom face, the layers counted from there, and
        // out of the top face, counted from the top. Summed in double: the optical
        // depth from the face is a running sum over a hundred layers or more.
        double tau_sum = 0.;
        for (int k=ktop; k<nlay; ++k)
        {
            const int ilay = Raytracer::layer_of(k, nlay, top_at_1);
            tau_sum += Rt_common::tau_abs(tau_gas, ssa_gas, tau_cld, ssa_cld, clouds, cld_scatters, ilay, icol);
        }

        // Each face between two layers is at one depth from the bottom and another from
        // the top, and both layers read the exponential integrals there: carried over
        // from one layer to the next rather than evaluated twice.
        double flux_dn = 0., mean_dn = 0., flux_up = 0., mean_up = 0.;
        double a = 0.;
        Exp_int::Exp_ints lo_dn = Exp_int::exp_ints(0.);
        Exp_int::Exp_ints lo_up = Exp_int::exp_ints(tau_sum);
        for (int k=ktop; k<nlay; ++k)
        {
            const int ilay = Raytracer::layer_of(k, nlay, top_at_1);
            a += Rt_common::tau_abs(tau_gas, ssa_gas, tau_cld, ssa_cld, clouds, cld_scatters, ilay, icol);
            const double b_lo = lev_source(top_at_1 ? ilay + 1 : ilay, icol);
            const double b_hi = lev_source(top_at_1 ? ilay : ilay + 1, icol);

            const Exp_int::Exp_ints hi_dn = Exp_int::exp_ints(a);
            const Exp_int::Exp_ints hi_up = Exp_int::exp_ints(Kokkos::fmax(0., tau_sum - a));

            Exp_int::add_layer_moments(lo_dn, hi_dn, b_lo, b_hi, flux_dn, mean_dn);
            Exp_int::add_layer_moments(hi_up, lo_up, b_hi, b_lo, flux_up, mean_up);

            lo_dn = hi_dn;
            lo_up = hi_up;
        }

        // The downward emission leaves through the bottom, which is its near face; the
        // upward through the top.
        Exp_int::slab_moment_sources(tau_sum, flux_dn, mean_dn, lump_dn(icol), b_mean, l.b[0], l.b[1]);
        Exp_int::slab_moment_sources(tau_sum, flux_up, mean_up, lump_up(icol), b_mean, l.b[3], l.b[2]);

        return l;
    }
}
