#pragma once

#include "types.h"


// The exponential integrals the longwave tracers need to turn the fluxes leaving a
// slab back into the source that slab must have.
namespace Exp_int
{
    // E1(x) for x > 0. Abramowitz and Stegun 5.1.53 below one, absolute error under
    // 2e-7, and 5.1.56 above, relative error under 5e-5. In the precision it is called
    // with: the slab fit below takes it in double.
    template<typename T>
    KOKKOS_INLINE_FUNCTION
    T exp_int_1(const T x)
    {
        if (x <= T(1.))
        {
            const T p = T(-0.57721566) + x*(T(0.99999193) + x*(T(-0.24991055)
                    + x*(T(0.05519968) + x*(T(-0.00976004) + x*T(0.00107857)))));
            return p - Kokkos::log(x);
        }

        const T num = x*x + T(2.334733)*x + T(0.250621);
        const T den = x*x + T(3.330657)*x + T(1.681534);
        return Kokkos::exp(-x)/x*num/den;
    }


    // E2, E3 and E4 at x >= 0, in double, from E1 by E_{n+1}(x) = (exp(-x) - x*E_n(x))/n.
    KOKKOS_INLINE_FUNCTION
    void exp_int_2_3_4(const double x, double& e2, double& e3, double& e4)
    {
        const double ex = Kokkos::exp(-x);
        const double xe1 = x > 0. ? x*exp_int_1<double>(x) : 0.;
        e2 = ex - xe1;
        e3 = 0.5*(ex - x*e2);
        e4 = (ex - x*e3)/3.;
    }


    // The exponential integrals at one optical depth from a face, which the layers on
    // either side of that depth share.
    struct Exp_ints
    {
        double x, e2, e3, e4;
    };

    KOKKOS_INLINE_FUNCTION
    Exp_ints exp_ints(const double x)
    {
        Exp_ints e;
        e.x = x;
        exp_int_2_3_4(x, e.e2, e.e3, e.e4);
        return e;
    }


    // Add one layer of a stack to two moments of what the stack emits out of its near
    // face: flux, the flux over pi, and mean, the radiance averaged over the cosine,
    // int_0^1 I(mu) dmu. The layer lies between optical depths a = near.x and
    // a + t = far.x from that face, with its source linear in optical depth from
    // b_near at its near edge to b_far at its far one. Over the layer these are the
    // integrals of B(x)*2*E2(x) and of B(x)*E1(x); with those of x*E2(x) and x*E1(x)
    // being -x*E3(x) - E4(x) and -x*E2(x) - E3(x), a layer at source b_near with
    // slope s adds
    //   flux: 2*b_near*(E3(a) - E3(a + t)) + 2*s*(E4(a) - E4(a + t) - t*E3(a + t))
    //   mean:   b_near*(E2(a) - E2(a + t)) +   s*(E3(a) - E3(a + t) - t*E2(a + t))
    // The slope terms cancel to order t^2 out of terms of order t, so a layer thinner
    // than 1e-6 is taken at its mean source instead, which is right to order t there.
    KOKKOS_INLINE_FUNCTION
    void add_layer_moments(
            const Exp_ints& near, const Exp_ints& far, const double b_near, const double b_far,
            double& flux, double& mean)
    {
        const double t = far.x - near.x;
        if (!(t > 0.))
            return;

        if (t < 1e-6)
        {
            const double b = 0.5*(b_near + b_far);
            flux += 2.*b*(near.e3 - far.e3);
            mean += b*(near.e2 - far.e2);
            return;
        }

        const double s = (b_far - b_near)/t;
        flux += 2.*b_near*(near.e3 - far.e3) + 2.*s*(near.e4 - far.e4 - t*far.e3);
        mean += b_near*(near.e2 - far.e2) + s*(near.e3 - far.e3 - t*far.e2);
    }


    // The source at the near and the far face of a homogeneous slab of absorption
    // optical depth tau, linear in height between them, that matches the two moments
    // add_layer_moments gives of what some stack of layers of the same total optical
    // depth emits out of its near face, and then sends target out of it.
    //
    // The flux sets how much leaves; the mean, which weights grazing angles more, sets
    // how much of it the cells beyond the face take: a thin cell of absorption optical
    // depth d there absorbs 2*pi*d times it. So with both right the slab sends out what
    // the stack does and puts it where the stack does. The slab gives
    //   flux = a_f*b_near + c_f*(b_far - b_near),  a_f = 1 - 2*E3,  c_f = 2*(1/3 - E4 - tau*E3)/tau
    //   mean = a_m*b_near + c_m*(b_far - b_near),  a_m = 1 - E2,    c_m = (1/2 - E3 - tau*E2)/tau
    // at tau, the layer terms above for a = 0. The c's cancel to order tau out of terms
    // of order one, so below tau = 1e-3 they are taken by their series, with
    // L = -ln(tau) - gamma: c_f = tau - 2*tau^2*(L/3 + 4/9), c_m = tau*(L/2 + 1/4).
    //
    // A fit that comes out with a negative source holds that face at zero and keeps
    // the flux, giving up the mean: it takes a stack whose optical depth lies almost
    // all at its far end. Both are then scaled to send target, which differs from the
    // flux of the stack only by what the caller's own solve of it adds, scattering
    // for one. A slab that absorbs nothing, or a stack that emits nothing, gets b_mean.
    KOKKOS_INLINE_FUNCTION
    void slab_moment_sources(
            const double tau, const double flux, const double mean, const TF target,
            const TF b_mean, TF& b_near, TF& b_far)
    {
        b_near = b_mean;
        b_far = b_mean;
        if (!(tau > 0. && flux > 0.))
            return;

        double e2, e3, e4;
        exp_int_2_3_4(tau, e2, e3, e4);

        const double ex = Kokkos::exp(-tau);
        const double e1x = tau*exp_int_1<double>(tau);
        const double a_f = -Kokkos::expm1(-tau) + tau*ex - tau*e1x;
        const double a_m = -Kokkos::expm1(-tau) + e1x;

        double c_f, c_m;
        if (tau < 1e-3)
        {
            const double l = -Kokkos::log(tau) - 0.5772156649015329;
            c_f = tau - 2.*tau*tau*(l/3. + 4./9.);
            c_m = tau*(0.5*l + 0.25);
        }
        else
        {
            c_f = 2.*(1./3. - e4 - tau*e3)/tau;
            c_m = (0.5 - e3 - tau*e2)/tau;
        }

        const double det = a_f*c_m - c_f*a_m;
        if (!(Kokkos::fabs(det) > 0.))
            return;

        double near = (flux*c_m - c_f*mean)/det;
        double far = near + (a_f*mean - a_m*flux)/det;

        if (far < 0.)
        {
            far = 0.;
            near = flux/(a_f - c_f);
        }
        if (near < 0.)
        {
            near = 0.;
            far = flux/c_f;
        }

        const double scale = double(target)/(M_PI*flux);
        b_near = TF(scale*near);
        b_far = TF(scale*far);
    }
}
