#pragma once

#include <limits>

#include "random.h"
#include "raytracer.h"
#include "types.h"


// What the shortwave and longwave photon walks have in common: vector arithmetic, the
// phase functions, the free-path sampling and the grid lookup.
//
// The two walks differ in where photons come from and what they score, not in how they
// move, so everything geometric lives here and both raytracer_kernels.h and
// raytracer_lw_kernels.h build on it. Ported from raytracer_functions.h in
// rte-rrtmgp-cpp, which the two reference kernels share in the same way.
namespace Rt_common
{
    using Raytracer::Count;
    using Raytracer::Optics_cell;
    using Raytracer::Vector;
    using Raytracer::Z_axis;

    KOKKOS_INLINE_FUNCTION constexpr TF eps() { return std::numeric_limits<TF>::epsilon(); }

    // Below this the photon weight is put through Russian roulette rather than
    // followed further. Iwabuchi (2006), and the reference's w_thres.
    KOKKOS_INLINE_FUNCTION constexpr TF w_thres() { return TF(0.5); }

    // The smallest vertical direction cosine a photon may travel at. A deviate of
    // exactly 0 or 0.5 -- in single precision about one draw in 2^24, so several times
    // in every call -- would otherwise send a photon off exactly horizontally, and such
    // a photon can never leave its layer: in clear-sky longwave nothing turns it, and
    // where k_abs/k_ext_null is below a rounding of one the weight never falls either.
    KOKKOS_INLINE_FUNCTION constexpr TF mu_min() { return TF(1.e-6); }

    // The most collisions and face crossings one photon may take. Ordinary photons
    // take hundreds to thousands; this only cuts off a walk that would not end, which
    // would otherwise hold the whole launch waiting on one thread.
    KOKKOS_INLINE_FUNCTION constexpr int max_events() { return 10000000; }

    // A vertical direction cosine kept at least mu_min() off the horizontal, on the
    // side its sign puts it, -0 included.
    KOKKOS_INLINE_FUNCTION
    TF off_horizontal(const TF mu)
    {
        return Kokkos::copysign(Kokkos::max(Kokkos::abs(mu), mu_min()), mu);
    }


    template<typename T> KOKKOS_INLINE_FUNCTION
    Vector<T> operator+(const Vector<T> a, const Vector<T> b)
    { return Vector<T>{a.x + b.x, a.y + b.y, a.z + b.z}; }

    template<typename T> KOKKOS_INLINE_FUNCTION
    Vector<T> operator-(const Vector<T> a, const Vector<T> b)
    { return Vector<T>{a.x - b.x, a.y - b.y, a.z - b.z}; }

    template<typename T> KOKKOS_INLINE_FUNCTION
    Vector<T> operator*(const T s, const Vector<T> v)
    { return Vector<T>{s*v.x, s*v.y, s*v.z}; }

    template<typename T> KOKKOS_INLINE_FUNCTION
    T dot(const Vector<T>& a, const Vector<T>& b)
    { return a.x*b.x + a.y*b.y + a.z*b.z; }

    template<typename T> KOKKOS_INLINE_FUNCTION
    Vector<T> cross(const Vector<T>& a, const Vector<T>& b)
    {
        return Vector<T>{a.y*b.z - a.z*b.y,
                         a.z*b.x - a.x*b.z,
                         a.x*b.y - a.y*b.x};
    }

    template<typename T> KOKKOS_INLINE_FUNCTION
    Vector<T> normalize(const Vector<T> v)
    {
        const T len = Kokkos::sqrt(dot(v, v));
        return Vector<T>{v.x/len, v.y/len, v.z/len};
    }


    // Cosine of the scattering angle for Rayleigh scattering, sampled by the cubic
    // solution of the phase function's cumulative distribution.
    KOKKOS_INLINE_FUNCTION
    TF rayleigh(const TF r)
    {
        const TF q = TF(4.)*r - TF(2.);
        const TF d = TF(1.) + q*q;
        const TF u = Kokkos::pow(-q + Kokkos::sqrt(d), TF(1./3.));
        return u - TF(1.)/u;
    }


    // The same for the Henyey-Greenstein phase function of asymmetry g, which stands
    // in for the cloud droplets' Mie phase function.
    KOKKOS_INLINE_FUNCTION
    TF henyey(const TF g, const TF r)
    {
        const TF a = (TF(1.) - g*g)*(TF(1.) - g*g);
        const TF b = TF(2.)*g*(TF(2.)*r*g + TF(1.) - g)*(TF(2.)*r*g + TF(1.) - g);
        const TF c = -g/TF(2.) - TF(1.)/(TF(2.)*g);
        return TF(-1.)*(a/b) - c;
    }


    // Add a weight into a photon count. Every score the walks make goes through here,
    // so that every one of them is in the fixed point that makes a trace reproducible.
    KOKKOS_INLINE_FUNCTION
    void score(Count* count, const TF w)
    {
        Kokkos::atomic_add(count, Raytracer::to_count(w));
    }


    // Optical depth to the next collision, from an exponential distribution.
    KOKKOS_INLINE_FUNCTION
    TF sample_tau(const TF r)
    {
        // The epsilon keeps the logarithm off zero.
        return TF(-1.)*Kokkos::log(-r + TF(1.) + eps());
    }


    // Which cell a coordinate falls in, clamped to the last one. Takes the reciprocal
    // of the cell size rather than the size itself: the walk asks this question at
    // every collision, and a multiplication is what a division would be lowered to
    // anyway, but only where the compiler can see the divisor is loop-invariant.
    // The cast rounds toward zero, which is the rounding this wants.
    KOKKOS_INLINE_FUNCTION
    int coord_to_index(const TF s, const TF ds_inv, const int ntot)
    {
        const int n = static_cast<int>(s*ds_inv);
        return n < ntot ? n : ntot - 1;
    }


    // A direction drawn from the cosine law about the vertical, which is what an
    // isotropically radiating horizontal surface emits and what a Lambertian one
    // reflects. sign is +1 for upward and -1 for downward.
    RTE3D_DEVICE_FUNCTION
    Vector<TF> cosine_direction(const TF sign, Rand::Rng& rng)
    {
        const TF mu = Kokkos::sqrt(rng());
        const TF azimuth = TF(2.*M_PI)*rng();
        const TF sin_theta = Kokkos::sqrt(TF(1.) - mu*mu + eps());

        return Vector<TF>{sin_theta*Kokkos::sin(azimuth),
                          sin_theta*Kokkos::cos(azimuth),
                          off_horizontal(sign*mu)};
    }


    // How a surface reflects, one per column. Lambertian reflects the albedo
    // diffusely; Specular is a flat water surface, mirroring the Fresnel reflectance
    // and absorbing the rest; Specular_lambertian adds the light that enters the water
    // and comes back out, a Lambertian albedo on the share Fresnel lets through. After
    // rte-rrtmgp-cpp #82.
    enum Surface_type : int { Lambertian = 0, Specular = 1, Specular_lambertian = 2 };

    // The refractive index of water relative to air.
    KOKKOS_INLINE_FUNCTION constexpr TF n_water() { return TF(1.34); }


    // The Fresnel reflectance of unpolarized light arriving at cosine cos_i on an
    // interface of relative refractive index n_rel, the mean of the s and p
    // polarizations. Light at normal incidence on water reflects 2%, at grazing all of it.
    KOKKOS_INLINE_FUNCTION
    TF fresnel_unpolarized(const TF cos_i, const TF n_rel)
    {
        const TF sin2_t = (TF(1.) - cos_i*cos_i) / (n_rel*n_rel);
        const TF cos_t = Kokkos::sqrt(Kokkos::max(TF(0.), TF(1.) - sin2_t));
        const TF rs = (cos_i - n_rel*cos_t) / (cos_i + n_rel*cos_t);
        const TF rp = (n_rel*cos_i - cos_t) / (n_rel*cos_i + cos_t);
        return TF(0.5)*(rs*rs + rp*rp);
    }


    // The specular and diffuse reflectance of a surface for a photon arriving at
    // cosine cos_i to the vertical.
    struct Surface_reflectance
    {
        TF spec;
        TF diff;
    };

    KOKKOS_INLINE_FUNCTION
    Surface_reflectance surface_reflectance(const int type, const TF albedo, const TF cos_i)
    {
        if (type == Lambertian)
            return {TF(0.), albedo};

        const TF r_spec = fresnel_unpolarized(cos_i, n_water());

        if (type == Specular)
            return {r_spec, TF(0.)};
        else
            return {r_spec, (TF(1.) - r_spec)*albedo};
    }


    // A direction cos_scat away from the old one, at a random azimuth about it.
    RTE3D_DEVICE_FUNCTION
    Vector<TF> scatter_direction(const Vector<TF>& direction, const TF cos_scat, Rand::Rng& rng)
    {
        const TF sin_scat = Kokkos::max(TF(0.), Kokkos::sqrt(TF(1.) - cos_scat*cos_scat + eps()));

        // Any vector not parallel to the direction will do to build the frame; take
        // the axis the direction leans on least.
        Vector<TF> t1{TF(0.), TF(0.), TF(0.)};
        if (Kokkos::abs(direction.x) < Kokkos::abs(direction.y))
        {
            if (Kokkos::abs(direction.x) < Kokkos::abs(direction.z))
                t1.x = TF(1.);
            else
                t1.z = TF(1.);
        }
        else
        {
            if (Kokkos::abs(direction.y) < Kokkos::abs(direction.z))
                t1.y = TF(1.);
            else
                t1.z = TF(1.);
        }

        t1 = normalize(t1 - dot(t1, direction)*direction);
        const Vector<TF> t2 = cross(direction, t1);

        const TF phi = TF(2.*M_PI)*rng();

        Vector<TF> scattered = cos_scat*direction + sin_scat*(Kokkos::sin(phi)*t1 + Kokkos::cos(phi)*t2);
        scattered.z = off_horizontal(scattered.z);

        return scattered;
    }


    // Which of the two scatterers deflected the photon: a cloud, which scatters as
    // Henyey-Greenstein with the asymmetry the RRTMGP tables give, or the gas, which
    // scatters by the Rayleigh law. The draw is over the scattering coefficients of
    // the cell.
    struct Scatterer
    {
        bool cloud;
        TF g;
    };

    // Below this a cloud scatters isotropically: Henyey-Greenstein divides by g.
    KOKKOS_INLINE_FUNCTION constexpr TF g_min() { return TF(1.e-6); }

    RTE3D_DEVICE_FUNCTION
    Scatterer pick_scatterer(const Optics_cell& optics, const TF k_sca_tot, Rand::Rng& rng)
    {
        const bool by_cloud = rng()*k_sca_tot < optics.k_sca_cld;
        return Scatterer{by_cloud, Kokkos::min(TF(1.) - eps(), optics.asy_cld)};
    }

    // The cosine of the angle a scatterer deflects by, drawn from its phase function.
    RTE3D_DEVICE_FUNCTION
    TF sample_cos_scat(const Scatterer& sc, Rand::Rng& rng)
    {
        return !sc.cloud ? rayleigh(rng())
                : (sc.g > g_min() ? henyey(sc.g, rng()) : TF(2.)*rng() - TF(1.));
    }

    // Both draws at once, for a walk that does not need to know which it was.
    RTE3D_DEVICE_FUNCTION
    TF sample_cos_scat(const Optics_cell& optics, const TF k_sca_tot, Rand::Rng& rng)
    {
        return sample_cos_scat(pick_scatterer(optics, k_sca_tot, rng), rng);
    }


    // The phase functions themselves, normalized to one over the sphere: the
    // probability per steradian of a deflection by an angle of cosine cos_angle. The
    // backward shortwave tracer needs the value, not only a draw, to estimate how
    // much sunlight a scattering event sends towards the camera.
    KOKKOS_INLINE_FUNCTION
    TF rayleigh_phase(const TF cos_angle)
    {
        return TF(3./(16.*M_PI))*(TF(1.) + cos_angle*cos_angle);
    }

    KOKKOS_INLINE_FUNCTION
    TF henyey_phase(const TF g, const TF cos_angle)
    {
        const TF denom = Kokkos::max(eps(), TF(1.) + g*g - TF(2.)*g*cos_angle);
        return TF(1./(4.*M_PI))*(TF(1.) - g*g)/(denom*Kokkos::sqrt(denom));
    }

    KOKKOS_INLINE_FUNCTION
    TF phase(const Scatterer& sc, const TF cos_angle)
    {
        return !sc.cloud ? rayleigh_phase(cos_angle)
                : (sc.g > g_min() ? henyey_phase(sc.g, cos_angle) : TF(1./(4.*M_PI)));
    }


    // The absorption optical depth of one layer, gas and cloud together. What a layer
    // emits is proportional to it: an isotropic emitter of absorption optical depth
    // tau_abs at Planck source B radiates 4*pi*tau_abs*B per unit area over the whole
    // sphere.
    KOKKOS_INLINE_FUNCTION
    TF tau_abs(
            const Array_map_2d<const TF>& tau_gas, const Array_map_2d<const TF>& ssa_gas,
            const Array_map_2d<const TF>& tau_cld, const Array_map_2d<const TF>& ssa_cld,
            const bool clouds, const bool cld_scatters, const int ilay, const int icol)
    {
        // An empty ssa_gas is a gas that does not scatter.
        const TF ssa = ssa_gas.size() > 0 ? ssa_gas(ilay, icol) : TF(0.);
        const TF gas = tau_gas(ilay, icol)*(TF(1.) - ssa);
        const TF cld = !clouds ? TF(0.)
                : (cld_scatters ? tau_cld(ilay, icol)*(TF(1.) - ssa_cld(ilay, icol))
                                : tau_cld(ilay, icol));

        return gas + cld;
    }
}
