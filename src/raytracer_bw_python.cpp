#include <array>
#include <optional>
#include <string>

#include <pybind11/stl.h>

#include "raytracer_bw.h"
#include "runtime.h"


namespace
{
    using Raytracer_bw::Camera;

    Array_2d<TF> optional_2d(const std::optional<Numpy::In<TF>>& a, const std::string& name)
    {
        if (!a.has_value())
            return Array_2d<TF>();

        return Numpy::to_device_2d<TF>(*a, name);
    }

    Array_1d<TF> optional_1d(const std::optional<Numpy::In<TF>>& a, const std::string& name)
    {
        if (!a.has_value())
            return Array_1d<TF>();

        return Numpy::to_device_1d<TF>(*a, name);
    }

    Array_map_2d<const TF> as_const_2d(const Array_2d<TF>& v)
    {
        return Array_map_2d<const TF>(v.data(), v.extent(0), v.extent(1));
    }

    Array_map_1d<const TF> as_const_1d(const Array_1d<TF>& v)
    {
        return Array_map_1d<const TF>(v.data(), v.extent(0));
    }

    int camera_type(const std::string& name)
    {
        if (name == "fisheye")
            return Raytracer_bw::Fisheye;
        if (name == "rectangular")
            return Raytracer_bw::Rectangular;
        if (name == "toa")
            return Raytracer_bw::Top_of_atmosphere;

        throw std::invalid_argument(
                "Unknown camera type '" + name + "': fisheye, rectangular or toa");
    }
}


void Raytracer_bw::init_python_bindings(py::module_& m)
{
    py::class_<Camera>(m, "Camera",
            "A camera for the backward ray tracers. type is 'fisheye', 'rectangular' or "
            "'toa'; the image is (ny, nx). position is (x, y, z) in metres from the box's "
            "origin, unused by 'toa'. yaw, pitch and roll in degrees turn the view axis "
            "from +x: yaw about the vertical, pitch down from the horizontal (90 is "
            "straight down), roll about the view axis. fov in degrees: out to the edge "
            "of a fisheye's circle twice over, or across a rectangular camera's wider "
            "side.")
        .def(py::init(
            [](const std::string& type, const int nx, const int ny,
               const std::array<TF, 3>& position,
               const TF yaw, const TF pitch, const TF roll, const TF fov)
            {
                return Camera::make(
                        camera_type(type), nx, ny,
                        Vector<TF>{position[0], position[1], position[2]},
                        yaw, pitch, roll, fov);
            }),
            py::arg("type"), py::arg("nx"), py::arg("ny"),
            py::arg("position") = std::array<TF, 3>{TF(0.), TF(0.), TF(0.)},
            py::arg("yaw") = TF(0.), py::arg("pitch") = TF(90.), py::arg("roll") = TF(0.),
            py::arg("fov") = TF(0.))
        .def_readonly("nx", &Camera::nx)
        .def_readonly("ny", &Camera::ny)
        .def_property_readonly("view_axis",
            [](const Camera& c)
            {
                return std::array<TF, 3>{c.mx.x, c.my.x, c.mz.x};
            });

    m.def("trace_rays_bw_lw",
        [](const Numpy::In<TF>& tau_gas, const Numpy::In<TF>& ssa_gas,
           const Numpy::In<TF>& lev_source, const Numpy::In<TF>& sfc_source,
           const Numpy::In<TF>& sfc_emis,
           const int nx, const int ny, const int nz,
           const TF dx, const TF dy, const Numpy::In<TF>& z_lev,
           const Camera& camera,
           const int photons_per_pixel,
           const std::optional<Numpy::In<TF>>& tau_cld,
           const std::optional<Numpy::In<TF>>& ssa_cld,
           const std::optional<Numpy::In<TF>>& asy_cld,
           const TF inc_dif,
           const std::optional<Numpy::In<TF>>& lump_dn,
           const std::optional<Numpy::In<TF>>& lump_up,
           const bool top_at_1,
           const int kn_x, const int kn_y, const int kn_z,
           const unsigned int seed) -> py::object
        {
            Runtime::get();

            const Grid grid = Grid::make(
                    nx, ny, nz, dx, dy, Numpy::to_vector<TF>(z_lev, "z_lev"),
                    kn_x, kn_y, kn_z);

            auto tau_gas_d = Numpy::to_device_2d<TF>(tau_gas, "tau_gas");
            auto ssa_gas_d = Numpy::to_device_2d<TF>(ssa_gas, "ssa_gas");
            auto lev_source_d = Numpy::to_device_2d<TF>(lev_source, "lev_source");
            auto sfc_source_d = Numpy::to_device_1d<TF>(sfc_source, "sfc_source");
            auto sfc_emis_d = Numpy::to_device_1d<TF>(sfc_emis, "sfc_emis");
            auto tau_cld_d = optional_2d(tau_cld, "tau_cld");
            auto ssa_cld_d = optional_2d(ssa_cld, "ssa_cld");
            auto asy_cld_d = optional_2d(asy_cld, "asy_cld");
            auto lump_dn_d = optional_1d(lump_dn, "lump_dn");
            auto lump_up_d = optional_1d(lump_up, "lump_up");

            const int nlay = static_cast<int>(tau_gas_d.extent(0));
            const int ncol = static_cast<int>(tau_gas_d.extent(1));

            if (ncol != grid.ncol())
                throw std::invalid_argument("tau_gas has " + std::to_string(ncol)
                        + " columns where the grid has " + std::to_string(grid.ncol()));
            if (nz > nlay)
                throw std::invalid_argument("The ray-tracing grid is deeper than the atmosphere");
            if (lev_source_d.extent(0) != std::size_t(nlay + 1)
                    || lev_source_d.extent(1) != std::size_t(ncol))
                throw std::invalid_argument("lev_source is (nlay+1, ncol)");
            if (lump_dn.has_value() != lump_up.has_value())
                throw std::invalid_argument("Give both lump_dn and lump_up, or neither");
            if (lump_dn.has_value()
                    && (lump_dn_d.extent(0) != std::size_t(ncol)
                        || lump_up_d.extent(0) != std::size_t(ncol)))
                throw std::invalid_argument("lump_dn and lump_up are (ncol)");

            Array_2d<TF> radiance("rt_bw_radiance", camera.ny, camera.nx);
            const auto scratch = Scratch::make(grid);

            trace_rays_lw(
                    grid, top_at_1, camera, photons_per_pixel, 0,
                    as_const_2d(tau_gas_d), as_const_2d(ssa_gas_d),
                    as_const_2d(tau_cld_d), as_const_2d(ssa_cld_d), as_const_2d(asy_cld_d),
                    as_const_2d(lev_source_d),
                    as_const_1d(sfc_source_d), as_const_1d(sfc_emis_d),
                    inc_dif,
                    as_const_1d(lump_dn_d), as_const_1d(lump_up_d),
                    radiance, scratch, seed);
            Kokkos::fence();

            return Numpy::from_device(radiance);
        },
        py::arg("tau_gas"), py::arg("ssa_gas"),
        py::arg("lev_source"), py::arg("sfc_source"), py::arg("sfc_emis"),
        py::arg("nx"), py::arg("ny"), py::arg("nz"),
        py::arg("dx"), py::arg("dy"), py::arg("z_lev"),
        py::arg("camera"),
        py::arg("photons_per_pixel") = 256,
        py::arg("tau_cld") = py::none(), py::arg("ssa_cld") = py::none(),
        py::arg("asy_cld") = py::none(),
        py::arg("inc_dif") = TF(0.),
        py::arg("lump_dn") = py::none(), py::arg("lump_up") = py::none(),
        py::arg("top_at_1") = false,
        py::arg("kn_x") = 0, py::arg("kn_y") = 0, py::arg("kn_z") = 0,
        py::arg("seed") = 0,
        "Trace one longwave g-point backward from a camera into a three-dimensional "
        "box. The inputs are those of trace_rays_lw: (nlay, ncol) optical properties "
        "and Planck sources with ncol = nx*ny, layers from nz-1 upward lumped into the "
        "top cell. Returns the radiance image, (camera.ny, camera.nx), in W/m2/sr.");

    m.def("trace_rays_bw_sw",
        [](const Numpy::In<TF>& tau_gas, const Numpy::In<TF>& ssa_gas,
           const Numpy::In<TF>& sfc_alb,
           const int nx, const int ny, const int nz,
           const TF dx, const TF dy, const Numpy::In<TF>& z_lev,
           const Camera& camera,
           const TF mu0, const TF azi, const TF inc_dir, const TF inc_dif,
           const int photons_per_pixel,
           const std::optional<Numpy::In<TF>>& tau_cld,
           const std::optional<Numpy::In<TF>>& ssa_cld,
           const std::optional<Numpy::In<TF>>& asy_cld,
           const std::optional<Numpy::In<int>>& sfc_type,
           const bool top_at_1,
           const int kn_x, const int kn_y, const int kn_z,
           const unsigned int seed,
           const TF q_estimate) -> py::object
        {
            Runtime::get();

            const Grid grid = Grid::make(
                    nx, ny, nz, dx, dy, Numpy::to_vector<TF>(z_lev, "z_lev"),
                    kn_x, kn_y, kn_z);

            auto tau_gas_d = Numpy::to_device_2d<TF>(tau_gas, "tau_gas");
            auto ssa_gas_d = Numpy::to_device_2d<TF>(ssa_gas, "ssa_gas");
            auto sfc_alb_d = Numpy::to_device_1d<TF>(sfc_alb, "sfc_alb");
            auto tau_cld_d = optional_2d(tau_cld, "tau_cld");
            auto ssa_cld_d = optional_2d(ssa_cld, "ssa_cld");
            auto asy_cld_d = optional_2d(asy_cld, "asy_cld");

            const int nlay = static_cast<int>(tau_gas_d.extent(0));
            const int ncol = static_cast<int>(tau_gas_d.extent(1));

            if (ncol != grid.ncol())
                throw std::invalid_argument("tau_gas has " + std::to_string(ncol)
                        + " columns where the grid has " + std::to_string(grid.ncol()));
            if (nz > nlay)
                throw std::invalid_argument("The ray-tracing grid is deeper than the atmosphere");

            const auto sfc_type_d = Raytracer::sfc_type_from_numpy(sfc_type, ncol);

            Array_2d<TF> radiance("rt_bw_radiance", camera.ny, camera.nx);
            const auto scratch = Scratch::make(grid);

            trace_rays_sw(
                    grid, top_at_1, camera, photons_per_pixel, 0,
                    as_const_2d(tau_gas_d), as_const_2d(ssa_gas_d),
                    as_const_2d(tau_cld_d), as_const_2d(ssa_cld_d), as_const_2d(asy_cld_d),
                    as_const_1d(sfc_alb_d),
                    Array_map_1d<const int>(sfc_type_d.data(), ncol),
                    mu0, azi, inc_dir, inc_dif,
                    radiance, scratch, seed, q_estimate);
            Kokkos::fence();

            return Numpy::from_device(radiance);
        },
        py::arg("tau_gas"), py::arg("ssa_gas"), py::arg("sfc_alb"),
        py::arg("nx"), py::arg("ny"), py::arg("nz"),
        py::arg("dx"), py::arg("dy"), py::arg("z_lev"),
        py::arg("camera"),
        py::arg("mu0"), py::arg("azi") = TF(0.),
        py::arg("inc_dir") = TF(1.), py::arg("inc_dif") = TF(0.),
        py::arg("photons_per_pixel") = 256,
        py::arg("tau_cld") = py::none(), py::arg("ssa_cld") = py::none(),
        py::arg("asy_cld") = py::none(),
        py::arg("sfc_type") = py::none(),
        py::arg("top_at_1") = false,
        py::arg("kn_x") = 0, py::arg("kn_y") = 0, py::arg("kn_z") = 0,
        py::arg("seed") = 0,
        py::arg("q_estimate") = q_estimate_default(),
        "Trace one shortwave g-point backward from a camera into a three-dimensional "
        "box. The inputs are those of trace_rays: (nlay, ncol) optical properties "
        "with ncol = nx*ny, layers from nz-1 upward lumped into the top cell; inc_dir "
        "is the direct irradiance on a horizontal plane, already times mu0. "
        "q_estimate is the roulette on the estimates of the sun and the sky, as a "
        "share of the radiance of a white surface under them; 0 turns it off. Returns "
        "the radiance image, (camera.ny, camera.nx), in W/m2/sr.");

    py::module_ xyz = m.def_submodule(
            "xyz", "The spectral helpers of the true-colour backward tracer (Raytracer_bw::Xyz).");

    xyz.def("cie", [](const double wv) { return Raytracer_bw::Xyz::cie(wv); },
            py::arg("wavelength"),
            "The CIE 1931 colour-matching functions x, y, z at a wavelength in nm, in the "
            "fits of Wyman et al. (2013).");

    xyz.def("planck_sun", &Raytracer_bw::Xyz::planck_sun, py::arg("wavelength"),
            "The 5778 K black-body spectral radiance [W/m2/sr/m] at a wavelength in m.");

    xyz.def("planck_sun_integral", &Raytracer_bw::Xyz::planck_sun_integral,
            py::arg("wv1"), py::arg("wv2"),
            "planck_sun integrated from wv1 to wv2 nm [W/m2/sr].");

    xyz.def("rayleigh_mean", &Raytracer_bw::Xyz::rayleigh_mean,
            py::arg("wv1"), py::arg("wv2"),
            "The mean Rayleigh cross-section of air from wv1 to wv2 nm [cm2], after "
            "Bodhaine et al. (1999).");

    xyz.def("irradiance", &Raytracer_bw::Xyz::irradiance,
            py::arg("wv1"), py::arg("wv2"),
            "x, y and z times planck_sun, integrated from wv1 to wv2 nm.");

    xyz.def("intervals",
        [](const Numpy::In<TF>& band_lims_wavenum, const int n_sub, const double min_share)
        {
            Runtime::get();
            const auto lims = Numpy::to_host_2d<TF>(band_lims_wavenum, "band_lims_wavenum");

            py::list out;
            for (const auto& iv : Raytracer_bw::Xyz::intervals(lims, n_sub, min_share))
            {
                py::dict d;
                d["band"] = iv.ibnd;
                d["wv1"] = iv.wv1;
                d["wv2"] = iv.wv2;
                d["planck_share"] = iv.planck_share;
                d["rayleigh"] = iv.rayleigh;
                d["xyz"] = iv.xyz;
                out.append(d);
            }
            return out;
        },
        py::arg("band_lims_wavenum"), py::arg("n_sub") = 3, py::arg("min_share") = 1.e-3,
        "The wavelength intervals the true-colour tracer traces, as dicts with band, "
        "wv1, wv2 (nm), planck_share, rayleigh (cm2) and xyz.");
}
