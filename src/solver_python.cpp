#include <optional>

#include <pybind11/stl.h>

#include "cloud_optics.h"
#include "raytracer.h"
#include "raytracer_bw.h"
#include "raytracer_lw.h"
#include "runtime.h"
#include "solver.h"


namespace
{
    // An optional array argument. None becomes an empty View, which the solve reads as
    // "absent" throughout.
    Array_2d<TF> optional_2d(const std::optional<Numpy::In<TF>>& a, const std::string& name)
    {
        return a.has_value() ? Numpy::to_device_2d<TF>(*a, name) : Array_2d<TF>();
    }

    // The clouds as the caller gives them, uploaded, with room for one band's optical
    // properties. The solve computes them band by band inside the timed region, as
    // rte-rrtmgp-cpp's cloud optics runs inside its own.
    Solver::Cloud_input upload_clouds(
            const Cloud_optics* optics,
            const std::optional<Numpy::In<TF>>& clwp, const std::optional<Numpy::In<TF>>& ciwp,
            const std::optional<Numpy::In<TF>>& reliq, const std::optional<Numpy::In<TF>>& dgice,
            const bool two_stream, const bool delta_scale)
    {
        if (optics == nullptr)
            return Solver::Cloud_input();

        if (!(clwp.has_value() && ciwp.has_value() && reliq.has_value() && dgice.has_value()))
            throw std::invalid_argument("cloud_optics needs clwp, ciwp, reliq and dgice");

        return Solver::make_clouds(
                optics,
                Numpy::to_device_2d<TF>(*clwp, "clwp"),
                Numpy::to_device_2d<TF>(*ciwp, "ciwp"),
                Numpy::to_device_2d<TF>(*reliq, "reliq"),
                Numpy::to_device_2d<TF>(*dgice, "dgice"),
                two_stream, delta_scale);
    }

    // The duration of solve in seconds, fenced at both ends, with every input already
    // on the device and every output left there. That is the span rte-rrtmgp-cpp's
    // drivers time with CUDA events, so the two can be compared directly.
    template<typename F>
    double timed(F&& solve)
    {
        Kokkos::fence();
        Kokkos::Timer timer;
        solve();
        Kokkos::fence();
        return timer.seconds();
    }

    Solver::Fluxes_out fluxes_out(
            const int nlev, const int ncol, const int nbnd,
            const bool byband, const bool do_dir, const bool do_jacobian)
    {
        const auto no_init = Kokkos::WithoutInitializing;

        // The broadband totals are accumulated into, so the solve zeroes them; these
        // need no initialisation here.
        Solver::Fluxes_out f;
        f.up = Array_2d<TF>(Kokkos::view_alloc("flux_up", no_init), nlev, ncol);
        f.dn = Array_2d<TF>(Kokkos::view_alloc("flux_dn", no_init), nlev, ncol);

        if (do_dir)
            f.dir = Array_2d<TF>(Kokkos::view_alloc("flux_dir", no_init), nlev, ncol);
        if (do_jacobian)
            f.up_jac = Array_2d<TF>(Kokkos::view_alloc("flux_up_jac", no_init), nlev, ncol);

        if (byband)
        {
            f.up_byband = Array_3d<TF>(Kokkos::view_alloc("flux_up_byband", no_init), nbnd, nlev, ncol);
            f.dn_byband = Array_3d<TF>(Kokkos::view_alloc("flux_dn_byband", no_init), nbnd, nlev, ncol);

            if (do_dir)
                f.dir_byband = Array_3d<TF>(
                        Kokkos::view_alloc("flux_dir_byband", no_init), nbnd, nlev, ncol);
        }

        return f;
    }

    py::dict fluxes_dict(const Solver::Fluxes_out& f)
    {
        py::dict out;
        out["flux_up"] = Numpy::from_device(f.up);
        out["flux_dn"] = Numpy::from_device(f.dn);

        if (f.dir.size() > 0)
            out["flux_dir"] = Numpy::from_device(f.dir);
        if (f.up_jac.size() > 0)
            out["flux_up_jac"] = Numpy::from_device(f.up_jac);

        if (f.up_byband.size() > 0)
        {
            out["flux_up_byband"] = Numpy::from_device(f.up_byband);
            out["flux_dn_byband"] = Numpy::from_device(f.dn_byband);

            if (f.dir_byband.size() > 0)
                out["flux_dir_byband"] = Numpy::from_device(f.dir_byband);
        }

        return out;
    }
}


void Solver::init_python_bindings(py::module_& m)
{
    m.def("solve_lw",
        [](const Kdist_gas& k, const Gas_concs& gas_concs, const bool top_at_1,
           const Numpy::In<TF>& play, const Numpy::In<TF>& plev,
           const Numpy::In<TF>& tlay, const Numpy::In<TF>& tlev,
           const Numpy::In<TF>& tsfc,
           const Numpy::In<TF>& secants, const Numpy::In<TF>& weights,
           const Numpy::In<TF>& sfc_emis,
           const std::optional<Numpy::In<TF>>& inc_flux,
           const Cloud_optics* cloud_optics,
           const std::optional<Numpy::In<TF>>& clwp, const std::optional<Numpy::In<TF>>& ciwp,
           const std::optional<Numpy::In<TF>>& reliq, const std::optional<Numpy::In<TF>>& dgice,
           const bool delta_cloud,
           const std::optional<Numpy::In<TF>>& col_dry,
           const bool scattering,
           const bool byband, const bool jacobian,
           const int n_col_block) -> py::dict
        {
            Runtime::get();

            Solver::Atmosphere atm;
            atm.play = Numpy::to_device_2d<TF>(play, "play");
            atm.plev = Numpy::to_device_2d<TF>(plev, "plev");
            atm.tlay = Numpy::to_device_2d<TF>(tlay, "tlay");
            atm.tlev = Numpy::to_device_2d<TF>(tlev, "tlev");
            atm.tsfc = Numpy::to_device_1d<TF>(tsfc, "tsfc");
            atm.col_dry = optional_2d(col_dry, "col_dry");

            const int nlev = static_cast<int>(atm.plev.extent(0));
            const int ncol = static_cast<int>(atm.plev.extent(1));
            const int nbnd = static_cast<int>(k.band_lims_gpt.extent(0));

            // Without scattering the clouds only absorb; with it they are two-stream,
            // and delta_cloud then decides whether they are delta-scaled.
            const Solver::Cloud_input clouds = upload_clouds(
                    cloud_optics, clwp, ciwp, reliq, dgice, scattering, delta_cloud);

            const auto secants_d = Numpy::to_device_2d<TF>(secants, "secants");
            const auto weights_d = Numpy::to_device_1d<TF>(weights, "weights");
            const auto sfc_emis_d = Numpy::to_device_2d<TF>(sfc_emis, "sfc_emis");
            const auto inc_flux_d = optional_2d(inc_flux, "inc_flux");

            const auto fluxes = fluxes_out(nlev, ncol, nbnd, byband, false, jacobian);

            const double solve_time = timed([&]
            {
                Solver::solve_lw(
                        k, gas_concs, atm, top_at_1,
                        secants_d, weights_d, sfc_emis_d, inc_flux_d,
                        clouds, scattering, fluxes, n_col_block);
            });

            py::dict out = fluxes_dict(fluxes);
            out["solve_time"] = solve_time;
            return out;
        },
        py::arg("kdist"), py::arg("gas_concs"), py::arg("top_at_1"),
        py::arg("play"), py::arg("plev"), py::arg("tlay"), py::arg("tlev"), py::arg("tsfc"),
        py::arg("secants"), py::arg("weights"), py::arg("sfc_emis"),
        py::arg("inc_flux") = py::none(), py::arg("cloud_optics") = py::none(),
        py::arg("clwp") = py::none(), py::arg("ciwp") = py::none(),
        py::arg("reliq") = py::none(), py::arg("dgice") = py::none(),
        py::arg("delta_cloud") = true,
        py::arg("col_dry") = py::none(), py::arg("scattering") = false,
        py::arg("byband") = false, py::arg("jacobian") = false,
        py::arg("n_col_block") = 0,
        "Longwave gas optics, clouds and transport, one g-point at a time. Nothing "
        "allocated here carries a g-point dimension. secants is (nmus, ncol) and "
        "sfc_emis (ngpt, ncol), either extent of which may be 1 to broadcast. "
        "Clouds, if cloud_optics is given, come from clwp, ciwp, reliq and dgice, "
        "(nlay, ncol) each, and cloud_optics must be a -bnd table. Returns a dict "
        "with flux_up and flux_dn, plus flux_up_byband / "
        "flux_dn_byband when byband, flux_up_jac when jacobian, and solve_time. "
        "scattering solves with the two-stream solver instead of the quadrature, "
        "and the clouds then scatter too, delta-scaled if delta_cloud; it has no "
        "Jacobian. n_col_block solves that many columns at a time, which bounds the "
        "working memory and leaves the answer bit for bit the same; 0 is all at once. "
        "solve_time is the device time of the clouds, gas optics and transport, in "
        "seconds, without the copies to and from numpy.");

    m.def("solve_sw",
        [](const Kdist_gas& k, const Gas_concs& gas_concs, const bool top_at_1,
           const Numpy::In<TF>& play, const Numpy::In<TF>& plev, const Numpy::In<TF>& tlay,
           const Numpy::In<TF>& mu0,
           const Numpy::In<TF>& sfc_alb_dir, const Numpy::In<TF>& sfc_alb_dif,
           const Numpy::In<TF>& inc_flux_dir,
           const std::optional<Numpy::In<TF>>& inc_flux_dif,
           const Cloud_optics* cloud_optics,
           const std::optional<Numpy::In<TF>>& clwp, const std::optional<Numpy::In<TF>>& ciwp,
           const std::optional<Numpy::In<TF>>& reliq, const std::optional<Numpy::In<TF>>& dgice,
           const bool delta_cloud,
           const std::optional<Numpy::In<TF>>& col_dry,
           const bool byband,
           const int n_col_block) -> py::dict
        {
            Runtime::get();

            Solver::Atmosphere atm;
            atm.play = Numpy::to_device_2d<TF>(play, "play");
            atm.plev = Numpy::to_device_2d<TF>(plev, "plev");
            atm.tlay = Numpy::to_device_2d<TF>(tlay, "tlay");
            atm.col_dry = optional_2d(col_dry, "col_dry");

            const int nlev = static_cast<int>(atm.plev.extent(0));
            const int ncol = static_cast<int>(atm.plev.extent(1));
            const int nbnd = static_cast<int>(k.band_lims_gpt.extent(0));

            const Solver::Cloud_input clouds = upload_clouds(
                    cloud_optics, clwp, ciwp, reliq, dgice, true, delta_cloud);

            const auto mu0_d = Numpy::to_device_2d<TF>(mu0, "mu0");
            const auto sfc_alb_dir_d = Numpy::to_device_2d<TF>(sfc_alb_dir, "sfc_alb_dir");
            const auto sfc_alb_dif_d = Numpy::to_device_2d<TF>(sfc_alb_dif, "sfc_alb_dif");
            const auto inc_flux_dir_d =
                    Numpy::to_device_2d<TF>(inc_flux_dir, "inc_flux_dir");
            const auto inc_flux_dif_d = optional_2d(inc_flux_dif, "inc_flux_dif");

            const auto fluxes = fluxes_out(nlev, ncol, nbnd, byband, true, false);

            const double solve_time = timed([&]
            {
                Solver::solve_sw(
                        k, gas_concs, atm, top_at_1,
                        mu0_d, sfc_alb_dir_d, sfc_alb_dif_d, inc_flux_dir_d, inc_flux_dif_d,
                        clouds, fluxes, n_col_block);
            });

            py::dict out = fluxes_dict(fluxes);
            out["solve_time"] = solve_time;
            return out;
        },
        py::arg("kdist"), py::arg("gas_concs"), py::arg("top_at_1"),
        py::arg("play"), py::arg("plev"), py::arg("tlay"), py::arg("mu0"),
        py::arg("sfc_alb_dir"), py::arg("sfc_alb_dif"), py::arg("inc_flux_dir"),
        py::arg("inc_flux_dif") = py::none(),
        py::arg("cloud_optics") = py::none(),
        py::arg("clwp") = py::none(), py::arg("ciwp") = py::none(),
        py::arg("reliq") = py::none(), py::arg("dgice") = py::none(),
        py::arg("delta_cloud") = true,
        py::arg("col_dry") = py::none(),
        py::arg("byband") = false,
        py::arg("n_col_block") = 0,
        "Shortwave gas optics, clouds and transport, one g-point at a time. mu0 is "
        "(nlay, ncol); the boundary conditions are (ngpt, ncol), either extent of "
        "which may be 1 to broadcast. Clouds come from clwp, ciwp, reliq and dgice "
        "as for solve_lw, delta-scaled if delta_cloud. "
        "Returns a dict with flux_up, flux_dn and flux_dir, plus the by-band totals "
        "when byband, and solve_time. "
        "solve_time is the device time of the clouds, gas optics and transport, in "
        "seconds, without the copies to and from numpy.");


    m.def("solve_lw_rt",
        [](const Kdist_gas& k, const Gas_concs& gas_concs, const bool top_at_1,
           const Numpy::In<TF>& play, const Numpy::In<TF>& plev,
           const Numpy::In<TF>& tlay, const Numpy::In<TF>& tlev,
           const Numpy::In<TF>& tsfc, const Numpy::In<TF>& sfc_emis,
           const Numpy::In<TF>& secants, const Numpy::In<TF>& weights,
           const TF min_mfp_grid_ratio,
           const int nx, const int ny, const int nz,
           const TF dx, const TF dy, const Numpy::In<TF>& z_lev,
           const int photons_per_pixel, const bool independent_column,
           const Cloud_optics* cloud_optics,
           const std::optional<Numpy::In<TF>>& clwp, const std::optional<Numpy::In<TF>>& ciwp,
           const std::optional<Numpy::In<TF>>& reliq, const std::optional<Numpy::In<TF>>& dgice,
           const bool delta_cloud,
           const std::optional<Numpy::In<TF>>& col_dry,
           const bool scattering,
           const int kn_x, const int kn_y, const int kn_z,
           const unsigned int seed,
           const int n_col_block,
           const int n_lump_angles) -> py::dict
        {
            Runtime::get();

            Solver::Atmosphere atm;
            atm.play = Numpy::to_device_2d<TF>(play, "play");
            atm.plev = Numpy::to_device_2d<TF>(plev, "plev");
            atm.tlay = Numpy::to_device_2d<TF>(tlay, "tlay");
            atm.tlev = Numpy::to_device_2d<TF>(tlev, "tlev");
            atm.tsfc = Numpy::to_device_1d<TF>(tsfc, "tsfc");
            atm.col_dry = optional_2d(col_dry, "col_dry");

            const Raytracer_lw::Grid grid = Raytracer_lw::Grid::make(
                    nx, ny, nz, dx, dy, Numpy::to_vector<TF>(z_lev, "z_lev"),
                    kn_x, kn_y, kn_z);

            const int nlay = static_cast<int>(atm.play.extent(0));
            const int ncol = static_cast<int>(atm.play.extent(1));

            if (ncol != grid.ncol())
                throw std::invalid_argument("The atmosphere has " + std::to_string(ncol)
                        + " columns where the grid has " + std::to_string(grid.ncol()));
            if (nz > nlay)
                throw std::invalid_argument("The ray-tracing grid is deeper than the atmosphere");

            const Solver::Cloud_input clouds = upload_clouds(
                    cloud_optics, clwp, ciwp, reliq, dgice, scattering, delta_cloud);

            const auto sfc_emis_d = Numpy::to_device_2d<TF>(sfc_emis, "sfc_emis");
            const auto secants_d = Numpy::to_device_2d<TF>(secants, "secants");
            const auto weights_d = Numpy::to_device_1d<TF>(weights, "weights");

            const auto fluxes = Raytracer_lw::Fluxes_lw::make(grid);

            int traced = 0;
            const double solve_time = timed([&]
            {
                traced = Solver::solve_lw_rt(
                        k, gas_concs, atm, top_at_1, grid,
                        photons_per_pixel, independent_column,
                        sfc_emis_d, secants_d, weights_d,
                        min_mfp_grid_ratio, clouds, scattering,
                        fluxes, seed, n_col_block, n_lump_angles);
            });

            py::dict out;
            // Named as rte-rrtmgp-cpp names them in its own output, so that a run
            // here and a run of test_rte_rrtmgp_rt can be compared variable for
            // variable. Its "abs" is this net flux, not gross absorption.
            out["rt_lw_flux_toa_dn"] = Numpy::from_device(fluxes.toa_dn);
            out["rt_lw_flux_toa_up"] = Numpy::from_device(fluxes.toa_up);
            out["rt_lw_flux_tod_dn"] = Numpy::from_device(fluxes.tod_dn);
            out["rt_lw_flux_tod_up"] = Numpy::from_device(fluxes.tod_up);
            out["rt_lw_flux_sfc_dn"] = Numpy::from_device(fluxes.sfc_dn);
            out["rt_lw_flux_sfc_up"] = Numpy::from_device(fluxes.sfc_up);
            out["rt_lw_flux_abs"] = Numpy::from_device(fluxes.flux_net);
            out["n_gpt_traced"] = traced;
            out["solve_time"] = solve_time;

            return out;
        },
        py::arg("kdist"), py::arg("gas_concs"), py::arg("top_at_1"),
        py::arg("play"), py::arg("plev"), py::arg("tlay"), py::arg("tlev"),
        py::arg("tsfc"), py::arg("sfc_emis"),
        py::arg("secants"), py::arg("weights"),
        py::arg("min_mfp_grid_ratio") = TF(0.),
        py::arg("nx"), py::arg("ny"), py::arg("nz"),
        py::arg("dx"), py::arg("dy"), py::arg("z_lev"),
        py::arg("photons_per_pixel") = 256, py::arg("independent_column") = false,
        py::arg("cloud_optics") = py::none(),
        py::arg("clwp") = py::none(), py::arg("ciwp") = py::none(),
        py::arg("reliq") = py::none(), py::arg("dgice") = py::none(),
        py::arg("delta_cloud") = true,
        py::arg("col_dry") = py::none(),
        py::arg("scattering") = false,
        py::arg("kn_x") = 0, py::arg("kn_y") = 0, py::arg("kn_z") = 0,
        py::arg("seed") = 0,
        py::arg("n_col_block") = 0,
        py::arg("n_lump_angles") = 0,
        "n_lump_angles > 0 solves the air lumped into the top cell with that many Gauss angles instead of secants and weights. "
        "seed picks the photon paths; pass a new one for every call on the same scene, or the Monte Carlo noise repeats. "
        "Longwave gas optics, Planck sources, clouds and the Monte Carlo ray tracer, "
        "one g-point at a time. The columns are the tracer's horizontal grid, "
        "ncol = nx*ny with the column index i + j*nx, and layers from nz-1 upward are "
        "lumped into the top cell, their emission included. sfc_emis is (ngpt, ncol), "
        "either extent of which may be 1. "
        "Clouds come from clwp, ciwp, reliq and dgice as for solve_lw; without "
        "scattering they only absorb. "
        "Returns a dict of the surface and top-of-domain fluxes, (ncol) each, and "
        "rt_lw_flux_abs, the absorbed minus emitted flux per unit height, "
        "(nz, ncol) -- the names are rte-rrtmgp-cpp's own -- plus n_gpt_traced, how "
        "many g-points were actually traced, and solve_time. min_mfp_grid_ratio skips "
        "the g-points whose gas is opaque within a grid cell and solves those "
        "plane-parallel instead, which is what secants and weights are for; zero "
        "traces everything. "
        "solve_time is the device time of the clouds, gas optics and transport, in "
        "seconds, without the copies to and from numpy.");


    m.def("solve_sw_rt",
        [](const Kdist_gas& k, const Gas_concs& gas_concs, const bool top_at_1,
           const Numpy::In<TF>& play, const Numpy::In<TF>& plev, const Numpy::In<TF>& tlay,
           const TF mu0, const TF azi,
           const Numpy::In<TF>& sfc_alb_dir, const Numpy::In<TF>& toa_src,
           const int nx, const int ny, const int nz,
           const TF dx, const TF dy, const Numpy::In<TF>& z_lev,
           const int photons_per_pixel, const bool independent_column,
           const Cloud_optics* cloud_optics,
           const std::optional<Numpy::In<TF>>& clwp, const std::optional<Numpy::In<TF>>& ciwp,
           const std::optional<Numpy::In<TF>>& reliq, const std::optional<Numpy::In<TF>>& dgice,
           const bool delta_cloud,
           const std::optional<Numpy::In<TF>>& col_dry,
           const int kn_x, const int kn_y, const int kn_z,
           const unsigned int seed,
           const std::optional<Numpy::In<int>>& sfc_type,
           const int n_col_block) -> py::dict
        {
            Runtime::get();

            Solver::Atmosphere atm;
            atm.play = Numpy::to_device_2d<TF>(play, "play");
            atm.plev = Numpy::to_device_2d<TF>(plev, "plev");
            atm.tlay = Numpy::to_device_2d<TF>(tlay, "tlay");
            atm.col_dry = optional_2d(col_dry, "col_dry");

            const Raytracer::Grid grid = Raytracer::Grid::make(
                    nx, ny, nz, dx, dy, Numpy::to_vector<TF>(z_lev, "z_lev"),
                    kn_x, kn_y, kn_z);

            const int nlay = static_cast<int>(atm.play.extent(0));
            const int ncol = static_cast<int>(atm.play.extent(1));

            if (ncol != grid.ncol())
                throw std::invalid_argument("The atmosphere has " + std::to_string(ncol)
                        + " columns where the grid has " + std::to_string(grid.ncol()));
            if (nz > nlay)
                throw std::invalid_argument("The ray-tracing grid is deeper than the atmosphere");

            const Solver::Cloud_input clouds = upload_clouds(
                    cloud_optics, clwp, ciwp, reliq, dgice, true, delta_cloud);

            const auto toa_src_h = Numpy::to_host_1d<TF>(toa_src, "toa_src");
            const auto sfc_alb_dir_d = Numpy::to_device_2d<TF>(sfc_alb_dir, "sfc_alb_dir");
            const auto sfc_type_d = Raytracer::sfc_type_from_numpy(sfc_type, ncol);

            const auto fluxes = Raytracer::Fluxes_rt::make(grid);

            const double solve_time = timed([&]
            {
                Solver::solve_sw_rt(
                        k, gas_concs, atm, top_at_1, grid,
                        photons_per_pixel, independent_column, mu0, azi,
                        toa_src_h, sfc_alb_dir_d, sfc_type_d, clouds, fluxes, seed,
                        n_col_block);
            });

            py::dict out;
            out["rt_flux_toa_dn"] = Numpy::from_device(fluxes.toa_dn);
            out["rt_flux_toa_up"] = Numpy::from_device(fluxes.toa_up);
            out["rt_flux_tod_dn"] = Numpy::from_device(fluxes.tod_dn);
            out["rt_flux_tod_up"] = Numpy::from_device(fluxes.tod_up);
            out["rt_flux_sfc_dir"] = Numpy::from_device(fluxes.sfc_dir);
            out["rt_flux_sfc_dif"] = Numpy::from_device(fluxes.sfc_dif);
            out["rt_flux_sfc_up"] = Numpy::from_device(fluxes.sfc_up);
            out["rt_flux_abs_dir"] = Numpy::from_device(fluxes.abs_dir);
            out["rt_flux_abs_dif"] = Numpy::from_device(fluxes.abs_dif);
            out["solve_time"] = solve_time;

            return out;
        },
        py::arg("kdist"), py::arg("gas_concs"), py::arg("top_at_1"),
        py::arg("play"), py::arg("plev"), py::arg("tlay"),
        py::arg("mu0"), py::arg("azi"),
        py::arg("sfc_alb_dir"), py::arg("toa_src"),
        py::arg("nx"), py::arg("ny"), py::arg("nz"),
        py::arg("dx"), py::arg("dy"), py::arg("z_lev"),
        py::arg("photons_per_pixel") = 256, py::arg("independent_column") = false,
        py::arg("cloud_optics") = py::none(),
        py::arg("clwp") = py::none(), py::arg("ciwp") = py::none(),
        py::arg("reliq") = py::none(), py::arg("dgice") = py::none(),
        py::arg("delta_cloud") = true,
        py::arg("col_dry") = py::none(),
        py::arg("kn_x") = 0, py::arg("kn_y") = 0, py::arg("kn_z") = 0,
        py::arg("seed") = 0,
        py::arg("sfc_type") = py::none(),
        py::arg("n_col_block") = 0,
        "seed picks the photon paths; pass a new one for every call on the same scene, or the Monte Carlo noise repeats. "
        "Shortwave gas optics, clouds and the Monte Carlo ray tracer, one g-point at a "
        "time. The columns are the tracer's horizontal grid, ncol = nx*ny with the "
        "column index i + j*nx, and layers from nz-1 upward are lumped into the top "
        "cell. The sun is one direction for the whole domain; toa_src is (ngpt) and "
        "sfc_alb_dir (ngpt, ncol), either extent of which may be 1, with sfc_type "
        "(ncol) as for trace_rays. Returns a "
        "dict of the surface and top-of-domain fluxes, (ncol) each, the absorbed flux per unit height, (nz, ncol), and "
        "solve_time. Clouds come from clwp, ciwp, reliq and dgice as for solve_sw. "
        "solve_time is the device time of the clouds, gas optics and transport, in "
        "seconds, without the copies to and from numpy.");

    m.def("solve_sw_bw",
        [](const Kdist_gas& k, const Gas_concs& gas_concs, const bool top_at_1,
           const Numpy::In<TF>& play, const Numpy::In<TF>& plev, const Numpy::In<TF>& tlay,
           const TF mu0, const TF azi,
           const Numpy::In<TF>& sfc_alb_dir, const Numpy::In<TF>& toa_src,
           const int nx, const int ny, const int nz,
           const TF dx, const TF dy, const Numpy::In<TF>& z_lev,
           const Raytracer_bw::Camera& camera,
           const int photons_per_pixel,
           const Cloud_optics* cloud_optics,
           const std::optional<Numpy::In<TF>>& clwp, const std::optional<Numpy::In<TF>>& ciwp,
           const std::optional<Numpy::In<TF>>& reliq, const std::optional<Numpy::In<TF>>& dgice,
           const bool delta_cloud,
           const std::optional<Numpy::In<TF>>& col_dry,
           const int kn_x, const int kn_y, const int kn_z,
           const unsigned int seed,
           const std::optional<Numpy::In<int>>& sfc_type,
           const int n_col_block,
           const TF q_estimate) -> py::dict
        {
            Runtime::get();

            Solver::Atmosphere atm;
            atm.play = Numpy::to_device_2d<TF>(play, "play");
            atm.plev = Numpy::to_device_2d<TF>(plev, "plev");
            atm.tlay = Numpy::to_device_2d<TF>(tlay, "tlay");
            atm.col_dry = optional_2d(col_dry, "col_dry");

            const Raytracer::Grid grid = Raytracer::Grid::make(
                    nx, ny, nz, dx, dy, Numpy::to_vector<TF>(z_lev, "z_lev"),
                    kn_x, kn_y, kn_z);

            const int nlay = static_cast<int>(atm.play.extent(0));
            const int ncol = static_cast<int>(atm.play.extent(1));

            if (ncol != grid.ncol())
                throw std::invalid_argument("The atmosphere has " + std::to_string(ncol)
                        + " columns where the grid has " + std::to_string(grid.ncol()));
            if (nz > nlay)
                throw std::invalid_argument("The ray-tracing grid is deeper than the atmosphere");

            const Solver::Cloud_input clouds = upload_clouds(
                    cloud_optics, clwp, ciwp, reliq, dgice, true, delta_cloud);

            const auto toa_src_h = Numpy::to_host_1d<TF>(toa_src, "toa_src");
            const auto sfc_alb_dir_d = Numpy::to_device_2d<TF>(sfc_alb_dir, "sfc_alb_dir");
            const auto sfc_type_d = Raytracer::sfc_type_from_numpy(sfc_type, ncol);

            Array_2d<TF> radiance("sw_radiance", camera.ny, camera.nx);

            const double solve_time = timed([&]
            {
                Solver::solve_sw_bw(
                        k, gas_concs, atm, top_at_1, grid, camera, photons_per_pixel,
                        mu0, azi, toa_src_h, sfc_alb_dir_d, sfc_type_d, clouds,
                        radiance, seed, n_col_block, q_estimate);
            });

            py::dict out;
            out["sw_radiance"] = Numpy::from_device(radiance);
            out["solve_time"] = solve_time;

            return out;
        },
        py::arg("kdist"), py::arg("gas_concs"), py::arg("top_at_1"),
        py::arg("play"), py::arg("plev"), py::arg("tlay"),
        py::arg("mu0"), py::arg("azi"),
        py::arg("sfc_alb_dir"), py::arg("toa_src"),
        py::arg("nx"), py::arg("ny"), py::arg("nz"),
        py::arg("dx"), py::arg("dy"), py::arg("z_lev"),
        py::arg("camera"),
        py::arg("photons_per_pixel") = 256,
        py::arg("cloud_optics") = py::none(),
        py::arg("clwp") = py::none(), py::arg("ciwp") = py::none(),
        py::arg("reliq") = py::none(), py::arg("dgice") = py::none(),
        py::arg("delta_cloud") = true,
        py::arg("col_dry") = py::none(),
        py::arg("kn_x") = 0, py::arg("kn_y") = 0, py::arg("kn_z") = 0,
        py::arg("seed") = 0,
        py::arg("sfc_type") = py::none(),
        py::arg("n_col_block") = 0,
        py::arg("q_estimate") = Raytracer_bw::q_estimate_default(),
        "Shortwave gas optics, clouds and the backward ray tracer, one g-point at a "
        "time: a radiance image of the box from camera, summed over the spectrum, in "
        "W/m2/sr. The inputs are those of solve_sw_rt, and q_estimate is that of "
        "trace_rays_bw_sw. Returns a dict with sw_radiance, (camera.ny, camera.nx), "
        "and solve_time.");


    m.def("solve_sw_bw_xyz",
        [](const Kdist_gas& k, const Gas_concs& gas_concs, const bool top_at_1,
           const Numpy::In<TF>& play, const Numpy::In<TF>& plev, const Numpy::In<TF>& tlay,
           const TF mu0, const TF azi,
           const Numpy::In<TF>& sfc_alb_dir, const Numpy::In<TF>& toa_src,
           const Numpy::In<TF>& band_lims_wavenum,
           const int nx, const int ny, const int nz,
           const TF dx, const TF dy, const Numpy::In<TF>& z_lev,
           const Raytracer_bw::Camera& camera,
           const int photons_per_pixel,
           const Cloud_optics* cloud_optics,
           const std::optional<Numpy::In<TF>>& clwp, const std::optional<Numpy::In<TF>>& ciwp,
           const std::optional<Numpy::In<TF>>& reliq, const std::optional<Numpy::In<TF>>& dgice,
           const bool delta_cloud,
           const std::optional<Numpy::In<TF>>& col_dry,
           const int kn_x, const int kn_y, const int kn_z,
           const unsigned int seed,
           const std::optional<Numpy::In<int>>& sfc_type,
           const int n_col_block,
           const int n_sub,
           const TF q_estimate) -> py::dict
        {
            Runtime::get();

            Solver::Atmosphere atm;
            atm.play = Numpy::to_device_2d<TF>(play, "play");
            atm.plev = Numpy::to_device_2d<TF>(plev, "plev");
            atm.tlay = Numpy::to_device_2d<TF>(tlay, "tlay");
            atm.col_dry = optional_2d(col_dry, "col_dry");

            const Raytracer::Grid grid = Raytracer::Grid::make(
                    nx, ny, nz, dx, dy, Numpy::to_vector<TF>(z_lev, "z_lev"),
                    kn_x, kn_y, kn_z);

            const int nlay = static_cast<int>(atm.play.extent(0));
            const int ncol = static_cast<int>(atm.play.extent(1));

            if (ncol != grid.ncol())
                throw std::invalid_argument("The atmosphere has " + std::to_string(ncol)
                        + " columns where the grid has " + std::to_string(grid.ncol()));
            if (nz > nlay)
                throw std::invalid_argument("The ray-tracing grid is deeper than the atmosphere");

            const Solver::Cloud_input clouds = upload_clouds(
                    cloud_optics, clwp, ciwp, reliq, dgice, true, delta_cloud);

            const auto toa_src_h = Numpy::to_host_1d<TF>(toa_src, "toa_src");
            const auto sfc_alb_dir_d = Numpy::to_device_2d<TF>(sfc_alb_dir, "sfc_alb_dir");
            const auto sfc_type_d = Raytracer::sfc_type_from_numpy(sfc_type, ncol);

            const auto band_lims_h = Numpy::to_host_2d<TF>(band_lims_wavenum, "band_lims_wavenum");

            Array_3d<TF> xyz("xyz", 3, camera.ny, camera.nx);

            const double solve_time = timed([&]
            {
                Solver::solve_sw_bw_xyz(
                        k, gas_concs, atm, top_at_1, grid, camera, photons_per_pixel,
                        mu0, azi, toa_src_h, band_lims_h, sfc_alb_dir_d, sfc_type_d,
                        clouds, xyz, n_sub, seed, n_col_block, q_estimate);
            });

            py::dict out;
            out["xyz"] = Numpy::from_device(xyz);
            out["solve_time"] = solve_time;

            return out;
        },
        py::arg("kdist"), py::arg("gas_concs"), py::arg("top_at_1"),
        py::arg("play"), py::arg("plev"), py::arg("tlay"),
        py::arg("mu0"), py::arg("azi"),
        py::arg("sfc_alb_dir"), py::arg("toa_src"),
        py::arg("band_lims_wavenum"),
        py::arg("nx"), py::arg("ny"), py::arg("nz"),
        py::arg("dx"), py::arg("dy"), py::arg("z_lev"),
        py::arg("camera"),
        py::arg("photons_per_pixel") = 256,
        py::arg("cloud_optics") = py::none(),
        py::arg("clwp") = py::none(), py::arg("ciwp") = py::none(),
        py::arg("reliq") = py::none(), py::arg("dgice") = py::none(),
        py::arg("delta_cloud") = true,
        py::arg("col_dry") = py::none(),
        py::arg("kn_x") = 0, py::arg("kn_y") = 0, py::arg("kn_z") = 0,
        py::arg("seed") = 0,
        py::arg("sfc_type") = py::none(),
        py::arg("n_col_block") = 0,
        py::arg("n_sub") = 3,
        py::arg("q_estimate") = Raytracer_bw::q_estimate_default(),
        "True colour from the backward ray tracer: X, Y and Z images of the box from "
        "camera, after solve_gpu_xyz in rte-rrtmgp-cpp. Only the bands that carry "
        "colour are traced, each in n_sub wavelength intervals with their own Rayleigh "
        "scattering. The inputs are those of solve_sw_bw, with band_lims_wavenum "
        "(nbnd, 2) in cm-1 from the k-distribution file. Returns a dict with xyz, "
        "(3, camera.ny, camera.nx), and solve_time.");


    m.def("solve_lw_bw",
        [](const Kdist_gas& k, const Gas_concs& gas_concs, const bool top_at_1,
           const Numpy::In<TF>& play, const Numpy::In<TF>& plev,
           const Numpy::In<TF>& tlay, const Numpy::In<TF>& tlev,
           const Numpy::In<TF>& tsfc, const Numpy::In<TF>& sfc_emis,
           const Numpy::In<TF>& secants, const Numpy::In<TF>& weights,
           const int nx, const int ny, const int nz,
           const TF dx, const TF dy, const Numpy::In<TF>& z_lev,
           const Raytracer_bw::Camera& camera,
           const int photons_per_pixel,
           const Cloud_optics* cloud_optics,
           const std::optional<Numpy::In<TF>>& clwp, const std::optional<Numpy::In<TF>>& ciwp,
           const std::optional<Numpy::In<TF>>& reliq, const std::optional<Numpy::In<TF>>& dgice,
           const bool delta_cloud,
           const std::optional<Numpy::In<TF>>& col_dry,
           const bool scattering,
           const int kn_x, const int kn_y, const int kn_z,
           const unsigned int seed,
           const int n_col_block,
           const std::vector<int>& bands,
           const int n_lump_angles) -> py::dict
        {
            Runtime::get();

            Solver::Atmosphere atm;
            atm.play = Numpy::to_device_2d<TF>(play, "play");
            atm.plev = Numpy::to_device_2d<TF>(plev, "plev");
            atm.tlay = Numpy::to_device_2d<TF>(tlay, "tlay");
            atm.tlev = Numpy::to_device_2d<TF>(tlev, "tlev");
            atm.tsfc = Numpy::to_device_1d<TF>(tsfc, "tsfc");
            atm.col_dry = optional_2d(col_dry, "col_dry");

            const Raytracer::Grid grid = Raytracer::Grid::make(
                    nx, ny, nz, dx, dy, Numpy::to_vector<TF>(z_lev, "z_lev"),
                    kn_x, kn_y, kn_z);

            const int nlay = static_cast<int>(atm.play.extent(0));
            const int ncol = static_cast<int>(atm.play.extent(1));

            if (ncol != grid.ncol())
                throw std::invalid_argument("The atmosphere has " + std::to_string(ncol)
                        + " columns where the grid has " + std::to_string(grid.ncol()));
            if (nz > nlay)
                throw std::invalid_argument("The ray-tracing grid is deeper than the atmosphere");

            const Solver::Cloud_input clouds = upload_clouds(
                    cloud_optics, clwp, ciwp, reliq, dgice, scattering, delta_cloud);

            const auto sfc_emis_d = Numpy::to_device_2d<TF>(sfc_emis, "sfc_emis");
            const auto secants_d = Numpy::to_device_2d<TF>(secants, "secants");
            const auto weights_d = Numpy::to_device_1d<TF>(weights, "weights");

            Array_2d<TF> radiance("lw_radiance", camera.ny, camera.nx);

            const double solve_time = timed([&]
            {
                Solver::solve_lw_bw(
                        k, gas_concs, atm, top_at_1, grid, camera, photons_per_pixel,
                        sfc_emis_d, secants_d, weights_d, clouds, scattering,
                        radiance, seed, n_col_block, bands, n_lump_angles);
            });

            py::dict out;
            out["lw_radiance"] = Numpy::from_device(radiance);
            out["solve_time"] = solve_time;

            return out;
        },
        py::arg("kdist"), py::arg("gas_concs"), py::arg("top_at_1"),
        py::arg("play"), py::arg("plev"), py::arg("tlay"), py::arg("tlev"),
        py::arg("tsfc"), py::arg("sfc_emis"),
        py::arg("secants"), py::arg("weights"),
        py::arg("nx"), py::arg("ny"), py::arg("nz"),
        py::arg("dx"), py::arg("dy"), py::arg("z_lev"),
        py::arg("camera"),
        py::arg("photons_per_pixel") = 256,
        py::arg("cloud_optics") = py::none(),
        py::arg("clwp") = py::none(), py::arg("ciwp") = py::none(),
        py::arg("reliq") = py::none(), py::arg("dgice") = py::none(),
        py::arg("delta_cloud") = true,
        py::arg("col_dry") = py::none(),
        py::arg("scattering") = false,
        py::arg("kn_x") = 0, py::arg("kn_y") = 0, py::arg("kn_z") = 0,
        py::arg("seed") = 0,
        py::arg("n_col_block") = 0,
        py::arg("bands") = std::vector<int>(),
        py::arg("n_lump_angles") = 0,
        "Longwave gas optics, Planck sources, clouds and the backward ray tracer, one "
        "g-point at a time: a radiance image of the box from camera, summed over the "
        "spectrum, in W/m2/sr. The inputs are those of solve_lw_rt, without "
        "min_mfp_grid_ratio: every g-point is traced. secants and weights are for the "
        "plane-parallel solve of the air lumped into the top cell. bands, 0-based, "
        "limits the image to those bands, as a thermal camera looks through the "
        "window only; empty traces them all. Returns a dict "
        "with lw_radiance, (camera.ny, camera.nx), and solve_time.");
}
