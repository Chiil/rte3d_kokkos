#pragma once

#include <map>
#include <string>
#include <vector>

#include "types.h"


// Volume mixing ratios by gas name, the counterpart of the reference's ty_gas_concs.
//
// Strings live here and in the k-distribution loader only; they never reach a kernel.
// The container exists so a host model can say "co2 is 348 ppm" without knowing
// RRTMGP's internal gas ordering, and so the k-distribution can be reduced to the
// gases actually supplied.
//
// Names are compared case-insensitively, as the reference does.
class Gas_concs
{
    public:
        // A single value for the whole domain, a profile varying only with height, or
        // a full field.
        void set_vmr(const std::string& name, const TF value);
        void set_vmr(const std::string& name, const Array_1d<const TF>& vmr);  // (nlay)
        void set_vmr(const std::string& name, const Array_2d<const TF>& vmr);  // (nlay, ncol)

        // A full field without a copy: the caller's array is used as it stands, so the
        // caller keeps it alive and unchanged for as long as a solve may read it. A host
        // model with its water vapour already on the device saves an (nlay, ncol) array
        // per gas this way.
        void set_vmr_view(const std::string& name, const Array_2d<const TF>& vmr);  // (nlay, ncol)

        bool contains(const std::string& name) const;

        // Sorted, lower-case.
        std::vector<std::string> names() const;

        // Fill out(nlay, ncol) with this gas, broadcasting a scalar or profile.
        // Throws if the gas is absent.
        void get_vmr(const std::string& name, const Array_map_2d<TF>& out) const;

        // Whether the gas was given as a full field, which is to say whether its mixing
        // ratio can vary in the horizontal. Throws if the gas is absent.
        bool is_field(const std::string& name) const;

        // The field of a gas given as one. Throws if the gas is absent or not a field.
        Array_2d<const TF> get_field(const std::string& name) const;

        // Fill out(nlay) with a gas that is not a field, broadcasting a scalar.
        // Throws if the gas is absent or a field.
        void get_vmr_profile(const std::string& name, const Array_map_1d<TF>& out) const;

        static std::string normalise(const std::string& name);

        static void init_python_bindings(py::module_& m);

    private:
        enum class Kind { Scalar, Profile, Field };

        struct Entry
        {
            Kind kind = Kind::Scalar;
            TF value = TF(0.);
            Array_1d<TF> profile;
            Array_2d<const TF> field;
        };

        std::map<std::string, Entry> gases;
};
