// Analytic model concept.
//
// An analytic model is a struct with only static members:
//
//   static constexpr const char* name;   // matches the Python class' kernel_name
//   static constexpr int n_params;       // user-facing parameters
//   static constexpr int n_derived;      // derived parameters appended per source
//   static constexpr int n_modes;        // harmonics produced (compile time)
//   struct State;                        // per-source values needed by track()
//
//   GWTF_HD static void compute_derived(double* p);
//       In place on one row of length n_params + n_derived: convert units and
//       fill the derived parameters. Runs once per source per call.
//   GWTF_HD static bool time_bounds(const double* p, double f_lo, double f_hi,
//                                   double& t_start, double& t_end);
//       Times between which the signal is inside [f_lo, f_hi]. Return false
//       if the signal is in band throughout (no bounds).
//   static constexpr int n_cache;        // optional (default 0): per-source
//                                        // cache slots after the derived ones
//   GWTF_HD static void precompute(double* p);
//       Optional (required if n_cache > 0). Runs once per source after
//       compute_derived and fills p[n_params + n_derived, ... + n_cache) with
//       per-source quantities that track() would otherwise recompute for
//       every segment (e.g. the coefficients of the PN series; see the
//       <fn>_coeffs / <fn>_eval functions emitted by tools/translate_pn.py).
//       The model's float64 work per (source, segment) is what limits the
//       GPU throughput, so this is where hoisting pays off.
//   GWTF_HD static State load(const double* p);
//   GWTF_HD static bool track(const State& s, int mode, double t, ModeTrack& tr);
//       Phase, frequency, fdot and amplitude of `mode` at time t (seconds
//       from the start of the data). Return false to skip the mode here.
//   GWTF_HD static void ylm(const State& s, int mode, double cosi,
//                           cplx<double>& Yp, cplx<double>& Yn);
//       Spin-weighted spherical harmonics (Y_lm, Y_l-m) of `mode`. The
//       negative-m entry carries any (-1)^l symmetry factor.
//
// Everything is evaluated in double precision: mode phases reach ~1e7 rad,
// so the model is the one stage that must not run in single precision.
//
// Adding a model: write a header implementing this concept (see
// taylort2ecc.hpp), add it to GWTF_ANALYTIC_MODELS in registry.hpp, rebuild,
// and add a Python AnalyticModel subclass with the same kernel_name and
// parameter order. See docs/v2_backend.md.
#pragma once

#include "gwtf/complex.hpp"
#include "gwtf/constants.hpp"
#include "gwtf/fresnel.hpp"
#include "gwtf/math.hpp"
#include "gwtf/response.hpp"

#include <type_traits>

namespace gwtf {

// Number of per-source cache slots of a model (M::n_cache, or 0 if absent).
template <class M, class = void>
struct model_cache_size : std::integral_constant<int, 0> {};
template <class M>
struct model_cache_size<M, std::void_t<decltype(M::n_cache)>>
    : std::integral_constant<int, M::n_cache> {};

// Length of a prepared parameter row: inputs, derived parameters, cache.
template <class M>
constexpr int model_stride()
{
    return M::n_params + M::n_derived + model_cache_size<M>::value;
}

} // namespace gwtf
