// TaylorT2 with small eccentricity, non-spinning, (2,2) mode only.
// Parameters: M [Msun], eta, cosi, e0, D [pc], f0 [Hz], phi_coal.
// Derived:    t_coal [s].  (Port of legacy/models/taylort2ecc.)
#pragma once

#include "gwtf/models/model_base.hpp"
#include "gwtf/models/taylort2ecc_pn.hpp"

namespace gwtf {
namespace models {

struct TaylorT2Ecc {
    static constexpr const char* name = "TaylorT2Ecc";
    static constexpr int n_params = 7;
    static constexpr int n_derived = 1;
    static constexpr int n_modes = 1;
    enum { M = 0, ETA, COSI, E0, D, F0, PHI_COAL, T_COAL };

    // Per-source cache: the coefficients of the PN series in theta and v,
    // which depend only on (theta_0, v0, e0, eta). Computing them once per
    // source leaves track() a small fraction of the float64 work per segment.
    enum {
        C_XI = n_params + n_derived,
        C_DXI = C_XI + pn::taylort2ecc::_Xi_n_coeffs,
        C_LAMBDA = C_DXI + pn::taylort2ecc::_dXi_dtheta_n_coeffs,
        C_END = C_LAMBDA + pn::taylort2ecc::_Lambda_f_vec_n_coeffs,
    };
    static constexpr int n_cache = C_END - C_XI;

    struct State {
        double M, eta, D, phi_coal, tc;
        const double* p;  // prepared row (cache included)
    };

    GWTF_HD static double time_to_coalescence(double M, double eta, double e0, double f0)
    {
        const double v0 = pow(constants::pi * M * f0, 1.0 / 3.0);
        return 5.0 / 256.0 * M / eta / ipow<8>(v0) * pn::taylort2ecc::_calculate_T(v0, v0, e0, eta);
    }

    GWTF_HD static void compute_derived(double* p)
    {
        p[M] *= constants::MTsun;
        p[D] *= constants::pc / constants::clight;
        p[T_COAL] = time_to_coalescence(p[M], p[ETA], p[E0], p[F0]);
    }

    GWTF_HD static bool time_bounds(const double* p, double /*f_lo*/, double f_hi,
                                    double& t_start, double& t_end)
    {
        const double M_ = p[M], eta = p[ETA];
        const double v0 = pow(constants::pi * M_ * p[F0], 1.0 / 3.0);
        const double v = pow(constants::pi * M_ * f_hi, 1.0 / 3.0);
        const double tc_from_f
            = 5.0 / 256.0 * M_ / eta / ipow<8>(v) * pn::taylort2ecc::_calculate_T(v, v0, p[E0], eta);
        t_start = 0.0;
        t_end = p[T_COAL] - tc_from_f;
        return true;
    }

    GWTF_HD static void precompute(double* p)
    {
        using namespace pn::taylort2ecc;
        const double v0 = std::cbrt(constants::pi * p[M] * p[F0]);
        const double theta_0 = 1.0 / std::sqrt(std::sqrt(std::sqrt(p[T_COAL] * p[ETA] / (5.0 * p[M]))));
        _Xi_coeffs(theta_0, p[E0], p[ETA], p + C_XI);
        _dXi_dtheta_coeffs(theta_0, p[E0], p[ETA], false, p + C_DXI);
        _Lambda_f_vec_coeffs(v0, p[E0], p[ETA], p + C_LAMBDA);
    }

    GWTF_HD static State load(const double* p)
    {
        return State{p[M], p[ETA], p[D], p[PHI_COAL], p[T_COAL], p};
    }

    template <typename Real>
    GWTF_HD static bool track(const State& s, int /*mode*/, double t, ModeTrack& tr)
    {
        using namespace pn::taylort2ecc;
        const double pi = constants::pi;
        // Divisions and pow are expensive in double precision on GPUs: use
        // powers of theta = tau^(-1/8) (one division) for the negative powers
        // of tau. Differences from the direct forms are a few ulp.
        const double dtau_dt = -s.eta / (5.0 * s.M);
        const double tau = (t - s.tc) * dtau_dt;
        const double tau_r8 = std::sqrt(std::sqrt(std::sqrt(tau)));
        const double theta = 1.0 / tau_r8;          // tau^(-1/8)

        const double Xi = _Xi_eval(theta, s.p + C_XI);
        const double tau_prefac = 0.125 * ipow<3>(theta) / (pi * s.M);
        const double freq = tau_prefac * Xi;

        // fdot only enters the kernel in Real precision: evaluate it there.
        const Real theta_r = Real(theta);
        const Real inv_tau = ipow<8>(theta_r);  // tau^(-1)
        const Real dtau_dt_r = Real(dtau_dt);
        const Real dtheta_dt = Real(-0.125) * theta_r * inv_tau * dtau_dt_r;  // tau^(-9/8)
        const Real dXi_dt = _dXi_dtheta_eval<Real>(theta_r, false, s.p + C_DXI) * dtheta_dt;
        const Real d_prefactor_dt = Real(-0.375) * dtau_dt_r * inv_tau;
        const double fdot = double(Real(tau_prefac) * (d_prefactor_dt * Real(Xi) + dXi_dt));

        // The phase scales as v^-5 ~ 1e8 rad, so one ulp in v moves it by
        // ~5e-8 rad: cbrt is accurate to 1 ulp, like pow, at a fraction of the cost.
        const double v = std::cbrt(pi * s.M * freq);
        tr.phi = 2.0 * (s.phi_coal - 1.0 / (32.0 * ipow<5>(v) * s.eta) * _Lambda_f_vec_eval(v, s.p + C_LAMBDA));
        tr.f = freq;
        tr.fdot = fdot;
        // Newtonian (2,2) amplitude of h_lm (Eq. 79 of arXiv:0710.0614).
        tr.amp = 8.0 * std::sqrt(pi / 5.0) * s.eta * s.M / s.D * (v * v);
        return true;
    }

    GWTF_HD static void ylm(const State&, int, double cosi, cplx<double>& Yp, cplx<double>& Yn)
    {
        ylm_22(cosi, Yp, Yn);
    }
};

} // namespace models
} // namespace gwtf
