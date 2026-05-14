#!/usr/bin/env python
"""Generate direct slice data through the exceptional point."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import root as scipy_root

APPENDIX_DIR = Path(__file__).resolve().parent
REPO_ROOT = APPENDIX_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eigen_value_problem import dispersion_relation, findroot, findroot_nearby  # noqa: E402

DATA_PATH = APPENDIX_DIR / "data" / "slices_around_EP.pkl"


def make_param(ky: float, kl: float) -> list:
    debye2 = 0.5**2 / 3670
    ms = [1.0 / 3670.0, 1.0]
    es = [-1.0, 1.0]
    ns = [1.0, 1.0]
    Ts = [1.0, 1.0]
    R_Ln = [30.0, 30.0]
    R_Lt = [120.0, 30.0]
    rho_star = 0.0015
    flag_electron = "gyrokinetic"
    flag_ion = "fullkinetic"
    return [
        ky,
        kl,
        debye2,
        rho_star,
        ms,
        es,
        ns,
        Ts,
        R_Ln,
        R_Lt,
        flag_electron,
        flag_ion,
    ]


def dispersion(omega: complex, ky: float, kl: float) -> complex:
    return dispersion_relation(omega, make_param(ky, kl))


def d_dispersion_domega(omega: complex, ky: float, kl: float) -> complex:
    h = 1e-4
    return (dispersion(omega + h, ky, kl) - dispersion(omega - h, ky, kl)) / (2 * h)


def refine_exceptional_point() -> tuple[float, float, complex]:
    def residual(x: np.ndarray) -> list[float]:
        ky, kl, omega_r, gamma = x
        omega = omega_r + 1j * gamma
        disp = dispersion(omega, ky, kl)
        ddisp = d_dispersion_domega(omega, ky, kl)
        return [disp.real, disp.imag, ddisp.real, ddisp.imag]

    x0 = np.array([23.25012, 8.567345, 633.2, 50.5])
    sol = scipy_root(residual, x0, method="hybr", tol=1e-10)
    if not sol.success:
        raise RuntimeError(f"EP refinement failed: {sol.message}")

    ky_ep, kl_ep, omega_r_ep, gamma_ep = sol.x
    return ky_ep, kl_ep, omega_r_ep + 1j * gamma_ep


def ep_taylor_coefficients(ky_ep: float, kl_ep: float, omega_ep: complex) -> dict:
    hky = 1e-5
    hkl = 1e-5
    hw = 1e-3
    dky = (
        dispersion(omega_ep, ky_ep + hky, kl_ep)
        - dispersion(omega_ep, ky_ep - hky, kl_ep)
    ) / (2 * hky)
    dkl = (
        dispersion(omega_ep, ky_ep, kl_ep + hkl)
        - dispersion(omega_ep, ky_ep, kl_ep - hkl)
    ) / (2 * hkl)
    dww = (
        dispersion(omega_ep + hw, ky_ep, kl_ep)
        - 2 * dispersion(omega_ep, ky_ep, kl_ep)
        + dispersion(omega_ep - hw, ky_ep, kl_ep)
    ) / (hw * hw)
    return {
        "dky": dky,
        "dkl": dkl,
        "dww": dww,
    }


def local_root_guesses(
    ky: float,
    kl: float,
    ky_ep: float,
    kl_ep: float,
    omega_ep: complex,
    coeffs: dict,
) -> tuple[complex, complex]:
    z = np.sqrt(
        -2
        * (coeffs["dky"] * (ky - ky_ep) + coeffs["dkl"] * (kl - kl_ep))
        / coeffs["dww"]
        + 0j
    )
    return omega_ep + z, omega_ep - z


def solve_root(omega0: complex, ky: float, kl: float) -> complex:
    param = make_param(ky, kl)
    omega, ier = findroot(
        func=dispersion_relation,
        xinit=omega0,
        param=param,
        tol=1e-9,
        maxiter=100,
    )
    if ier == 0:
        return omega

    omega, ier = findroot_nearby(
        func=dispersion_relation,
        xinit=omega0,
        param=param,
        tol=1e-9,
        maxiter=100,
        num_candidates=32,
        sigma=0.02,
    )
    if ier == 0:
        return omega

    raise RuntimeError(f"Root search failed at ky={ky}, kl={kl}, omega0={omega0}.")


def scan_slice(
    variable: str,
    values: np.ndarray,
    ky_ep: float,
    kl_ep: float,
    omega_ep: complex,
    coeffs: dict,
) -> dict:
    if variable == "kl":
        fixed_ky = ky_ep

        def point(value: float) -> tuple[float, float]:
            return fixed_ky, value

        ep_value = kl_ep
    elif variable == "ky":
        fixed_kl = kl_ep

        def point(value: float) -> tuple[float, float]:
            return value, fixed_kl

        ep_value = ky_ep
    else:
        raise ValueError(f"Unknown slice variable: {variable}")

    ep_index = len(values) // 2
    values = values.copy()
    values[ep_index] = ep_value

    roots = np.empty((len(values), 2), dtype=complex)
    roots[ep_index, :] = omega_ep

    for indices in (range(ep_index + 1, len(values)), range(ep_index - 1, -1, -1)):
        previous_roots = None
        for i in indices:
            ky, kl = point(values[i])
            guesses = previous_roots
            if guesses is None:
                guesses = local_root_guesses(ky, kl, ky_ep, kl_ep, omega_ep, coeffs)

            found = [solve_root(guess, ky, kl) for guess in guesses]
            if abs(found[0] - found[1]) < 1e-5:
                model_guesses = local_root_guesses(ky, kl, ky_ep, kl_ep, omega_ep, coeffs)
                found = [solve_root(guess, ky, kl) for guess in model_guesses]

            roots[i, :] = found
            previous_roots = found

    result = {
        variable: values,
        "omega_0": roots[:, 0],
        "omega_1": roots[:, 1],
        "ep_index": ep_index,
    }
    if variable == "kl":
        result["ky"] = np.full_like(values, ky_ep)
    else:
        result["kl"] = np.full_like(values, kl_ep)
    return result


def fit_two_mode_model(slices: dict, ky_ep: float, kl_ep: float, omega_ep: complex) -> dict:
    ky_all = []
    kl_all = []
    mean_all = []
    diff_sq_all = []

    for data in slices.values():
        omega_0 = data["omega_0"]
        omega_1 = data["omega_1"]
        ky_all.append(data["ky"])
        kl_all.append(data["kl"])
        mean_all.append((omega_0 + omega_1) / 2)
        diff_sq_all.append((omega_0 - omega_1) ** 2)

    ky = np.concatenate(ky_all)
    kl = np.concatenate(kl_all)
    omega_mean = np.concatenate(mean_all)
    omega_diff_sq = np.concatenate(diff_sq_all)
    lhs = np.column_stack([ky - ky_ep, kl - kl_ep])

    coef_mean, *_ = np.linalg.lstsq(lhs, omega_mean - omega_ep, rcond=None)
    coef_diff_sq, *_ = np.linalg.lstsq(lhs, omega_diff_sq, rcond=None)

    return {
        "coef_mean": coef_mean,
        "coef_diff_sq": coef_diff_sq,
    }


def main() -> None:
    ky_ep, kl_ep, omega_ep = refine_exceptional_point()
    coeffs = ep_taylor_coefficients(ky_ep, kl_ep, omega_ep)

    n_points = 201
    ky_values = np.linspace(0.9 * ky_ep, 1.1 * ky_ep, n_points)
    kl_values = np.linspace(0.9 * kl_ep, 1.1 * kl_ep, n_points)

    slices = {
        "ky_fixed": scan_slice("kl", kl_values, ky_ep, kl_ep, omega_ep, coeffs),
        "kl_fixed": scan_slice("ky", ky_values, ky_ep, kl_ep, omega_ep, coeffs),
    }
    model = fit_two_mode_model(slices, ky_ep, kl_ep, omega_ep)

    payload = {
        "param_ep": make_param(ky_ep, kl_ep),
        "ep": {
            "ky": ky_ep,
            "kl": kl_ep,
            "omega": omega_ep,
            "residual": dispersion(omega_ep, ky_ep, kl_ep),
            "d_dispersion_domega": d_dispersion_domega(omega_ep, ky_ep, kl_ep),
        },
        "taylor_coefficients": coeffs,
        "model": model,
        "slices": slices,
    }

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DATA_PATH.open("wb") as f:
        pickle.dump(payload, f)

    ep_diff_ky_fixed = abs(
        slices["ky_fixed"]["omega_0"][slices["ky_fixed"]["ep_index"]]
        - slices["ky_fixed"]["omega_1"][slices["ky_fixed"]["ep_index"]]
    )
    ep_diff_kl_fixed = abs(
        slices["kl_fixed"]["omega_0"][slices["kl_fixed"]["ep_index"]]
        - slices["kl_fixed"]["omega_1"][slices["kl_fixed"]["ep_index"]]
    )

    print(f"Wrote {DATA_PATH}")
    print(f"EP ky={ky_ep:.12g}, kl={kl_ep:.12g}")
    print(f"EP omega={omega_ep.real:.12g} + {omega_ep.imag:.12g}j")
    print(f"|D(EP)|={abs(payload['ep']['residual']):.6e}")
    print(f"|dD/domega(EP)|={abs(payload['ep']['d_dispersion_domega']):.6e}")
    print(f"EP branch differences: {ep_diff_ky_fixed:.6e}, {ep_diff_kl_fixed:.6e}")


if __name__ == "__main__":
    main()
