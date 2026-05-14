#!/usr/bin/env python
"""Generate model data for the single-cyclotron-resonance appendix figure."""

from __future__ import annotations

import pickle
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import ive

APPENDIX_DIR = Path(__file__).resolve().parent
REPO_ROOT = APPENDIX_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eigen_value_problem import dispersion_relation, findroot, findroot_nearby  # noqa: E402

DATA_DIR = APPENDIX_DIR / "data"
DATA_PREFIX = "single_cyclotron_resonance_approx"
ANALYTIC_PATH = DATA_DIR / f"{DATA_PREFIX}_analytic.pkl"


@dataclass(frozen=True)
class ModelCase:
    key: str
    label: str
    ion_flag: str
    root_guess: complex
    linestyle: str
    data_path: Path


MODEL_CASES = [
    ModelCase(
        key="fullkinetic",
        label=r"Full-kinetic",
        ion_flag="fullkinetic",
        root_guess=692.0 + 14.0j,
        linestyle="-",
        data_path=DATA_DIR / f"{DATA_PREFIX}_fullkinetic.pkl",
    ),
    ModelCase(
        key="fullkinetic_kl0",
        label=r"Full-kinetic ($k_\parallel=0$)",
        ion_flag="fullkinetic_kl0",
        root_guess=692.0 + 14.0j,
        linestyle=":",
        data_path=DATA_DIR / f"{DATA_PREFIX}_fullkinetic_kl0.pkl",
    ),
    ModelCase(
        key="single_resonance_kl0",
        label=r"Single reson. ($k_\parallel=0$)",
        ion_flag="single_cyclotron_resonance_kl0",
        root_guess=692.0 + 14.0j,
        linestyle="--",
        data_path=DATA_DIR / f"{DATA_PREFIX}_single_resonance_kl0.pkl",
    ),
]


def make_param(ion_flag: str) -> list:
    ky = 10.0
    kl = 6.0
    debye2 = 0.5**2 / 3670
    ms = [1.0 / 3670.0, 1.0]
    es = [-1.0, 1.0]
    ns = [1.0, 1.0]
    Ts = [1.0, 1.0]
    R_Ln = [30.0, 30.0]
    R_Lt = [120.0, 30.0]
    rho_star = 0.0015
    flag_electron = "gyrokinetic"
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
        ion_flag,
    ]


def solve_root(w0: complex, param: list) -> complex:
    root, ier = findroot(
        func=dispersion_relation,
        xinit=w0,
        param=param,
    )
    if ier == 0 and np.isfinite(root.real) and np.isfinite(root.imag):
        return root

    root, ier = findroot_nearby(
        func=dispersion_relation,
        xinit=w0,
        param=param,
        num_candidates=64,
    )
    if ier == 0 and np.isfinite(root.real) and np.isfinite(root.imag):
        return root

    raise RuntimeError(f"Root search failed from initial guess {w0}.")


def branch_param(param: list, ky: float) -> list:
    (
        _ky,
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
    ) = param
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


def scan_ibw_branch(root0: complex, param: list) -> dict:
    ky0 = param[0]
    ky_dn = np.linspace(ky0, 0.2, 1000)
    ky_up = np.linspace(ky0, 500.0, 500)

    down = []
    w0 = root0
    for ky in ky_dn:
        root = solve_root(w0, branch_param(param, ky))
        down.append([ky, root.real, root.imag])
        w0 = root

    up = []
    w0 = root0
    for ky in ky_up:
        root = solve_root(w0, branch_param(param, ky))
        up.append([ky, root.real, root.imag])
        w0 = root

    data = np.concatenate([np.array(down)[::-1], np.array(up)], axis=0)
    return {
        "ky": data[:, 0],
        "omega_r": data[:, 1],
        "gamma": data[:, 2],
        "ky_down": ky_dn,
        "ky_up": ky_up,
    }


def analytic_approximation(param: list) -> dict:
    (
        _ky,
        kl,
        _debye2,
        rho_star,
        ms,
        es,
        _ns,
        Ts,
        R_Ln,
        R_Lt,
        _flag_electron,
        _flag_ion,
    ) = param

    omega_ci = es[1] / ms[1] / rho_star
    kperp = np.linspace(1.0, 200.0, 1000)
    bik = kperp**2 * ms[1] * Ts[1] / es[1] ** 2
    g0i = ive(0, bik)
    g1i = ive(1, bik)
    omega_r0 = (1.0 - g0i) * omega_ci / (1.0 - g0i - g1i)

    bek = kperp**2 * ms[0] * Ts[0] / es[0] ** 2
    g0e = ive(0, bek)
    # The reference notebook keeps this electron FLR factor at G0e.
    g1e = ive(0, bek)
    electron_vt = np.sqrt(2.0 * Ts[0] / ms[0])
    alpha_0e = omega_r0 / (kl * electron_vt)
    alpha_ne = (-kperp * Ts[0] * R_Ln[0] / es[0]) / (kl * electron_vt)
    alpha_te = (-kperp * Ts[0] * R_Lt[0] / es[0]) / (kl * electron_vt)
    ne_i = (
        np.sqrt(np.pi)
        * np.exp(-alpha_0e**2)
        * g0e
        * (
            -alpha_0e
            + alpha_ne
            + alpha_te * (alpha_0e**2 - bek * (1.0 - g1e / g0e) - 0.5)
        )
    )
    omega_i1 = (
        Ts[1]
        / Ts[0]
        * ne_i
        / (omega_ci * g1i / (omega_r0 - omega_ci) ** 2)
    )

    return {
        "param": param,
        "kperp": kperp,
        "omega_r": omega_r0,
        "gamma": omega_i1,
        "label": r"Approx. sol.",
        "linestyle": "-.",
        "description": (
            "Analytic single-cyclotron-resonance approximation with "
            "Re[electron response] set to zero."
        ),
    }


def generate_case(case: ModelCase) -> dict:
    param = make_param(case.ion_flag)
    root = solve_root(case.root_guess, param)
    branch = scan_ibw_branch(root, param)
    residual = dispersion_relation(root, param)
    return {
        "key": case.key,
        "label": case.label,
        "linestyle": case.linestyle,
        "ion_flag": case.ion_flag,
        "root_label": r"IBW($\Omega_\mathrm{ci}$)",
        "root_guess": case.root_guess,
        "root": root,
        "root_residual_abs": abs(residual),
        "param": param,
        "branch": branch,
    }


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for case in MODEL_CASES:
        data = generate_case(case)
        with case.data_path.open("wb") as f:
            pickle.dump(data, f)
        root = data["root"]
        print(f"Wrote {case.data_path}")
        print(
            f"{case.key}: {root.real:.12g} + {root.imag:.12g}j, "
            f"|D|={data['root_residual_abs']:.6e}"
        )

    analytic = analytic_approximation(make_param(MODEL_CASES[0].ion_flag))
    with ANALYTIC_PATH.open("wb") as f:
        pickle.dump(analytic, f)
    print(f"Wrote {ANALYTIC_PATH}")


if __name__ == "__main__":
    main()
