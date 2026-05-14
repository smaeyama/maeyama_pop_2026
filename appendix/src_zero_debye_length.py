#!/usr/bin/env python
"""Generate dispersion data for zero and finite Debye length cases."""

from __future__ import annotations

import pickle
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

APPENDIX_DIR = Path(__file__).resolve().parent
REPO_ROOT = APPENDIX_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eigen_value_problem import dispersion_relation, findroot, findroot_nearby  # noqa: E402

DATA_DIR = APPENDIX_DIR / "data"
DATA_PREFIX = "zero_debye_length"


@dataclass(frozen=True)
class DebyeCase:
    key: str
    lambda_D_over_rho_te: float
    debye2: float
    data_path: Path


DEBYE_CASES = [
    DebyeCase(
        key="zero",
        lambda_D_over_rho_te=0.0,
        debye2=0.0,
        data_path=DATA_DIR / f"{DATA_PREFIX}_zero.pkl",
    ),
    DebyeCase(
        key="finite",
        lambda_D_over_rho_te=0.5,
        debye2=0.5**2 / 3670.0,
        data_path=DATA_DIR / f"{DATA_PREFIX}_finite.pkl",
    ),
]

ROOT_GUESSES = {
    "ITG": -3.3 - 4.4j,
    "ETG": 389.0 - 43.0j,
    "IBW": 692.0 + 14.0j,
    "IBW2": 1382.0 + 0.7j,
}
BRANCHES_TO_SAVE = ["ETG", "IBW"]


def make_param(debye2: float) -> list:
    ky = 10.0
    kl = 6.0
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


def scan_branch(root0: complex, param: list) -> dict:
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


def generate_case(case: DebyeCase) -> dict:
    param = make_param(case.debye2)
    roots = {
        label: solve_root(guess, param)
        for label, guess in ROOT_GUESSES.items()
    }
    branches = {
        label: scan_branch(roots[label], param)
        for label in BRANCHES_TO_SAVE
    }
    root_residuals = {
        label: abs(dispersion_relation(root, param))
        for label, root in roots.items()
    }
    return {
        "key": case.key,
        "lambda_D_over_rho_te": case.lambda_D_over_rho_te,
        "param": param,
        "root_guesses": ROOT_GUESSES,
        "roots": roots,
        "root_residuals_abs": root_residuals,
        "branches": branches,
    }


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for case in DEBYE_CASES:
        data = generate_case(case)
        with case.data_path.open("wb") as f:
            pickle.dump(data, f)

        print(f"Wrote {case.data_path}")
        for label in BRANCHES_TO_SAVE:
            root = data["roots"][label]
            residual = data["root_residuals_abs"][label]
            print(
                f"{case.key} {label}: {root.real:.12g} + {root.imag:.12g}j, "
                f"|D|={residual:.6e}"
            )


if __name__ == "__main__":
    main()
