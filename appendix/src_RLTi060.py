#!/usr/bin/env python
"""Generate the R/LTi=60 appendix dispersion data."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

APPENDIX_DIR = Path(__file__).resolve().parent
REPO_ROOT = APPENDIX_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eigen_value_problem import dispersion_relation, findroot, findroot_nearby  # noqa: E402

DATA_PATH = APPENDIX_DIR / "data" / "RLTi060.pkl"


def make_param() -> list:
    ky = 10.0
    kl = 6.0
    debye2 = 0.5**2 / 3670
    ms = [1.0 / 3670.0, 1.0]
    es = [-1.0, 1.0]
    ns = [1.0, 1.0]
    Ts = [1.0, 1.0]
    R_Ln = [30.0, 30.0]
    R_Lt = [120.0, 60.0]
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
    if ier == 0:
        return root

    root, ier = findroot_nearby(
        func=dispersion_relation,
        xinit=w0,
        param=param,
    )
    if ier == 0:
        return root

    raise RuntimeError(f"Root search failed from initial guess {w0}.")


def scan_branch(root0: complex, ky_dn: np.ndarray, ky_up: np.ndarray, param: list) -> dict:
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

    down = []
    w0 = root0
    for wky in ky_dn:
        wparam = [
            wky,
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
        root = solve_root(w0, wparam)
        down.append([wky, root.real, root.imag])
        w0 = root

    up = []
    w0 = root0
    for wky in ky_up:
        wparam = [
            wky,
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
        root = solve_root(w0, wparam)
        up.append([wky, root.real, root.imag])
        w0 = root

    data = np.concatenate([np.array(down)[::-1], np.array(up)], axis=0)
    return {
        "ky": data[:, 0],
        "omega_r": data[:, 1],
        "gamma": data[:, 2],
    }


def main() -> None:
    param = make_param()
    ky0 = param[0]
    root_labels = [
        "ITG",
        "ETG",
        r"IBW($\Omega_\mathrm{ci}$)",
        r"IBW($2\Omega_\mathrm{ci}$)",
    ]
    root_guesses = [
        -4.0 - 0.05j,
        389.0 - 43.0j,
        692.0 + 14.0j,
        1382.0 + 0.7j,
    ]
    roots = [solve_root(w0, param) for w0 in root_guesses]

    ky_dn = np.linspace(ky0, 0.2, 1000)
    ky_up = np.linspace(ky0, 500.0, 500)
    branches = [
        scan_branch(root, ky_dn, ky_up, param)
        for root in roots
    ]

    payload = {
        "param": param,
        "R_LTi": 60.0,
        "root_labels": root_labels,
        "root_guesses": root_guesses,
        "roots": roots,
        "branches": branches,
    }

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DATA_PATH.open("wb") as f:
        pickle.dump(payload, f)

    print(f"Wrote {DATA_PATH}")
    for label, root in zip(root_labels, roots):
        print(f"{label}: {root.real:.12g} + {root.imag:.12g}j")


if __name__ == "__main__":
    main()
