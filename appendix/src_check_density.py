#!/usr/bin/env python
"""Generate data for the appendix check-density plot.

The plot checks the real parts of the gyrokinetic electron response,
full-kinetic ion response, and the resulting dispersion relation near the
first ion Bernstein wave root.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

APPENDIX_DIR = Path(__file__).resolve().parent
REPO_ROOT = APPENDIX_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eigen_value_problem import (  # noqa: E402
    dispersion_relation,
    findroot,
    findroot_nearby,
    fullkinetic_density_perturbation,
    gyrokinetic_density_perturbation,
)

DATA_PATH = APPENDIX_DIR / "data" / "check_density.pkl"


def build_parameters() -> list:
    ky = 5.0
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


def find_ibw_root(param: list) -> complex:
    root, ier = findroot(
        func=dispersion_relation,
        xinit=792.0 + 24.0j,
        param=param,
    )
    if ier == 0:
        return root

    root, ier = findroot_nearby(
        func=dispersion_relation,
        xinit=792.0 + 24.0j,
        param=param,
    )
    if ier == 0:
        return root

    raise RuntimeError("Cannot find the IBW(+1) root for check_density.")


def generate_data() -> dict:
    param = build_parameters()
    (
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
    ) = param

    ibw_root = find_ibw_root(param)
    omega = ibw_root + ibw_root.real * np.linspace(-0.12, 0.12, 500)

    ne = gyrokinetic_density_perturbation(
        omega,
        ky,
        kl,
        ms[0],
        es[0],
        ns[0],
        Ts[0],
        R_Ln[0],
        R_Lt[0],
    )
    ni = fullkinetic_density_perturbation(
        omega,
        rho_star,
        ky,
        kl,
        ms[1],
        es[1],
        ns[1],
        Ts[1],
        R_Ln[1],
        R_Lt[1],
    )
    dispersion = -debye2 * ky**2 + es[0] * ne + es[1] * ni

    return {
        "param": param,
        "ibw_root": ibw_root,
        "omega": omega,
        "electron_density": ne,
        "ion_density": ni,
        "electron_charge_density": es[0] * ne,
        "ion_charge_density": es[1] * ni,
        "dispersion": dispersion,
        "description": (
            "Real-frequency scan around the IBW(+1) root with Im[omega] fixed."
        ),
        "flags": {
            "electron": flag_electron,
            "ion": flag_ion,
        },
    }


def main() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = generate_data()
    with DATA_PATH.open("wb") as f:
        pickle.dump(data, f)

    root = data["ibw_root"]
    residual = dispersion_relation(root, data["param"])
    print(f"Wrote {DATA_PATH}")
    print(f"IBW(+1) root: {root.real:.12g} + {root.imag:.12g}j")
    print(f"|D(root)|: {abs(residual):.6e}")


if __name__ == "__main__":
    main()
