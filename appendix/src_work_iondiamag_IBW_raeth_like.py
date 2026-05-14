#!/usr/bin/env python
"""Generate ion-diamagnetic IBW Raeth-like data for appendix plotting."""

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
DATA_PREFIX = "work_iondiamag_IBW_raeth_like"

RHO_STAR = 0.0015
KAPPA_N = 0.23
KAPPA_T = 0.34
KY0 = 2.0
KZ_RHOI = 0.025
KL0 = KZ_RHOI / RHO_STAR

HARMONICS = [0, 1, 2, 3, 4]
REAL_SHIFT_SEEDS_NORM = [-0.40, -0.20, -0.12, -0.08, 0.0, 0.08, 0.12, 0.20, 0.40]
P0_REAL_SHIFT_SEEDS_NORM = [-0.20, -0.10, -0.05, -0.02, 0.02, 0.05, 0.10, 0.20]
GAMMA_SEEDS_NORM = [-0.12, -0.04, -0.01, 0.0, 0.005, 0.02, 0.06, 0.12]
HARMONIC_WINDOW_NORM = 0.65

KY_MIN = 0.3
KY_MAX = 30.0
KY_DOWN_POINTS = 70
KY_UP_POINTS = 280


@dataclass(frozen=True)
class ElectronCase:
    key: str
    title: str
    data_path: Path


ELECTRON_CASES = [
    ElectronCase(
        key="adiabatic",
        title="Adiabatic electrons",
        data_path=DATA_DIR / f"{DATA_PREFIX}_adiabatic.pkl",
    ),
    ElectronCase(
        key="gyrokinetic",
        title="Gyrokinetic electrons",
        data_path=DATA_DIR / f"{DATA_PREFIX}_gyrokinetic.pkl",
    ),
]


def build_param(ky: float, kl: float, electron_model: str) -> list:
    debye2 = 0.5**2 / 3670
    ms = [1.0 / 3670.0, 1.0]
    es = [-1.0, 1.0]
    ns = [1.0, 1.0]
    Ts = [1.0, 1.0]
    R_Ln = [0.0, KAPPA_N / RHO_STAR]
    R_Lt = [0.0, KAPPA_T / RHO_STAR]
    flag_ion = "fullkinetic"
    return [
        ky,
        kl,
        debye2,
        RHO_STAR,
        ms,
        es,
        ns,
        Ts,
        R_Ln,
        R_Lt,
        electron_model,
        flag_ion,
    ]


def omega_ci(param: list) -> float:
    _ky, _kl, _debye2, rho_star, ms, es, *_rest = param
    return es[1] / ms[1] / rho_star


def unique_roots(roots: list[complex], atol_norm: float = 1.0e-5) -> list[complex]:
    unique = []
    atol = atol_norm / RHO_STAR
    for root in roots:
        if not (np.isfinite(root.real) and np.isfinite(root.imag)):
            continue
        if not any(abs(root - existing) < atol for existing in unique):
            unique.append(root)
    return unique


def find_roots_for_harmonic(harmonic: int, param: list) -> list[complex]:
    roots = []
    omega_c = omega_ci(param)
    real_shift_seeds = (
        P0_REAL_SHIFT_SEEDS_NORM
        if harmonic == 0
        else REAL_SHIFT_SEEDS_NORM
    )

    for real_shift_norm in real_shift_seeds:
        for gamma_norm in GAMMA_SEEDS_NORM:
            seed_norm = -harmonic + real_shift_norm + 1j * gamma_norm
            seed = seed_norm / RHO_STAR
            root, ier = findroot(
                func=dispersion_relation,
                xinit=seed,
                param=param,
                maxiter=120,
            )
            if ier != 0:
                root, ier = findroot_nearby(
                    func=dispersion_relation,
                    xinit=seed,
                    param=param,
                    num_candidates=32,
                    sigma=0.08,
                    max_relative_distance=0.5,
                    maxiter=120,
                )
            if ier != 0 or not (np.isfinite(root.real) and np.isfinite(root.imag)):
                continue

            root_norm = root * RHO_STAR
            if harmonic == 0:
                near_harmonic = abs(root_norm.real) <= HARMONIC_WINDOW_NORM
                valid_side = True
            else:
                near_harmonic = abs(root_norm.real + harmonic) <= HARMONIC_WINDOW_NORM
                valid_side = root.real < -0.2 * omega_c
            if valid_side and near_harmonic:
                roots.append(root)

    return sorted(unique_roots(roots), key=lambda root: root.imag, reverse=True)


def branch_candidates_for_harmonic(harmonic: int, roots: list[complex]) -> list[tuple[str, complex]]:
    if not roots:
        return []
    if harmonic == 0:
        return [("best", roots[0])]

    root_norms = [(root, root.real * RHO_STAR) for root in roots]
    left_roots = [root for root, root_norm in root_norms if root_norm < -harmonic]
    right_roots = [root for root, root_norm in root_norms if root_norm > -harmonic]
    candidates = []
    if left_roots:
        candidates.append(("left", max(left_roots, key=lambda root: root.imag)))
    if right_roots:
        candidates.append(("right", max(right_roots, key=lambda root: root.imag)))
    return candidates


def scan_sequence(
    ky_values: np.ndarray,
    w0_ref: complex,
    kl: float,
    electron_model: str,
    branch_name: str,
    failures: list[dict],
) -> tuple[list[list[float]], complex]:
    rows = []
    w0 = w0_ref
    for ky in ky_values:
        param = build_param(float(ky), kl, electron_model)
        root, ier = findroot(
            func=dispersion_relation,
            xinit=w0,
            param=param,
            maxiter=120,
        )
        if ier != 0:
            root, ier = findroot_nearby(
                func=dispersion_relation,
                xinit=w0,
                param=param,
                num_candidates=32,
                sigma=0.08,
                max_relative_distance=0.35,
                maxiter=120,
            )
        if ier == 0 and np.isfinite(root.real) and np.isfinite(root.imag):
            rows.append(
                [
                    float(ky),
                    float(kl),
                    float(root.real),
                    float(root.imag),
                    float(root.real * RHO_STAR),
                    float(root.imag * RHO_STAR),
                ]
            )
            w0 = root
        else:
            failures.append(
                {
                    "branch": branch_name,
                    "ky": float(ky),
                    "kl": float(kl),
                    "initial_guess": w0,
                }
            )
    return rows, w0


def rows_to_branch(rows: list[list[float]]) -> dict:
    data = np.array(rows, dtype=float)
    columns = ["ky", "kl", "omega_r", "gamma", "omega_r_norm", "gamma_norm"]
    if data.size == 0:
        return {column: np.array([], dtype=float) for column in columns}
    return {column: data[:, i] for i, column in enumerate(columns)}


def scan_branch(
    name: str,
    w0_ref: complex,
    kl: float,
    electron_model: str,
) -> tuple[dict, list[dict]]:
    failures: list[dict] = []
    ky_down = np.linspace(KY0, KY_MIN, KY_DOWN_POINTS)
    ky_up = np.linspace(KY0, KY_MAX, KY_UP_POINTS)
    down_rows, _ = scan_sequence(ky_down, w0_ref, kl, electron_model, name, failures)
    up_rows, _ = scan_sequence(ky_up[1:], w0_ref, kl, electron_model, name, failures)
    return rows_to_branch(down_rows[::-1] + up_rows), failures


def branch_max_gamma(branch: dict) -> float:
    if len(branch["gamma_norm"]) == 0:
        return -np.inf
    return float(np.nanmax(branch["gamma_norm"]))


def branch_best_row(branch: dict) -> dict:
    idx = int(np.nanargmax(branch["gamma_norm"]))
    return {key: values[idx] for key, values in branch.items()}


def selected_branch_name(harmonic: int) -> str:
    return "p=0 #1" if harmonic == 0 else f"IBW(-{harmonic}) #1"


def candidate_branch_name(harmonic: int, side: str) -> str:
    return f"p=0 {side}" if harmonic == 0 else f"IBW(-{harmonic}) {side}"


def generate_case(case: ElectronCase) -> dict:
    param = build_param(KY0, KL0, case.key)
    reference_roots = {
        harmonic: find_roots_for_harmonic(harmonic, param)
        for harmonic in HARMONICS
    }
    ky_scan = {}
    candidate_ky_scan = {}
    failures = []
    selected_summary = []

    for harmonic, roots in reference_roots.items():
        candidates = branch_candidates_for_harmonic(harmonic, roots)
        scanned_candidates = []
        for side, root in candidates:
            name = candidate_branch_name(harmonic, side)
            branch, branch_failures = scan_branch(name, root, KL0, case.key)
            candidate_ky_scan[name] = branch
            failures.extend(branch_failures)
            scanned_candidates.append((side, root, branch))

        if scanned_candidates:
            selected_side, selected_root, selected_branch = max(
                scanned_candidates,
                key=lambda item: branch_max_gamma(item[2]),
            )
            if len(selected_branch["ky"]) == 0:
                continue
            name = selected_branch_name(harmonic)
            ky_scan[name] = selected_branch
            best = branch_best_row(selected_branch)
            selected_summary.append(
                {
                    "branch": name,
                    "selected_side": selected_side,
                    "selected_root": selected_root,
                    "points": int(len(selected_branch["ky"])),
                    "best_ky": float(best["ky"]),
                    "best_gamma_norm": float(best["gamma_norm"]),
                    "best_omega_r_norm": float(best["omega_r_norm"]),
                }
            )

    return {
        "electron_model": case.key,
        "title": case.title,
        "param": param,
        "reference_roots": reference_roots,
        "ky_scan": ky_scan,
        "candidate_ky_scan": candidate_ky_scan,
        "failures": failures,
        "selected_summary": selected_summary,
        "settings": {
            "rho_star": RHO_STAR,
            "kappa_n": KAPPA_N,
            "kappa_T": KAPPA_T,
            "ky0": KY0,
            "kz_rhoi": KZ_RHOI,
            "kl0": KL0,
            "ky_min": KY_MIN,
            "ky_max": KY_MAX,
            "ky_down_points": KY_DOWN_POINTS,
            "ky_up_points": KY_UP_POINTS,
            "harmonics": HARMONICS,
        },
    }


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Ion-diamagnetic IBW Raeth-like scan")
    print(f"  kappa_T={KAPPA_T}, kappa_n={KAPPA_N}, k_parallel*rho_i={KZ_RHOI}")
    print(f"  ky scan=[{KY_MIN}, {KY_MAX}], points={KY_DOWN_POINTS}+{KY_UP_POINTS - 1}")

    for case in ELECTRON_CASES:
        print(f"\nElectron model: {case.title}")
        data = generate_case(case)
        with case.data_path.open("wb") as f:
            pickle.dump(data, f)
        print(f"Wrote {case.data_path}")

        for row in data["selected_summary"]:
            print(
                f"  {row['branch']:10s} {row['selected_side']:>5s}: "
                f"max Im(w)={row['best_gamma_norm']:+.6e} "
                f"at ky={row['best_ky']:.6g}"
            )
        if data["failures"]:
            print(f"  failures: {len(data['failures'])}")


if __name__ == "__main__":
    main()
