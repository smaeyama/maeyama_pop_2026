#!/usr/bin/env python
"""Plot the ion-diamagnetic IBW Raeth-like appendix figure from pickle data."""

from __future__ import annotations

import os
import pickle
from pathlib import Path

APPENDIX_DIR = Path(__file__).resolve().parent
REPO_ROOT = APPENDIX_DIR.parent
DATA_DIR = APPENDIX_DIR / "data"
PDF_DIR = APPENDIX_DIR / "pdf"
DATA_PREFIX = "work_iondiamag_IBW_raeth_like"
DATA_PATHS = {
    "adiabatic": DATA_DIR / f"{DATA_PREFIX}_adiabatic.pkl",
    "gyrokinetic": DATA_DIR / f"{DATA_PREFIX}_gyrokinetic.pkl",
}
PDF_PATH = PDF_DIR / f"{DATA_PREFIX}.pdf"

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path("/tmp") / "matplotlib-cache"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402


ELECTRON_ORDER = ["adiabatic", "gyrokinetic"]
COLORS = {0: "C4", 1: "C0", 2: "C1", 3: "C2", 4: "C3"}


def load_pickle(path: Path) -> dict:
    with path.open("rb") as f:
        return pickle.load(f)


def branch_harmonic(name: str) -> int | None:
    if name.startswith("p=0"):
        return 0
    prefix = "IBW(-"
    if not name.startswith(prefix):
        return None
    return int(name[len(prefix):].split(")")[0])


def sorted_branch(branch: dict) -> dict:
    order = branch["ky"].argsort()
    return {key: values[order] for key, values in branch.items()}


def should_plot_growth_rate(electron_model: str, harmonic: int, branch: dict) -> bool:
    return not (
        electron_model == "gyrokinetic"
        and harmonic in [3, 4]
        and branch["gamma_norm"].max() < 0.0
    )


def main() -> None:
    plt.style.use(REPO_ROOT / "nature_style.txt")

    results = {key: load_pickle(path) for key, path in DATA_PATHS.items()}
    settings = results[ELECTRON_ORDER[0]]["settings"]

    PDF_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        2,
        len(ELECTRON_ORDER),
        figsize=(7.4, 4.6),
        dpi=600,
        sharex="col",
        sharey="row",
        squeeze=False,
    )

    gamma_upper = 0.017
    for electron_model in ELECTRON_ORDER:
        for name, branch in results[electron_model]["ky_scan"].items():
            harmonic = branch_harmonic(name)
            if harmonic is None or len(branch["ky"]) == 0:
                continue
            branch = sorted_branch(branch)
            if should_plot_growth_rate(electron_model, harmonic, branch):
                gamma_upper = max(gamma_upper, 1.05 * float(branch["gamma_norm"].max()))

    for icol, electron_model in enumerate(ELECTRON_ORDER):
        result = results[electron_model]
        ax_gamma = axes[0, icol]
        ax_shift = axes[1, icol]

        for name, branch in result["ky_scan"].items():
            harmonic = branch_harmonic(name)
            if harmonic is None or len(branch["ky"]) == 0:
                continue
            branch = sorted_branch(branch)
            label = rf"$p={harmonic}$"
            color = COLORS.get(harmonic)

            if should_plot_growth_rate(electron_model, harmonic, branch):
                ax_gamma.plot(
                    branch["ky"],
                    branch["gamma_norm"],
                    color=color,
                    label=label,
                )
            ax_shift.plot(
                branch["ky"],
                -branch["omega_r_norm"] - harmonic,
                color=color,
                label=label,
            )

        ax_gamma.axhline(0.0, lw=0.6, c="k", dashes=(4, 2))
        ax_shift.axhline(0.0, lw=0.6, c="k", dashes=(4, 2))
        ax_gamma.set_xlim(0.0, settings["ky_max"])
        ax_gamma.set_ylim(-0.005, gamma_upper)
        ax_shift.set_ylim(0.0, 0.17)
        ax_gamma.grid(lw=0.5)
        ax_shift.grid(lw=0.5)
        ax_gamma.set_title(result["title"])
        ax_shift.set_xlabel(r"$k_y\rho_i$")
        if icol == 0:
            ax_gamma.set_ylabel(r"$\mathrm{Im}\,\omega$")
            ax_shift.set_ylabel(r"$\mathrm{Re}\,(-\omega-n)$")
            ax_gamma.legend(fontsize=7, ncol=3, loc="best")

    fig.suptitle(
        rf"$\kappa_T={settings['kappa_T']:g}$, "
        rf"$\kappa_n={settings['kappa_n']:g}$, "
        rf"$k_\parallel\rho_i={settings['kz_rhoi']:g}$",
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(PDF_PATH, dpi=600, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote {PDF_PATH}")


if __name__ == "__main__":
    main()
