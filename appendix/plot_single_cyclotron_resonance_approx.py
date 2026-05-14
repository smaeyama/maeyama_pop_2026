#!/usr/bin/env python
"""Plot the single-cyclotron-resonance appendix figure from pickle data."""

from __future__ import annotations

import pickle
import os
from pathlib import Path

APPENDIX_DIR = Path(__file__).resolve().parent
REPO_ROOT = APPENDIX_DIR.parent
DATA_DIR = APPENDIX_DIR / "data"
PDF_DIR = APPENDIX_DIR / "pdf"
DATA_PREFIX = "single_cyclotron_resonance_approx"
MODEL_PATHS = [
    DATA_DIR / f"{DATA_PREFIX}_fullkinetic.pkl",
    DATA_DIR / f"{DATA_PREFIX}_fullkinetic_kl0.pkl",
    DATA_DIR / f"{DATA_PREFIX}_single_resonance_kl0.pkl",
]
ANALYTIC_PATH = DATA_DIR / f"{DATA_PREFIX}_analytic.pkl"
PDF_PATH = PDF_DIR / f"{DATA_PREFIX}.pdf"

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path("/tmp") / "matplotlib-cache"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def load_pickle(path: Path) -> dict:
    with path.open("rb") as f:
        return pickle.load(f)


def set_twin_xaxis(ax: plt.Axes, scale_factor: float) -> None:
    ax2 = ax.twiny()
    x1_min, x1_max = ax.get_xlim()
    ax2.set_xlim(x1_min * scale_factor, x1_max * scale_factor)
    ax2.set_xlabel(r"$k_y \rho_\mathrm{te}$")
    ax2.set_xscale("log")


def plot_model_branch(ax: plt.Axes, data: dict, ordinate: str) -> None:
    branch = data["branch"]
    ky = branch["ky"]
    gamma = branch["gamma"]
    values = branch[ordinate]
    mask = gamma > -10.0
    ax.plot(
        ky[mask],
        values[mask],
        data["linestyle"],
        label=data["label"],
    )


def main() -> None:
    model_data = [load_pickle(path) for path in MODEL_PATHS]
    analytic = load_pickle(ANALYTIC_PATH)

    plt.style.use(REPO_ROOT / "nature_style.txt")
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    _ky, _kl, _debye2, _rho_star, ms, _es, _ns, Ts, *_ = model_data[0]["param"]
    scale_factor = np.sqrt(ms[0] * Ts[0] / (ms[1] * Ts[1]))

    fig = plt.figure(figsize=(6, 2.4), dpi=600)

    ax = fig.add_subplot(121)
    for data in model_data:
        plot_model_branch(ax, data, "omega_r")
    ax.plot(
        analytic["kperp"],
        analytic["omega_r"],
        analytic["linestyle"],
        label=analytic["label"],
    )
    ax.set_xlabel(r"Perpendicular wavenumber $k_y \rho_\mathrm{a}$")
    ax.set_ylabel(r"Real frequency $\omega_\mathrm{r}$ [$c_\mathrm{a}/R$]")
    ax.axhline(0, lw=0.5, c="k", dashes=(4, 2))
    ax.set_xscale("log")
    ax.set_xlim(0.2, 250.0)
    ax.set_ylim(-100.0, 2000.0)
    set_twin_xaxis(ax, scale_factor)
    ax.grid(lw=0.5)
    ax.legend()

    ax = fig.add_subplot(122)
    for data in model_data:
        plot_model_branch(ax, data, "gamma")
    ax.plot(
        analytic["kperp"],
        analytic["gamma"],
        analytic["linestyle"],
        label=analytic["label"],
    )
    ax.set_xlabel(r"Perpendicular wavenumber $k_y \rho_\mathrm{a}$")
    ax.set_ylabel(r"Linear growthrate $\gamma$ [$c_\mathrm{a}/R$]")
    ax.axhline(0, lw=0.5, c="k", dashes=(4, 2))
    ax.set_xscale("log")
    ax.set_xlim(0.2, 250.0)
    ax.set_yscale("log")
    ax.set_ylim(0.3, 300.0)
    set_twin_xaxis(ax, scale_factor)
    ax.grid(lw=0.5)
    ax.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(PDF_PATH, dpi=600, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote {PDF_PATH}")


if __name__ == "__main__":
    main()
