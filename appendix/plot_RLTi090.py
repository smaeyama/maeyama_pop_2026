#!/usr/bin/env python
"""Plot the R/LTi=90 appendix dispersion figure."""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

APPENDIX_DIR = Path(__file__).resolve().parent
REPO_ROOT = APPENDIX_DIR.parent
DATA_PATH = APPENDIX_DIR / "data" / "RLTi090.pkl"
PDF_PATH = APPENDIX_DIR / "pdf" / "RLTi090.pdf"


def main() -> None:
    with DATA_PATH.open("rb") as f:
        data = pickle.load(f)

    plt.style.use(REPO_ROOT / "nature_style.txt")

    _ky, _kl, _debye2, _rho_star, ms, _es, _ns, Ts, *_ = data["param"]
    branches = data["branches"]
    legend = data["root_labels"]
    linestyle = ["--", "-", ":", "-."]
    scale_factor = 1 / np.sqrt(ms[1] * Ts[1] / (ms[0] * Ts[0]))

    PDF_PATH.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(6, 2.4), dpi=600)
    ax = fig.add_subplot(121)
    for i, branch in enumerate(branches):
        ky = branch["ky"]
        omega_r = branch["omega_r"]
        gamma = branch["gamma"]
        mask = (gamma > -10) & (ky > 0.1)
        ax.plot(ky[mask], omega_r[mask], linestyle[i])
    ax.set_xlabel(r"Perpendicular wavenumber $k_y \rho_\mathrm{ti}$")
    ax.set_ylabel(r"Real frequency $\omega_\mathrm{r}$ [$v_\mathrm{ti}/R$]")
    ax.axhline(0, lw=0.5, c="k", dashes=(4, 2))
    ax.set_xscale("log")
    ax.set_xlim(None, None)
    ax.set_ylim(-100, 2000)
    ax2 = ax.twiny()
    x1_min, x1_max = ax.get_xlim()
    ax2.set_xlim(x1_min * scale_factor, x1_max * scale_factor)
    ax2.set_xlabel(r"$k_y \rho_\mathrm{te}$")
    ax2.set_xscale("log")
    ax.grid(lw=0.5)
    ax.legend(legend, loc="lower left", bbox_to_anchor=(0, 0.08))

    ax = fig.add_subplot(122)
    vmax = 0.0
    for i, branch in enumerate(branches):
        ky = branch["ky"]
        gamma = branch["gamma"]
        mask = (gamma > -10) & (ky > 0.1)
        ax.plot(ky[mask], gamma[mask], linestyle[i])
        vmax = max(vmax, np.nanmax(gamma))
    ax.set_xlabel(r"Perpendicular wavenumber $k_y \rho_\mathrm{ti}$")
    ax.set_ylabel(r"Linear growthrate $\gamma$ [$v_\mathrm{ti}/R$]")
    ax.axhline(0, lw=0.5, c="k", dashes=(4, 2))
    ax.set_xscale("log")
    ax.set_xlim(None, None)
    ax.set_ylim(-vmax, vmax)
    ax.set_yscale("log")
    ax.set_ylim(0.3, 300)
    ax2 = ax.twiny()
    x1_min, x1_max = ax.get_xlim()
    ax2.set_xlim(x1_min * scale_factor, x1_max * scale_factor)
    ax2.set_xlabel(r"$k_y \rho_\mathrm{te}$")
    ax2.set_xscale("log")
    ax.grid(lw=0.5)
    ax.legend(legend, loc="upper left")

    fig.tight_layout()
    fig.savefig(PDF_PATH, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {PDF_PATH}")


if __name__ == "__main__":
    main()
