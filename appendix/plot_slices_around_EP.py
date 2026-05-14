#!/usr/bin/env python
"""Plot direct slices through the exceptional point."""

from __future__ import annotations

import os
import pickle
from pathlib import Path

APPENDIX_DIR = Path(__file__).resolve().parent
REPO_ROOT = APPENDIX_DIR.parent
DATA_PATH = APPENDIX_DIR / "data" / "slices_around_EP.pkl"
PDF_PATH = APPENDIX_DIR / "pdf" / "slices_around_EP.pdf"

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path("/tmp") / "matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def model_roots(ky: np.ndarray, kl: np.ndarray, data: dict) -> tuple[np.ndarray, np.ndarray]:
    ky_ep = data["ep"]["ky"]
    kl_ep = data["ep"]["kl"]
    omega_ep = data["ep"]["omega"]
    coef_mean = data["model"]["coef_mean"]
    coef_diff_sq = data["model"]["coef_diff_sq"]

    omega_mean = omega_ep + coef_mean[0] * (ky - ky_ep) + coef_mean[1] * (kl - kl_ep)
    omega_diff_sq = coef_diff_sq[0] * (ky - ky_ep) + coef_diff_sq[1] * (kl - kl_ep)
    omega_diff = np.sqrt(omega_diff_sq + 0j)
    return omega_mean + omega_diff / 2, omega_mean - omega_diff / 2


def scatter_roots(ax, x: np.ndarray, omega_0: np.ndarray, omega_1: np.ndarray, part: str) -> None:
    y0 = omega_0.real if part == "real" else omega_0.imag
    y1 = omega_1.real if part == "real" else omega_1.imag
    ax.scatter(x, y0, marker=".", s=8, c="C0", label="Dispersion")
    ax.scatter(x, y1, marker=".", s=8, c="C0")


def plot_model(ax, x: np.ndarray, omega_plus: np.ndarray, omega_minus: np.ndarray, part: str) -> None:
    y_plus = omega_plus.real if part == "real" else omega_plus.imag
    y_minus = omega_minus.real if part == "real" else omega_minus.imag
    ax.plot(x, y_plus, c="C1", label=r"Model $\omega_+$")
    ax.plot(x, y_minus, "--", c="C2", label=r"Model $\omega_-$")


def main() -> None:
    with DATA_PATH.open("rb") as f:
        data = pickle.load(f)

    plt.style.use(REPO_ROOT / "nature_style.txt")

    ky_fixed = data["slices"]["ky_fixed"]
    kl_fixed = data["slices"]["kl_fixed"]

    ky_for_kl_scan = ky_fixed["ky"]
    kl_scan = ky_fixed["kl"]
    model_plus_kl, model_minus_kl = model_roots(ky_for_kl_scan, kl_scan, data)

    ky_scan = kl_fixed["ky"]
    kl_for_ky_scan = kl_fixed["kl"]
    model_plus_ky, model_minus_ky = model_roots(ky_scan, kl_for_ky_scan, data)

    PDF_PATH.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(6, 4.2), dpi=600)

    ax1 = fig.add_subplot(2, 2, 1)
    scatter_roots(ax1, kl_scan, ky_fixed["omega_0"], ky_fixed["omega_1"], "real")
    plot_model(ax1, kl_scan, model_plus_kl, model_minus_kl, "real")
    ax1.set_xlabel(r"$k_\parallel R$")
    ax1.set_ylabel(r"Frequency $\omega_\mathrm{r} [v_\mathrm{ti}/R]$")
    ax1.legend(loc="lower right")

    ax2 = fig.add_subplot(2, 2, 2)
    scatter_roots(ax2, kl_scan, ky_fixed["omega_0"], ky_fixed["omega_1"], "imag")
    plot_model(ax2, kl_scan, model_plus_kl, model_minus_kl, "imag")
    ax2.set_xlabel(r"$k_\parallel R$")
    ax2.set_ylabel(r"Growth rate $\gamma [v_\mathrm{ti}/R]$")
    ax2.legend(loc="center right")

    ax3 = fig.add_subplot(2, 2, 3)
    scatter_roots(ax3, ky_scan, kl_fixed["omega_0"], kl_fixed["omega_1"], "real")
    plot_model(ax3, ky_scan, model_plus_ky, model_minus_ky, "real")
    ax3.set_xlabel(r"$k_y\rho_\mathrm{ti}$")
    ax3.set_ylabel(r"Frequency $\omega_\mathrm{r} [v_\mathrm{ti}/R]$")
    ax3.legend(loc="lower right")

    ax4 = fig.add_subplot(2, 2, 4)
    scatter_roots(ax4, ky_scan, kl_fixed["omega_0"], kl_fixed["omega_1"], "imag")
    plot_model(ax4, ky_scan, model_plus_ky, model_minus_ky, "imag")
    ax4.set_xlabel(r"$k_y\rho_\mathrm{ti}$")
    ax4.set_ylabel(r"Growth rate $\gamma [v_\mathrm{ti}/R]$")
    ax4.legend(loc="center right")
    ax4.set_ylim(-10, None)

    labels = ["(a)", "(b)", "(c)", "(d)"]
    pos_y = [0.95, 0.9, 0.9, 0.95]
    for ax, label, y in zip([ax1, ax2, ax3, ax4], labels, pos_y):
        ax.text(
            0.03,
            y,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(PDF_PATH, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {PDF_PATH}")


if __name__ == "__main__":
    main()
