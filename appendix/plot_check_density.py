#!/usr/bin/env python
"""Plot the appendix check-density figure from generated pickle data."""

from __future__ import annotations

import os
import pickle
from pathlib import Path

APPENDIX_DIR = Path(__file__).resolve().parent
REPO_ROOT = APPENDIX_DIR.parent
DATA_PATH = APPENDIX_DIR / "data" / "check_density.pkl"
PDF_PATH = APPENDIX_DIR / "pdf" / "check_density.pdf"

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path("/tmp") / "matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402


def load_data(path: Path = DATA_PATH) -> dict:
    with path.open("rb") as f:
        return pickle.load(f)


def plot_check_density(data: dict, output_path: Path = PDF_PATH) -> None:
    plt.style.use(REPO_ROOT / "nature_style.txt")

    omega = data["omega"]
    ibw_root = data["ibw_root"]
    electron = data["electron_charge_density"]
    ion = data["ion_charge_density"]
    dispersion = data["dispersion"]

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(3.2, 2.4), dpi=600)
    ax = fig.add_subplot(111)
    ax.plot(omega.real, electron.real, "-")
    ax.plot(omega.real, ion.real, "--")
    ax.plot(omega.real, dispersion.real, ":")
    ax.legend(
        [
            r"Re[$-e n_\mathrm{e}(\omega)$]",
            r"Re[$e n_\mathrm{i}(\omega)$]",
            r"Re[$D(\omega)$]",
        ],
        loc="lower right"
    )
    ax.set_xlabel(
        r"Real frequency $\mathrm{Re}[\omega]$"
        + r" ($\mathrm{Im}[\omega]=$"
        + f"{ibw_root.imag:.2f}"
        + " fixed)"
    )
    ax.set_ylabel(r"Real part of dispersion relation")
    ax.set_xlim(omega.real.min(), omega.real.max())
    ax.axhline(0, c="k", lw=0.5)
    fig.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    data = load_data()
    plot_check_density(data)
    print(f"Wrote {PDF_PATH}")


if __name__ == "__main__":
    main()
