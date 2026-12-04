#!/usr/bin/env python3
"""Generate a clean 3-panel representative SUSY kinematic figure (1 per physical regime)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

BG_CANVAS = "#FAFAFC"
BLUE = "#1D4ED8"
RED = "#DC2626"
PURPLE = "#3B1C5A"

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.edgecolor": "#4B5563",
    "axes.linewidth": 0.85,
    "figure.facecolor": BG_CANVAS,
    "axes.facecolor": "#FFFFFF",
})


def find_dev_csv() -> Path:
    candidates: list[Path] = []
    for root in (Path("results"), Path("data")):
        if root.exists():
            candidates.extend(root.rglob("susy_dev_50k_stratified.csv"))
    prod = [p for p in candidates if "dry_run" not in str(p).lower()]
    pool = prod if prod else candidates
    if not pool:
        raise FileNotFoundError("No se encontró 'susy_dev_50k_stratified.csv' en ./results/ ni ./data/.")
    pool.sort(key=lambda p: ("_latest" in str(p).lower(), p.stat().st_mtime), reverse=True)
    return pool[0]


def plot_panel(
    ax: plt.Axes,
    x_bg: np.ndarray,
    x_sig: np.ndarray,
    title: str,
    xlabel: str,
    clip_p995: bool = False,
    show_legend: bool = False,
) -> None:
    if clip_p995:
        hi = float(np.percentile(np.concatenate([x_bg, x_sig]), 99.5))
        lo = 0.0
        x_bg = x_bg[x_bg <= hi]
        x_sig = x_sig[x_sig <= hi]
    else:
        both = np.concatenate([x_bg, x_sig])
        lo, hi = float(np.min(both)), float(np.max(both))

    bins = np.linspace(lo, hi, 38)
    ax.hist(x_bg, bins=bins, density=True, color=BLUE, alpha=0.18, edgecolor="none")
    ax.hist(x_sig, bins=bins, density=True, color=RED, alpha=0.18, edgecolor="none")

    rng = np.random.default_rng(42)
    bg_s = rng.choice(x_bg, size=min(8000, len(x_bg)), replace=False)
    sg_s = rng.choice(x_sig, size=min(8000, len(x_sig)), replace=False)

    grid = np.linspace(lo, hi, 240)
    kde_bg = gaussian_kde(bg_s)(grid)
    kde_sig = gaussian_kde(sg_s)(grid)

    ax.plot(grid, kde_bg, color=BLUE, lw=2.0, linestyle="-", label="Fondo (0)")
    ax.plot(grid, kde_sig, color=RED, lw=2.0, linestyle="--", label="Señal SUSY (1)")

    ax.set_xlim(lo, hi)
    ax.set_title(title, fontsize=9.8, fontweight="bold", color="#1E1B2E", pad=5)
    ax.set_xlabel(xlabel, fontsize=9.2)
    ax.set_ylabel("Densidad", fontsize=8.8)
    ax.tick_params(labelsize=8.2)
    ax.grid(True, linestyle="--", alpha=0.38)

    if show_legend:
        ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#D1D5DB")


def main() -> None:
    csv_path = find_dev_csv()
    df = pd.read_csv(csv_path)

    label_col = next((c for c in ("signal", "label", "target", "y", "class") if c in df.columns), df.columns[0])
    y = df[label_col].to_numpy(dtype=int)

    # Resolver columnas (por nombre o posición en las 8 crudas)
    non_label = [c for c in df.columns if c != label_col]
    col_et = "missing_energy_magnitude" if "missing_energy_magnitude" in df.columns else non_label[6]
    col_eta = "lepton_1_eta" if "lepton_1_eta" in df.columns else non_label[1]
    col_phi = "lepton_1_phi" if "lepton_1_phi" in df.columns else non_label[2]

    fig = plt.figure(figsize=(6.9, 4.75))
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.46, wspace=0.58)

    ax1 = fig.add_subplot(gs[0, 0:2])
    ax2 = fig.add_subplot(gs[0, 2:4])
    ax3 = fig.add_subplot(gs[1, 1:3])

    et = df[col_et].to_numpy(dtype=float)
    eta = df[col_eta].to_numpy(dtype=float)
    phi = df[col_phi].to_numpy(dtype=float)

    plot_panel(
        ax1, et[y == 0], et[y == 1],
        title="1) Cola pesada: $E_T^{\\mathrm{miss}}$",
        xlabel="Energía faltante $E_T^{\\mathrm{miss}}$ ($\\leq P_{99.5}$)",
        clip_p995=True,
        show_legend=True,
    )
    plot_panel(
        ax2, eta[y == 0], eta[y == 1],
        title="2) Simetría central: $\\eta_1$",
        xlabel="Pseudorrapidez $\\eta_1$",
        clip_p995=False,
    )
    plot_panel(
        ax3, phi[y == 0], phi[y == 1],
        title="3) Simetría azimutal: $\\phi_1$",
        xlabel="Ángulo azimutal $\\phi_1$",
        clip_p995=False,
    )

    out_pdf = Path("slide/figures/slide_fig03_susy_3regimes.pdf")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[OK] Generada: {out_pdf} (desde {csv_path})")


if __name__ == "__main__":
    main()
