#!/usr/bin/env python3
"""Generate standalone Spanish ROC-AUC learning curve (Exp 4 GA-QSVM vs. Classical RBF)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BG_CANVAS = "#FAFAFC"
PURPLE = "#3B1C5A"
VIOLET = "#7C3AED"
TEAL = "#0D9488"
BLUE = "#1D4ED8"
ORANGE = "#D97706"
PINK = "#DB2777"
GOLD = "#CA8A04"

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.edgecolor": "#4B5563",
    "axes.linewidth": 0.85,
    "figure.facecolor": BG_CANVAS,
    "axes.facecolor": "#FFFFFF",
})


def find_exp04_learning_csv() -> Path:
    candidates: list[Path] = []
    for root in (Path("results"), Path("data")):
        if root.exists():
            candidates.extend(root.rglob("table05_evolved_learning_curves.csv"))
    prod = [p for p in candidates if "dry_run" not in str(p).lower()]
    pool = prod if prod else candidates
    if not pool:
        raise FileNotFoundError("No se encontró 'table05_evolved_learning_curves.csv' en ./results/.")
    pool.sort(key=lambda p: ("_latest" in str(p).lower(), p.stat().st_mtime), reverse=True)
    return pool[0]


def style_for_model(model_id: str, model_label: str) -> tuple[str, str, str, str, float]:
    key = f"{model_id} {model_label}".lower()
    if "rbf" in key or "classical" in key:
        return ("SVM RBF clásico", "#111827", "s", "--", 2.3)
    if "pqk" in key and "pareto3d" in key.replace("-", "").replace("_", ""):
        return ("GA-PQK (Pareto-3D)", TEAL, "D", "-", 2.1)
    if "pqk" in key and "pareto2d" in key.replace("-", "").replace("_", ""):
        return ("GA-PQK (Pareto-2D)", BLUE, "o", "--", 2.2)
    if "pqk" in key and "single" in key:
        return ("GA-PQK (Monoobjetivo)", ORANGE, "^", "-.", 1.9)
    if "fqk" in key and "pareto3d" in key.replace("-", "").replace("_", ""):
        return ("GA-FQK (Pareto-3D)", PINK, "v", "-", 1.8)
    if "fqk" in key and "single" in key:
        return ("GA-FQK (Monoobjetivo)", GOLD, "P", ":", 1.8)
    return (model_label or model_id, VIOLET, "o", "-", 1.8)


def main() -> None:
    csv_path = find_exp04_learning_csv()
    df = pd.read_csv(csv_path)

    fig, ax = plt.subplots(figsize=(6.5, 4.4))

    # Zona sombreada de ventaja cuántica en datos escasos (N <= 200)
    ax.axvspan(88, 225, color="#EDE9FE", alpha=0.58, zorder=0)
    ax.text(
        142, 0.847,
        "Ventaja GA-PQK\n($N \\leq 200$)",
        fontsize=8.5, color=PURPLE, ha="center", va="top", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#C4B5FD", alpha=0.92),
        zorder=5,
    )

    # Línea vertical sutil en el punto de cruce (N ~ 400)
    ax.axvline(400, color="#6B7280", linestyle=":", linewidth=1.2, zorder=1)
    ax.text(425, 0.757, "Cruce\n$N \\approx 400$", fontsize=8.0, color="#4B5563", ha="left", va="bottom", fontweight="bold")

    # Orden de trazado (RBF al final para quedar arriba visualmente)
    unique_ids = list(df["model_id"].drop_duplicates())
    unique_ids.sort(key=lambda m: (1 if "rbf" in m.lower() or "classical" in m.lower() else 0))

    for mid in unique_ids:
        sub = df[df["model_id"] == mid].sort_values("n_train")
        lbl_raw = str(sub["model_label"].iloc[0]) if "model_label" in sub.columns else mid
        label, color, marker, ls, lw = style_for_model(mid, lbl_raw)

        x = sub["n_train"].to_numpy(dtype=float)
        y = sub["roc_auc_mean"].to_numpy(dtype=float)
        std = sub["roc_auc_std"].fillna(0.0).to_numpy(dtype=float)

        ax.plot(x, y, label=label, color=color, marker=marker, linestyle=ls, linewidth=lw, markersize=5.6, zorder=4)
        ax.fill_between(x, y - std, y + std, color=color, alpha=0.14 if "RBF" in label else 0.10, zorder=2)

    ticks = sorted(df["n_train"].unique().astype(int).tolist())
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks], fontsize=9.0)
    ax.minorticks_off()
    ax.set_xlim(88, 2250)
    ax.set_ylim(0.748, 0.854)
    ax.set_xlabel("Tamaño del conjunto de entrenamiento ($N_{\\mathrm{train}}$)", fontsize=10.2)
    ax.set_ylabel("ROC-AUC en holdout\\_10k", fontsize=10.2)
    ax.set_title("GA-QSVM evolucionado vs. SVM RBF clásico (SUSY, 8 qubits)", fontsize=10.8, fontweight="bold", color="#1E1B2E")
    ax.grid(True, linestyle="--", alpha=0.42)
    ax.tick_params(labelsize=9.0)
    ax.legend(loc="lower right", fontsize=8.1, frameon=True, facecolor="white", edgecolor="#D1D5DB", framealpha=0.95)

    out_pdf = Path("slide/figures/slide_fig10_evolved_learning_roc_auc.pdf")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[OK] Generada: {out_pdf} (desde {csv_path})")


if __name__ == "__main__":
    main()
