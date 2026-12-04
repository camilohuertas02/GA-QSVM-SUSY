#!/usr/bin/env python3
"""Generate matched-aspect single-panel figures for merged Section 4 slide (depth + learning ROC-AUC)."""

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


def find_artifact_file(filename: str, prefer_tokens: tuple[str, ...] = ()) -> Path:
    candidates: list[Path] = []
    for root in (Path("results"), Path("data")):
        if root.exists():
            candidates.extend(root.rglob(filename))
    prod = [p for p in candidates if "dry_run" not in str(p).lower()]
    pool = prod if prod else candidates
    if not pool:
        raise FileNotFoundError(f"No se encontró '{filename}' en ./results/.")

    def rank(path: Path) -> tuple[int, int, float]:
        s = str(path).lower()
        return (1 if "_latest" in s else 0, sum(tok.lower() in s for tok in prefer_tokens), path.stat().st_mtime)

    pool.sort(key=rank, reverse=True)
    return pool[0]


def find_exp04_generation_csv() -> Path | None:
    root = Path("results")
    if not root.exists():
        return None
    for p in sorted(root.rglob("*.csv"), key=lambda x: ("_latest" in str(x).lower(), x.stat().st_mtime), reverse=True):
        s = str(p).lower()
        if "dry_run" in s or "exp04" not in s:
            continue
        try:
            cols = set(pd.read_csv(p, nrows=2).columns)
        except Exception:
            continue
        if "generation" in cols and any("depth" in c for c in cols) and any("roc_auc" in c or "auc" in c for c in cols):
            return p
    return None


def make_depth_panel(out_pdf: Path) -> None:
    gen_csv = find_exp04_generation_csv()
    fig, ax = plt.subplots(figsize=(5.9, 3.85))

    mode_styles = [
        ("pareto_3d", "Pareto 3D (NSGA-II)", TEAL, "-", 2.3),
        ("pareto_2d", "Pareto 2D (NSGA-II)", BLUE, "--", 2.0),
        ("single_obj", "Monoobjetivo (GA)", ORANGE, "-", 2.0),
        ("random_search", "Búsqueda aleatoria", "#6B7280", ":", 1.8),
    ]

    if gen_csv is not None:
        df = pd.read_csv(gen_csv)
        if "kernel" in df.columns:
            df = df[df["kernel"].str.lower() == "pqk"].copy()

        mode_col = next((c for c in ("mode_name", "mode", "strategy") if c in df.columns), None)
        depth_col = next(
            (c for c in ("mean_transpiled_depth_mean", "elite_transpiled_depth_mean", "mean_transpiled_depth", "elite_transpiled_depth", "transpiled_depth_mean") if c in df.columns),
            None,
        )
        depth_std_col = next(
            (c for c in ("mean_transpiled_depth_std", "elite_transpiled_depth_std", "transpiled_depth_std") if c in df.columns),
            None,
        )

        if mode_col and depth_col:
            has_seed = "seed" in df.columns and depth_std_col is None
            for mode_key, label, color, ls, lw in mode_styles:
                sub = df[df[mode_col].astype(str).str.lower().str.contains(mode_key.replace("_", ".*"), regex=True)]
                if sub.empty:
                    continue
                if has_seed:
                    g = sub.groupby("generation", as_index=False).agg(
                        dep_m=(depth_col, "mean"),
                        dep_s=(depth_col, "std"),
                    ).sort_values("generation")
                    x = g["generation"].to_numpy()
                    ym, ys = g["dep_m"].to_numpy(), g["dep_s"].fillna(0.0).to_numpy()
                else:
                    g = sub.sort_values("generation")
                    x = g["generation"].to_numpy()
                    ym = g[depth_col].to_numpy()
                    ys = g[depth_std_col].fillna(0.0).to_numpy() if depth_std_col else np.zeros_like(ym)

                ax.plot(x, ym, label=label, color=color, linestyle=ls, linewidth=lw)
                if np.any(ys > 0):
                    ax.fill_between(x, np.maximum(0, ym - ys), ym + ys, color=color, alpha=0.14)

            ax.text(
                0.97, 0.72,
                "A igual precisión\n($\\mathrm{AUC}_{\\mathrm{val}}\\approx 0.86$)",
                transform=ax.transAxes,
                fontsize=8.2, color=PURPLE, ha="right", va="center", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.26", facecolor="#EDE9FE", edgecolor="#C4B5FD", alpha=0.95),
            )
            ax.set_xlabel("Generación", fontsize=10.0)
            ax.set_ylabel("Profundidad transpilada ($d_{\\mathrm{tr}}$)", fontsize=10.0)
            ax.set_title("Compresión evolutiva de profundidad (PQK)", fontsize=10.6, fontweight="bold", color="#1E1B2E")
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.tick_params(labelsize=9.0)
            ax.legend(loc="center right", bbox_to_anchor=(0.985, 0.43), fontsize=8.1, frameon=True, facecolor="white", edgecolor="#D1D5DB")

            fig.tight_layout()
            fig.savefig(out_pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
            plt.close(fig)
            print(f"[OK] {out_pdf} (desde {gen_csv})")
            return

    # Respaldo si no hubiera CSV por generación
    t1_path = find_artifact_file("table01_evolution_mode_ablation.csv", ("exp04", "pareto"))
    t1 = pd.read_csv(t1_path)
    sub = t1[t1["kernel"].str.lower() == "pqk"]
    order = [
        ("random_search", "Azar", "#6B7280"),
        ("single_obj", "Monoobj.", ORANGE),
        ("pareto_2d", "Pareto 2D", BLUE),
        ("pareto_3d", "Pareto 3D", TEAL),
    ]
    labels, deps, errs, cols = [], [], [], []
    for k, lbl, c in order:
        r = sub[sub["mode_name"].astype(str).str.lower().str.contains(k)]
        if r.empty:
            continue
        labels.append(lbl)
        deps.append(float(r.iloc[0]["elite_transpiled_depth_mean"]))
        errs.append(float(r.iloc[0]["elite_transpiled_depth_std"]))
        cols.append(c)

    x = np.arange(len(labels))
    bars = ax.bar(x, deps, yerr=errs, capsize=4, color=cols, edgecolor="#1E1B2E", width=0.56)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.0)
    ax.set_ylabel("Profundidad transpilada ($d_{\\mathrm{tr}}$)", fontsize=10.0)
    ax.set_title("Compresión evolutiva de profundidad (PQK)", fontsize=10.6, fontweight="bold", color="#1E1B2E")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for b, v, e in zip(bars, deps, errs):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[OK] {out_pdf} (resumen desde {t1_path})")


def style_for_model(model_id: str, model_label: str) -> tuple[str, str, str, str, float]:
    key = f"{model_id} {model_label}".lower()
    if "rbf" in key or "classical" in key:
        return ("SVM RBF clásico", "#111827", "s", "--", 2.2)
    if "pqk" in key and "pareto3d" in key.replace("-", "").replace("_", ""):
        return ("GA-PQK (Pareto-3D)", TEAL, "D", "-", 2.0)
    if "pqk" in key and "pareto2d" in key.replace("-", "").replace("_", ""):
        return ("GA-PQK (Pareto-2D)", BLUE, "o", "--", 2.1)
    if "pqk" in key and "single" in key:
        return ("GA-PQK (Monoobj.)", ORANGE, "^", "-.", 1.8)
    if "fqk" in key and "pareto3d" in key.replace("-", "").replace("_", ""):
        return ("GA-FQK (Pareto-3D)", PINK, "v", "-", 1.7)
    if "fqk" in key and "single" in key:
        return ("GA-FQK (Monoobj.)", GOLD, "P", ":", 1.7)
    return (model_label or model_id, VIOLET, "o", "-", 1.7)


def make_learning_roc_auc_panel(out_pdf: Path) -> None:
    csv_path = find_artifact_file("table05_evolved_learning_curves.csv", ("exp04", "pareto"))
    df = pd.read_csv(csv_path)

    fig, ax = plt.subplots(figsize=(5.9, 3.85))

    ax.axvspan(88, 225, color="#EDE9FE", alpha=0.58, zorder=0)
    ax.text(
        142, 0.848,
        "Ventaja GA-PQK\n($N \\leq 200$)",
        fontsize=8.2, color=PURPLE, ha="center", va="top", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#C4B5FD", alpha=0.94),
        zorder=5,
    )

    ax.axvline(400, color="#6B7280", linestyle=":", linewidth=1.2, zorder=1)
    ax.text(425, 0.756, "Cruce\n$N \\approx 400$", fontsize=7.9, color="#4B5563", ha="left", va="bottom", fontweight="bold")

    unique_ids = list(df["model_id"].drop_duplicates())
    unique_ids.sort(key=lambda m: (1 if "rbf" in m.lower() or "classical" in m.lower() else 0))

    for mid in unique_ids:
        sub = df[df["model_id"] == mid].sort_values("n_train")
        lbl_raw = str(sub["model_label"].iloc[0]) if "model_label" in sub.columns else mid
        label, color, marker, ls, lw = style_for_model(mid, lbl_raw)

        x = sub["n_train"].to_numpy(dtype=float)
        y = sub["roc_auc_mean"].to_numpy(dtype=float)
        std = sub["roc_auc_std"].fillna(0.0).to_numpy(dtype=float)

        ax.plot(x, y, label=label, color=color, marker=marker, linestyle=ls, linewidth=lw, markersize=5.2, zorder=4)
        ax.fill_between(x, y - std, y + std, color=color, alpha=0.14 if "RBF" in label else 0.10, zorder=2)

    ticks = sorted(df["n_train"].unique().astype(int).tolist())
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks], fontsize=8.8)
    ax.minorticks_off()
    ax.set_xlim(88, 2250)
    ax.set_ylim(0.748, 0.854)
    ax.set_xlabel("Tamaño de entrenamiento ($N_{\\mathrm{train}}$)", fontsize=10.0)
    ax.set_ylabel("ROC-AUC en holdout_10k", fontsize=10.0)
    ax.set_title("Escalamiento muestral: GA-QSVM vs. SVM RBF", fontsize=10.6, fontweight="bold", color="#1E1B2E")
    ax.grid(True, linestyle="--", alpha=0.42)
    ax.tick_params(labelsize=8.8)
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#D1D5DB", framealpha=0.95)

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[OK] {out_pdf} (desde {csv_path})")


def main() -> None:
    out_dir = Path("slide/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    make_depth_panel(out_dir / "slide_fig09_pareto_depth_pqk.pdf")
    make_learning_roc_auc_panel(out_dir / "slide_fig10_evolved_learning_roc_auc.pdf")


if __name__ == "__main__":
    main()
