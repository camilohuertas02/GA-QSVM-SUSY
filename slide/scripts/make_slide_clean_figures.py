#!/usr/bin/env python3
"""Generate 5 clean, Spanish-language Beamer figures from Exp 3-6 official artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import pearsonr, spearmanr

# Estilo visual coherente con el tema Metropolis morado
PURPLE = "#3B1C5A"
VIOLET = "#7C3AED"
TEAL = "#0D9488"
BLUE = "#1D4ED8"
ORANGE = "#D97706"
RED = "#DC2626"
SLATE = "#4B5563"
BG_CANVAS = "#FAFAFC"

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.edgecolor": "#4B5563",
    "axes.linewidth": 0.85,
    "figure.facecolor": BG_CANVAS,
    "axes.facecolor": "#FFFFFF",
})


def find_artifact_file(filename: str, prefer_tokens: tuple[str, ...] = ()) -> Path:
    """Find a file under results/ (or data/), prioritizing _latest and excluding dry_run."""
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


# ---------------------------------------------------------
# FIGURA 1 (Diapositiva 10): Concentración del kernel (Exp 3)
# ---------------------------------------------------------
def make_fig_kernel_concentration(out_pdf: Path) -> None:
    csv_path = find_artifact_file("table_03_kernel_geometry_diagnostics.csv", ("exp03", "qsvm"))
    df = pd.read_csv(csv_path)

    fig, ax = plt.subplots(figsize=(6.4, 4.35))

    # Zona de colapso exponencial (roja suave abajo)
    ax.axhspan(1e-5, 2e-4, color="#FEE2E2", alpha=0.52, zorder=0)
    # Cuadro rojo ubicado en la esquina inferior izquierda (100% libre de curvas y flechas)
    ax.text(
        4, 1.55e-5,
        "Colapso a matriz identidad\n($\\mathrm{Var}\\approx 1.85\\times 10^{-5}$, 100% SV)",
        fontsize=8.2, color="#991B1B", ha="left", va="bottom", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#FCA5A5", alpha=0.95),
        zorder=6,
    )

    # Zona útil (lila suave arriba)
    ax.axhspan(2e-3, 6.8e-2, color="#EDE9FE", alpha=0.45, zorder=0)
    ax.text(
        171, 4.9e-2,
        "Zona útil: kernel con contraste",
        fontsize=8.6, color=PURPLE, ha="right", va="top", fontweight="bold",
        zorder=5,
    )

    for kernel, label, color, marker, ls in [
        ("fqk", "FQK (solapamiento global)", BLUE, "^", "-"),
        ("pqk", "PQK (proyección local)", ORANGE, "v", "--"),
    ]:
        sub = df[df["kernel"].str.lower() == kernel].sort_values(["n_cx", "off_diag_var"])
        ax.scatter(
            sub["n_cx"], sub["off_diag_var"],
            color=color, marker=marker, s=48, alpha=0.92, zorder=4, label=label, edgecolors="white", linewidth=0.4,
        )
        grp = sub.groupby("n_cx", as_index=False)["off_diag_var"].median().sort_values("n_cx")
        ax.plot(grp["n_cx"], grp["off_diag_var"], color=color, linestyle=ls, linewidth=1.7, alpha=0.78, zorder=3)

    # Anotar ZZ-Full (r=3) desde el espacio blanco despejado arriba-derecha, sin cruzar nada
    fqk_min = df[df["kernel"].str.lower() == "fqk"].sort_values("off_diag_var").iloc[0]
    ax.annotate(
        "ZZ-Full ($r=3$)\n$n_{\\mathrm{CX}}=168$",
        xy=(fqk_min["n_cx"], fqk_min["off_diag_var"]),
        xytext=(146, 5.8e-4),
        ha="center", va="center",
        fontsize=8.3, color="#7F1D1D", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#FECACA", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.35, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )

    ax.set_yscale("log")
    ax.set_xlim(-6, 176)
    ax.set_ylim(1.1e-5, 6.8e-2)
    ax.set_xlabel("Número de compuertas entrelazantes ($n_{\\mathrm{CX}}$)", fontsize=10.5)
    ax.set_ylabel("Varianza fuera de diagonal $\\mathrm{Var}(K_{i\\neq j})$", fontsize=10.5)
    ax.set_title("Concentración del kernel en 36 circuitos fijos (SUSY, 8 qubits)", fontsize=10.8, fontweight="bold", color="#1E1B2E")
    ax.grid(True, which="major", linestyle="--", alpha=0.42)
    ax.tick_params(labelsize=9.2)
    # Leyenda subida a la banda lila superior derecha, despejando el centro
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.985, 0.87),
        fontsize=8.6,
        frameon=True,
        facecolor="white",
        edgecolor="#C4B5FD",
        framealpha=0.95,
    )

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[OK] {out_pdf} (desde {csv_path})")


# ---------------------------------------------------------
# FIGURA 2 (Diapositiva 12): Dinámica evolutiva PQK (Exp 4)
# ---------------------------------------------------------
def _find_exp04_generation_csv() -> Path | None:
    """Locate a per-generation convergence CSV inside Exp 4 production results, if available."""
    for root in (Path("results"),):
        if not root.exists():
            continue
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


def make_fig_pareto_convergence_pqk(out_pdf: Path) -> None:
    gen_csv = _find_exp04_generation_csv()

    mode_styles = [
        ("pareto_3d", "Pareto 3D (NSGA-II)", TEAL, "-", 2.3),
        ("pareto_2d", "Pareto 2D (NSGA-II)", BLUE, "--", 2.0),
        ("single_obj", "Monoobjetivo (GA)", ORANGE, "-", 2.0),
        ("random_search", "Búsqueda aleatoria", "#6B7280", ":", 1.8),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.35))

    if gen_csv is not None:
        df = pd.read_csv(gen_csv)
        if "kernel" in df.columns:
            df = df[df["kernel"].str.lower() == "pqk"].copy()

        mode_col = next((c for c in ("mode_name", "mode", "strategy") if c in df.columns), None)
        auc_col = next((c for c in ("best_val_roc_auc_mean", "best_val_roc_auc", "val_roc_auc_mean", "best_roc_auc") if c in df.columns), None)
        auc_std_col = next((c for c in ("best_val_roc_auc_std", "val_roc_auc_std") if c in df.columns), None)
        depth_col = next((c for c in ("mean_transpiled_depth_mean", "elite_transpiled_depth_mean", "mean_transpiled_depth", "elite_transpiled_depth", "transpiled_depth_mean") if c in df.columns), None)
        depth_std_col = next((c for c in ("mean_transpiled_depth_std", "elite_transpiled_depth_std", "transpiled_depth_std") if c in df.columns), None)

        if mode_col and auc_col and depth_col:
            has_seed = "seed" in df.columns and auc_std_col is None
            for mode_key, label, color, ls, lw in mode_styles:
                sub = df[df[mode_col].astype(str).str.lower().str.contains(mode_key.replace("_", ".*"), regex=True)]
                if sub.empty:
                    continue
                if has_seed:
                    g = sub.groupby("generation", as_index=False).agg(
                        auc_m=(auc_col, "mean"),
                        auc_s=(auc_col, "std"),
                        dep_m=(depth_col, "mean"),
                        dep_s=(depth_col, "std"),
                    ).sort_values("generation")
                    x = g["generation"].to_numpy()
                    ym1, ys1 = g["auc_m"].to_numpy(), g["auc_s"].fillna(0.0).to_numpy()
                    ym2, ys2 = g["dep_m"].to_numpy(), g["dep_s"].fillna(0.0).to_numpy()
                else:
                    g = sub.sort_values("generation")
                    x = g["generation"].to_numpy()
                    ym1 = g[auc_col].to_numpy()
                    ys1 = g[auc_std_col].fillna(0.0).to_numpy() if auc_std_col else np.zeros_like(ym1)
                    ym2 = g[depth_col].to_numpy()
                    ys2 = g[depth_std_col].fillna(0.0).to_numpy() if depth_std_col else np.zeros_like(ym2)

                axes[0].plot(x, ym1, label=label, color=color, linestyle=ls, linewidth=lw)
                if np.any(ys1 > 0):
                    axes[0].fill_between(x, ym1 - ys1, ym1 + ys1, color=color, alpha=0.14)

                axes[1].plot(x, ym2, label=label, color=color, linestyle=ls, linewidth=lw)
                if np.any(ys2 > 0):
                    axes[1].fill_between(x, np.maximum(0, ym2 - ys2), ym2 + ys2, color=color, alpha=0.14)

            axes[0].set_title("(a) Misma precisión de validación (PQK)", fontsize=10.5, fontweight="bold", color="#1E1B2E")
            axes[0].set_xlabel("Generación", fontsize=9.8)
            axes[0].set_ylabel("Mejor ROC-AUC de validación", fontsize=9.8)
            axes[0].grid(True, linestyle="--", alpha=0.4)

            axes[1].set_title("(b) Compresión radical de profundidad (PQK)", fontsize=10.5, fontweight="bold", color="#1E1B2E")
            axes[1].set_xlabel("Generación", fontsize=9.8)
            axes[1].set_ylabel("Profundidad transpilada ($d_{\\mathrm{tr}}$)", fontsize=9.8)
            axes[1].grid(True, linestyle="--", alpha=0.4)
            axes[1].legend(loc="center right", fontsize=8.5, frameon=True, facecolor="white", edgecolor="#D1D5DB")

            fig.tight_layout(w_pad=1.8)
            fig.savefig(out_pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
            plt.close(fig)
            print(f"[OK] {out_pdf} (trayectorias por generación desde {gen_csv})")
            return

    # Respaldo limpio desde table01_evolution_mode_ablation.csv si no se guardó historia por generación
    t1_path = find_artifact_file("table01_evolution_mode_ablation.csv", ("exp04", "pareto"))
    t1 = pd.read_csv(t1_path)
    sub = t1[t1["kernel"].str.lower() == "pqk"].copy()

    order = [
        ("random_search", "Búsqueda\naleatoria", "#6B7280"),
        ("single_obj", "Monoobjetivo\n(m=0)", ORANGE),
        ("pareto_2d", "Pareto 2D\n(m=1)", BLUE),
        ("pareto_3d", "Pareto 3D\n(m=2)", TEAL),
    ]
    labels, aucs, auc_errs, deps, dep_errs, colors = [], [], [], [], [], []
    for key, lbl, col in order:
        row = sub[sub["mode_name"].astype(str).str.lower().str.contains(key)]
        if row.empty:
            continue
        r = row.iloc[0]
        labels.append(lbl)
        aucs.append(float(r["best_val_roc_auc_mean"]))
        auc_errs.append(float(r["best_val_roc_auc_std"]))
        deps.append(float(r["elite_transpiled_depth_mean"]))
        dep_errs.append(float(r["elite_transpiled_depth_std"]))
        colors.append(col)

    x = np.arange(len(labels))
    bars0 = axes[0].bar(x, aucs, yerr=auc_errs, capsize=4, color=colors, edgecolor="#1E1B2E", linewidth=0.7, width=0.58)
    axes[0].set_ylim(0.82, 0.89)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.8)
    axes[0].set_ylabel("ROC-AUC de validación (200 gen.)", fontsize=9.6)
    axes[0].set_title("(a) Misma precisión predictiva (PQK)", fontsize=10.3, fontweight="bold", color="#1E1B2E")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for b, v in zip(bars0, aucs):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.017, f"{v:.4f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    bars1 = axes[1].bar(x, deps, yerr=dep_errs, capsize=4, color=colors, edgecolor="#1E1B2E", linewidth=0.7, width=0.58)
    axes[1].set_ylim(0, max(deps) * 1.32)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.8)
    axes[1].set_ylabel("Profundidad élite transpilada ($d_{\\mathrm{tr}}$)", fontsize=9.6)
    axes[1].set_title("(b) Compresión de profundidad (-62.5% vs. GA)", fontsize=10.3, fontweight="bold", color="#1E1B2E")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for b, v, e in zip(bars1, deps, dep_errs):
        axes[1].text(b.get_x() + b.get_width() / 2, v + e + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold")

    fig.tight_layout(w_pad=1.8)
    fig.savefig(out_pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[OK] {out_pdf} (resumen comparativo desde {t1_path})")


# ---------------------------------------------------------
# FIGURA 3 (Diapositiva 16): Pureza y deriva coherente vs d_tr (Exp 5)
# ---------------------------------------------------------
def make_fig_purity_and_drift(out_pdf: Path) -> None:
    t3_path = find_artifact_file("table03_resilience_and_structural_corr.csv", ("exp05", "noise"))
    t4_path = find_artifact_file("table04_noisy_kernel_geometry.csv", ("exp05", "noise"))
    t3 = pd.read_csv(t3_path)
    t4 = pd.read_csv(t4_path)

    # Deduplicar por (kernel, transpiled_depth, transpiled_n_cx, n_rotations) para evitar duplicados de rol
    t4_lam3 = t4[np.isclose(t4["lambda_intensity"], 3.0)].copy()
    t4_lam3 = t4_lam3[t4_lam3["kernel"].str.lower().isin(["pqk", "fqk"])]
    t4_lam3 = t4_lam3.drop_duplicates(subset=["kernel", "transpiled_depth", "transpiled_n_cx", "n_rotations"])
    t4_lam3["purity_loss"] = 1.0 - t4_lam3["mean_purity"]

    drift = t3[t3["channel"] == "coherent_rel_ideal_train_drift"].copy()
    drift = drift[drift["kernel"].str.lower().isin(["pqk", "fqk"])]
    drift = drift.drop_duplicates(subset=["kernel", "transpiled_depth", "transpiled_n_cx", "n_rotations"])
    drift["drift_deg"] = 1.0 - drift["AURC_auc"]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.45))

    # --- Panel (a): Pérdida de pureza física vs profundidad ---
    ax = axes[0]
    for k, lbl, col, mk in [("pqk", "Circuitos PQK", TEAL, "D"), ("fqk", "Circuitos FQK", BLUE, "o")]:
        s = t4_lam3[t4_lam3["kernel"].str.lower() == k]
        ax.scatter(s["transpiled_depth"], s["purity_loss"], color=col, marker=mk, s=46, label=lbl, zorder=4, edgecolors="white", lw=0.4)

    xd = t4_lam3["transpiled_depth"].to_numpy(dtype=float)
    yd = t4_lam3["purity_loss"].to_numpy(dtype=float)
    rho_p, p_p = spearmanr(xd, yd)
    r_p, _ = pearsonr(xd, yd)

    def exp_decay(x, a):
        return 1.0 - np.exp(-a * x)

    try:
        popt, _ = curve_fit(exp_decay, xd, yd, p0=[0.1], maxfev=5000)
        xs = np.linspace(0, max(xd) + 1, 200)
        ax.plot(xs, exp_decay(xs, *popt), color="#1F2937", linestyle="--", lw=1.4, label="Ajuste exponencial", zorder=3)
    except Exception:
        pass

    ax.axhspan(0.0, 0.10, color="#EDE9FE", alpha=0.55, zorder=0)
    ax.annotate(
        "Pareto-3D:\n$>90\\%$ de pureza",
        xy=(2.0, 0.055), xytext=(11.5, 0.14),
        fontsize=8.3, color=PURPLE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=VIOLET, lw=1.2),
    )
    ax.text(
        0.03, 0.96,
        f"Spearman $\\rho_s = {rho_p:+.3f}$\n$p = {p_p:.1e}$ | Pearson $r = {r_p:+.3f}$",
        transform=ax.transAxes, fontsize=8.0, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#D1D5DB", alpha=0.92),
    )
    ax.set_xlabel("Profundidad transpilada ($d_{\\mathrm{tr}}$)", fontsize=9.8)
    ax.set_ylabel("Pérdida de pureza $1 - \\overline{\\mathrm{Tr}(\\rho^2)}$ ($\\lambda=3.0$)", fontsize=9.4)
    ax.set_title("(a) Pérdida de pureza cuántica vs. profundidad", fontsize=10.3, fontweight="bold", color="#1E1B2E")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#D1D5DB")

    # --- Panel (b): Deriva coherente vs profundidad ---
    ax = axes[1]
    for k, lbl, col, mk in [("pqk", "Circuitos PQK", TEAL, "D"), ("fqk", "Circuitos FQK", BLUE, "o")]:
        s = drift[drift["kernel"].str.lower() == k]
        ax.scatter(s["transpiled_depth"], s["drift_deg"], color=col, marker=mk, s=46, label=lbl, zorder=4, edgecolors="white", lw=0.4)

    xc = drift["transpiled_depth"].to_numpy(dtype=float)
    yc = drift["drift_deg"].to_numpy(dtype=float)
    rho_c, p_c = spearmanr(xc, yc)
    r_c, _ = pearsonr(xc, yc)
    m_lin, b_lin = np.polyfit(xc, yc, 1)
    xs = np.linspace(0, max(xc) + 1, 100)
    ax.plot(xs, m_lin * xs + b_lin, color="#1F2937", linestyle="--", lw=1.4, label="Tendencia lineal", zorder=3)

    zmap = drift[drift["model_id"].str.contains("z_feature_map")]
    if not zmap.empty:
        zr = zmap.sort_values("drift_deg", ascending=False).iloc[0]
        ax.annotate(
            "Fixed Z-Map ($r=1$)\n(24 rotaciones)",
            xy=(zr["transpiled_depth"], zr["drift_deg"]),
            xytext=(10.5, zr["drift_deg"] + 0.10),
            fontsize=8.0, color="#991B1B", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.1),
        )

    ax.text(
        0.03, 0.96,
        f"Spearman $\\rho_s = {rho_c:+.3f}$\n$p = {p_c:.1e}$ | Pearson $r = {r_c:+.3f}$",
        transform=ax.transAxes, fontsize=8.0, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#D1D5DB", alpha=0.92),
    )
    ax.set_xlabel("Profundidad transpilada ($d_{\\mathrm{tr}}$)", fontsize=9.8)
    ax.set_ylabel("Degradación por deriva ($1 - \\mathrm{AURC}_{\\delta_{\\mathrm{rel}}}$)", fontsize=9.4)
    ax.set_title("(b) Deriva coherente de calibración vs. profundidad", fontsize=10.3, fontweight="bold", color="#1E1B2E")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#D1D5DB")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(out_pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[OK] {out_pdf} (desde {t3_path} y {t4_path})")


# ---------------------------------------------------------
# FIGURA 4 (Diapositiva 17): Pareto Ideal vs. Noise-Aware GA (Exp 5)
# ---------------------------------------------------------
def make_fig_noise_aware_efficiency(out_pdf: Path) -> None:
    t5_path = find_artifact_file("table05_noise_aware_ga_ablation.csv", ("exp05", "noise"))
    df = pd.read_csv(t5_path)

    fig, ax = plt.subplots(figsize=(6.4, 4.35))

    # Referencia clásica SVM RBF y mejor fijo Z-Map
    rbf_row = df[df["model_id"] == "classical_rbf"]
    rbf_auc = float(rbf_row["roc_auc_lam_max"].iloc[0]) if not rbf_row.empty else 0.8423
    ax.axhline(rbf_auc, color="#111827", linestyle="--", lw=1.3, zorder=2)
    ax.text(14500, rbf_auc + 0.0012, f"SVM RBF clásico ({rbf_auc:.4f})", fontsize=8.0, ha="right", va="bottom", color="#111827", fontweight="bold")

    zmap_row = df[df["model_id"] == "fixed_pqk_z_feature_map_r1"]
    if not zmap_row.empty:
        z_auc = float(zmap_row["roc_auc_lam_max"].iloc[0])
        ax.axhline(z_auc, color=RED, linestyle=":", lw=1.3, zorder=2)
        ax.text(14500, z_auc + 0.0012, f"Mejor fijo sin GA: Z-Map PQK ({z_auc:.3f})", fontsize=7.9, ha="right", va="bottom", color="#991B1B")

    # Zona óptima (arriba izquierda)
    ax.axvspan(45, 130, color="#EDE9FE", alpha=0.55, zorder=0)
    ax.text(
        80, 0.772,
        "Zona óptima:\nPareto ideal\n($62\\text{--}73\\,\\mathrm{s}$)",
        fontsize=8.3, color=PURPLE, ha="center", va="bottom", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#C4B5FD", alpha=0.92),
    )

    # Puntos seleccionados con etiquetas limpias y sin colisiones
    selected = [
        ("ga_pqk_pareto2d_knee", "PQK Pareto-2D", TEAL, "D", (8, 5)),
        ("ga_pqk_pareto3d_shallow", "PQK Pareto-3D", TEAL, "o", (8, -2)),
        ("ga_fqk_pareto3d_knee", "FQK Pareto-3D", BLUE, "o", (8, -11)),
        ("ga_pqk_single_obj_best", "PQK Monoobj.", ORANGE, "^", (8, -10)),
        ("ga_fqk_single_obj_best", "FQK Monoobj.", ORANGE, "v", (8, -12)),
        ("na_pqk_noise_aware_pareto3d", "NA-PQK Pareto-3D", "#7C3AED", "s", (-10, 8)),
        ("na_fqk_noise_aware_pareto3d", "NA-FQK Pareto-3D", "#7C3AED", "P", (-10, -13)),
        ("na_pqk_noise_aware_single", "NA-PQK Single", RED, "X", (-8, 8)),
        ("na_fqk_noise_aware_single", "NA-FQK Single", RED, "X", (-8, -14)),
    ]

    legend_handles = {}
    for mid, lbl, color, mk, (dx, dy) in selected:
        sub = df[df["model_id"] == mid]
        if sub.empty:
            continue
        r = sub.iloc[0]
        t_evol = float(r["evolution_time_s_mean"])
        auc = float(r["roc_auc_lam_max"])
        if t_evol <= 0:
            continue
        group = "Pareto Ideal (Exp 4)" if "pareto" in mid and not mid.startswith("na_") else (
            "Monoobjetivo Ideal (Exp 4)" if "single" in mid and not mid.startswith("na_") else "Noise-Aware GA (Exp 5)"
        )
        sc = ax.scatter(t_evol, auc, color=color, marker=mk, s=75, edgecolors="#1E1B2E", linewidth=0.7, zorder=5)
        if group not in legend_handles:
            legend_handles[group] = sc

        ha = "left" if dx >= 0 else "right"
        ax.annotate(
            lbl, xy=(t_evol, auc), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.6, color="#1F2937", fontweight="bold" if "Pareto-2D" in lbl or "Pareto-3D" in lbl else "normal",
            ha=ha, va="center",
        )

    # Flecha destacando ahorro 72x-164x
    ax.annotate(
        "", xy=(115, 0.803), xytext=(4600, 0.803),
        arrowprops=dict(arrowstyle="<->", color=PURPLE, lw=1.6),
    )
    ax.text(
        730, 0.8055,
        "Misma resiliencia con $72\\times\\text{--}164\\times$ menos cómputo",
        fontsize=8.3, color=PURPLE, ha="center", va="bottom", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#C4B5FD", alpha=0.92),
    )

    ax.set_xscale("log")
    ax.set_xlim(45, 18000)
    ax.set_ylim(0.752, 0.851)
    ax.set_xlabel("Tiempo de búsqueda evolutiva offline $t_{\\mathrm{evol}}$ (s, escala log)", fontsize=10.0)
    ax.set_ylabel("ROC-AUC bajo ruido severo ($\\lambda=3.0$)", fontsize=10.0)
    ax.set_title("Eficiencia evolutiva: Pareto ideal vs. Noise-Aware GA", fontsize=10.8, fontweight="bold", color="#1E1B2E")
    ax.grid(True, which="major", linestyle="--", alpha=0.42)
    ax.tick_params(labelsize=9.0)
    ax.legend(
        list(legend_handles.values()), list(legend_handles.keys()),
        loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#D1D5DB",
    )

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[OK] {out_pdf} (desde {t5_path})")


# ---------------------------------------------------------
# FIGURA 5 (Diapositiva 18): Puertas CZ en ibm_fez + Disparos finitos FQK (Exp 6)
# ---------------------------------------------------------
def make_fig_heavyhex_and_shots(out_pdf: Path) -> None:
    t2_path = find_artifact_file("table02_finite_shot_ablation.csv", ("exp06", "hardware"))
    t2 = pd.read_csv(t2_path)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.65), gridspec_kw={"width_ratios": [0.92, 1.25]})

    # --- Panel (a): Puertas CZ nativas reales ejecutadas en ibm_fez (Tabla 13 del manuscrito) ---
    ax = axes[0]
    models_cz = [
        "GA-PQK\nPareto-3D",
        "Fixed-PQK\nZZ-Lin (r=1)",
        "GA-PQK\nSingle-Obj",
        "GA-PQK\nPareto-2D",
    ]
    logical_cx = [0, 14, 7, 6]
    real_cz = [0, 14, 30, 37]
    bar_colors = [TEAL, "#6B7280", ORANGE, VIOLET]

    y = np.arange(len(models_cz))
    bars = ax.barh(y, real_cz, height=0.56, color=bar_colors, edgecolor="#1E1B2E", linewidth=0.7)
    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels(models_cz, fontsize=8.6)
    ax.set_xlim(0, 46)
    ax.set_xlabel("Puertas nativas de 2 qubits (CZ) en ibm_fez", fontsize=9.3)
    ax.set_title("(a) Sobrecosto de enrutamiento heavy-hex", fontsize=10.0, fontweight="bold", color="#1E1B2E")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for idx, (b, cz, cx) in enumerate(zip(bars, real_cz, logical_cx)):
        if cz == 0:
            ax.text(1.0, b.get_y() + b.get_height() / 2, "0 CZ (0 SWAPs)", va="center", ha="left", fontsize=8.5, color="#0F766E", fontweight="bold")
        else:
            delta = cz - cx
            extra = f" (+{delta} SWAPs)" if delta > 0 else " (lineal)"
            ax.text(cz + 0.8, b.get_y() + b.get_height() / 2, f"{cz}{extra}", va="center", ha="left", fontsize=8.1, color="#1F2937", fontweight="bold" if idx == 3 else "normal")

    # --- Panel (b): FQK ROC-AUC vs Disparos S en IBM Heron (FakeFez) ---
    ax = axes[1]
    fqk = t2[t2["kernel"].str.lower() == "fqk"].copy()

    shot_order = ["64", "256", "1024", "4096", "inf"]
    shot_labels = ["64", "256", "1024", "4096", "$\\infty$"]
    x_map = {s: i for i, s in enumerate(shot_order)}

    def norm_shot(val) -> str:
        s = str(val).strip().lower()
        if "inf" in s:
            return "inf"
        try:
            return str(int(float(s)))
        except Exception:
            return s

    fqk["shot_key"] = fqk["shots"].apply(norm_shot)

    curves = [
        ("ga_fqk_pareto3d_max_perf", "GA-FQK Pareto-3D (máx.)", ORANGE, "s", "-", 2.2),
        ("ga_fqk_single_obj_best", "GA-FQK Monoobjetivo", VIOLET, "v", "--", 1.8),
        ("ga_fqk_pareto3d_knee", "GA-FQK Pareto-3D (rodilla)", TEAL, "^", "-", 2.1),
        ("fixed_fqk_zz_linear_r1", "Fixed ZZ-Lin ($r=1$)", "#6B7280", "o", ":", 1.7),
        ("fixed_fqk_zz_linear_r3", "Fixed ZZ-Lin ($r=3$)", RED, "D", "-", 2.1),
    ]

    ax.axhline(0.50, color="#991B1B", linestyle=":", linewidth=1.2, alpha=0.8)
    ax.text(0.08, 0.505, "Azar puro (0.50)", fontsize=7.8, color="#991B1B", va="bottom", ha="left")

    for mid, label, color, mk, ls, lw in curves:
        sub = fqk[fqk["model_id"] == mid].copy()
        if sub.empty:
            continue
        sub["x"] = sub["shot_key"].map(x_map)
        sub = sub.dropna(subset=["x"]).sort_values("x")
        xs = sub["x"].to_numpy()
        ym = sub["roc_auc_mean"].to_numpy(dtype=float)
        ys = sub["roc_auc_std"].fillna(0.0).to_numpy(dtype=float)
        ax.plot(xs, ym, label=label, color=color, marker=mk, linestyle=ls, linewidth=lw, markersize=5.2, zorder=4)
        ax.fill_between(xs, ym - ys, ym + ys, color=color, alpha=0.11, zorder=2)

    ax.set_xticks(range(len(shot_order)))
    ax.set_xticklabels(shot_labels, fontsize=9.0)
    ax.set_ylim(0.45, 0.89)
    ax.set_xlabel("Disparos de medición ($S$)", fontsize=9.3)
    ax.set_ylabel("ROC-AUC en holdout (FQK)", fontsize=9.3)
    ax.set_title("(b) Colapso bajo muestreo finito (IBM Heron)", fontsize=10.0, fontweight="bold", color="#1E1B2E")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.43), fontsize=7.6, frameon=True, facecolor="white", edgecolor="#D1D5DB")

    fig.tight_layout(w_pad=1.5)
    fig.savefig(out_pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[OK] {out_pdf} (desde {t2_path})")


def main() -> None:
    out_dir = Path("slide/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    make_fig_kernel_concentration(out_dir / "slide_fig08_kernel_concentration.pdf")
    make_fig_pareto_convergence_pqk(out_dir / "slide_fig09_pareto_convergence_pqk.pdf")
    make_fig_purity_and_drift(out_dir / "slide_fig12_purity_and_drift.pdf")
    make_fig_noise_aware_efficiency(out_dir / "slide_fig13_noise_aware_efficiency.pdf")
    make_fig_heavyhex_and_shots(out_dir / "slide_fig14_heavyhex_and_shots.pdf")


if __name__ == "__main__":
    main()
