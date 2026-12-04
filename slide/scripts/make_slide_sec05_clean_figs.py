#!/usr/bin/env python3
"""Generate 4 clean, Spanish-language figures for compressed 3-slide Section 5 (Exp 5 + Exp 6)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import pearsonr, spearmanr

BG_CANVAS = "#FAFAFC"
PURPLE = "#3B1C5A"
VIOLET = "#7C3AED"
TEAL = "#0D9488"
BLUE = "#1D4ED8"
ORANGE = "#D97706"
RED = "#DC2626"
SLATE = "#4B5563"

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


# ---------------------------------------------------------
# FIGURA A (Slide 1 Izq.): Pérdida de pureza vs profundidad (Exp 5)
# ---------------------------------------------------------
def make_purity_vs_depth(out_pdf: Path) -> None:
    t4_path = find_artifact_file("table04_noisy_kernel_geometry.csv", ("exp05", "noise"))
    t4 = pd.read_csv(t4_path)

    sub = t4[np.isclose(t4["lambda_intensity"], 3.0)].copy()
    sub = sub[sub["kernel"].str.lower().isin(["pqk", "fqk"])]
    sub = sub.drop_duplicates(subset=["kernel", "transpiled_depth", "transpiled_n_cx", "n_rotations"])
    sub["purity_loss"] = 1.0 - sub["mean_purity"]

    fig, ax = plt.subplots(figsize=(5.9, 3.85))

    for k, lbl, col, mk in [("pqk", "Circuitos PQK", TEAL, "D"), ("fqk", "Circuitos FQK", BLUE, "o")]:
        s = sub[sub["kernel"].str.lower() == k]
        ax.scatter(
            s["transpiled_depth"], s["purity_loss"],
            color=col, marker=mk, s=52, label=lbl, zorder=4, edgecolors="white", lw=0.45,
        )

    xd = sub["transpiled_depth"].to_numpy(dtype=float)
    yd = sub["purity_loss"].to_numpy(dtype=float)
    rho_p, p_p = spearmanr(xd, yd)
    r_p, _ = pearsonr(xd, yd)

    def exp_decay(x, a):
        return 1.0 - np.exp(-a * x)

    try:
        popt, _ = curve_fit(exp_decay, xd, yd, p0=[0.1], maxfev=5000)
        xs = np.linspace(0, max(xd) + 1.5, 200)
        ax.plot(xs, exp_decay(xs, *popt), color="#1F2937", linestyle="--", lw=1.45, label="Ajuste exponencial", zorder=3)
    except Exception:
        pass

    ax.axhspan(0.0, 0.10, color="#EDE9FE", alpha=0.58, zorder=0)
    ax.annotate(
        "Pareto-3D:\n$>90\\%$ de pureza",
        xy=(2.2, 0.055), xytext=(12.5, 0.17),
        fontsize=8.4, color=PURPLE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=VIOLET, lw=1.3),
    )

    zz3 = sub.sort_values("transpiled_depth", ascending=False).iloc[0]
    ax.annotate(
        "ZZ-Lin ($r=3$)\n$<1.5\\%$ pureza",
        xy=(zz3["transpiled_depth"], zz3["purity_loss"]),
        xytext=(31.0, 0.72),
        ha="center", fontsize=8.0, color="#991B1B", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.2),
    )

    ax.text(
        0.03, 0.96,
        f"Spearman $\\rho_s = {rho_p:+.3f}$\n$p = {p_p:.1e}$ | Pearson $r = {r_p:+.3f}$",
        transform=ax.transAxes, fontsize=8.0, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#D1D5DB", alpha=0.94),
    )
    ax.set_xlabel("Profundidad transpilada ($d_{\\mathrm{tr}}$)", fontsize=9.8)
    ax.set_ylabel("Pérdida de pureza $1 - \\overline{\\mathrm{Tr}(\\rho^2)}$ ($\\lambda=3.0$)", fontsize=9.4)
    ax.set_title("Pérdida de pureza cuántica vs. profundidad", fontsize=10.5, fontweight="bold", color="#1E1B2E")
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlim(-1.0, 44.5)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.tick_params(labelsize=8.8)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#D1D5DB")

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[OK] {out_pdf} (desde {t4_path})")


# ---------------------------------------------------------
# FIGURA B (Slide 1 Der.): Pareto Ideal vs. Noise-Aware GA (SIN SOLAPAMIENTOS)
# ---------------------------------------------------------
def make_noise_aware_efficiency(out_pdf: Path) -> None:
    t5_path = find_artifact_file("table05_noise_aware_ga_ablation.csv", ("exp05", "noise"))
    df = pd.read_csv(t5_path)

    fig, ax = plt.subplots(figsize=(5.9, 3.85))

    # Referencia clásica SVM RBF
    rbf_row = df[df["model_id"] == "classical_rbf"]
    rbf_auc = float(rbf_row["roc_auc_lam_max"].iloc[0]) if not rbf_row.empty else 0.8423
    ax.axhline(rbf_auc, color="#111827", linestyle="--", lw=1.25, zorder=2)
    ax.text(17500, rbf_auc + 0.0014, f"SVM RBF clásico ({rbf_auc:.4f})", fontsize=7.9, ha="right", va="bottom", color="#111827", fontweight="bold")

    # Mejor fijo sin GA (etiqueta a la IZQUIERDA para cero cruce con leyenda)
    zmap_row = df[df["model_id"] == "fixed_pqk_z_feature_map_r1"]
    if not zmap_row.empty:
        z_auc = float(zmap_row["roc_auc_lam_max"].iloc[0])
        ax.axhline(z_auc, color=RED, linestyle=":", lw=1.3, zorder=2)
        ax.text(185, z_auc + 0.0015, f"Mejor fijo sin GA: Z-Map PQK ({z_auc:.3f})", fontsize=7.6, ha="left", va="bottom", color="#991B1B", fontweight="bold")

    # Zona óptima (Pareto ideal)
    ax.axvspan(45, 130, color="#EDE9FE", alpha=0.56, zorder=0)
    ax.text(
        82, 0.768,
        "Zona óptima:\nPareto ideal\n($62$–$73\\,\\mathrm{s}$)",
        fontsize=7.9, color=PURPLE, ha="center", va="bottom", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#C4B5FD", alpha=0.94),
    )

    # Coordenadas explícitas de etiquetas (data coords) con líneas guía sutiles -> CERO colisiones
    selected = [
        ("ga_pqk_pareto2d_knee", "PQK Pareto-2D", TEAL, "D", (155, 0.8358), "left", True),
        ("ga_pqk_pareto3d_shallow", "PQK Pareto-3D", TEAL, "o", (155, 0.8290), "left", True),
        ("ga_fqk_pareto3d_knee", "FQK Pareto-3D", BLUE, "o", (155, 0.8222), "left", True),
        ("ga_pqk_single_obj_best", "PQK Monoobj.", ORANGE, "^", (155, 0.8152), "left", False),
        ("ga_fqk_single_obj_best", "FQK Monoobj.", ORANGE, "v", (155, 0.8085), "left", False),
        ("na_pqk_noise_aware_pareto3d", "NA-PQK Pareto-3D", VIOLET, "s", (3350, 0.8342), "right", True),
        ("na_fqk_noise_aware_pareto3d", "NA-FQK Pareto-3D", VIOLET, "P", (3350, 0.8212), "right", True),
        ("na_pqk_noise_aware_single", "NA-PQK Single", RED, "X", (9500, 0.8380), "center", False),
        ("na_fqk_noise_aware_single", "NA-FQK Single", RED, "X", (11500, 0.8165), "center", False),
    ]

    legend_handles = {}
    for mid, lbl, color, mk, (tx, ty), ha, is_bold in selected:
        sub = df[df["model_id"] == mid]
        if sub.empty:
            continue
        r = sub.iloc[0]
        t_evol = float(r["evolution_time_s_mean"])
        auc = float(r["roc_auc_lam_max"])
        if t_evol <= 0:
            continue
        group = (
            "Pareto Ideal (Exp 4)" if "pareto" in mid and not mid.startswith("na_")
            else ("Monoobjetivo Ideal" if "single" in mid and not mid.startswith("na_") else "Noise-Aware GA (Exp 5)")
        )
        sc = ax.scatter(t_evol, auc, color=color, marker=mk, s=66, edgecolors="#1E1B2E", linewidth=0.65, zorder=5)
        if group not in legend_handles:
            legend_handles[group] = sc

        ax.annotate(
            lbl,
            xy=(t_evol, auc),
            xytext=(tx, ty),
            fontsize=7.3,
            color="#1F2937",
            fontweight="bold" if is_bold else "normal",
            ha=ha,
            va="center",
            arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.8, shrinkA=1, shrinkB=4),
            zorder=6,
        )

    # Flecha destacando el ahorro 72x–164x en espacio libre central
    ax.annotate(
        "", xy=(135, 0.793), xytext=(4600, 0.793),
        arrowprops=dict(arrowstyle="<->", color=PURPLE, lw=1.5),
    )
    ax.text(
        820, 0.7955,
        "Misma resiliencia: $72\\times$–$164\\times$ menos cómputo",
        fontsize=7.9, color=PURPLE, ha="center", va="bottom", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#C4B5FD", alpha=0.94),
    )

    ax.set_xscale("log")
    ax.set_xlim(44, 21000)
    ax.set_ylim(0.752, 0.851)
    ax.set_xlabel("Tiempo de búsqueda offline $t_{\\mathrm{evol}}$ (s, escala log)", fontsize=9.8)
    ax.set_ylabel("ROC-AUC bajo ruido severo ($\\lambda=3.0$)", fontsize=9.5)
    ax.set_title("Pareto ideal vs. Noise-Aware GA", fontsize=10.5, fontweight="bold", color="#1E1B2E")
    ax.grid(True, which="major", linestyle="--", alpha=0.4)
    ax.tick_params(labelsize=8.8)
    ax.legend(
        list(legend_handles.values()), list(legend_handles.keys()),
        loc="lower right", bbox_to_anchor=(0.985, 0.13),
        fontsize=7.6, frameon=True, facecolor="white", edgecolor="#D1D5DB", framealpha=0.95,
    )

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[OK] {out_pdf} (desde {t5_path})")


# ---------------------------------------------------------
# FIGURA C (Slide 2): Puertas CZ heavy-hex (eje X ampliado) + Disparos finitos
# ---------------------------------------------------------
def make_heavyhex_and_shots(out_pdf: Path) -> None:
    t2_path = find_artifact_file("table02_finite_shot_ablation.csv", ("exp06", "hardware"))
    t2 = pd.read_csv(t2_path)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.65), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # --- Panel (a): Puertas CZ nativas reales en ibm_fez ---
    ax = axes[0]
    models_cz = [
        "GA-PQK\nPareto-3D",
        "Fixed-PQK\nZZ-Lin (r=1)",
        "GA-PQK\nMonoobjetivo",
        "GA-PQK\nPareto-2D",
    ]
    logical_cx = [0, 14, 7, 6]
    real_cz = [0, 14, 30, 37]
    bar_colors = [TEAL, "#6B7280", ORANGE, VIOLET]

    y = np.arange(len(models_cz))
    bars = ax.barh(y, real_cz, height=0.56, color=bar_colors, edgecolor="#1E1B2E", linewidth=0.7)
    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels(models_cz, fontsize=8.8)
    ax.set_xlim(0, 56)  # Margen holgado para "37 (+31 SWAPs)"
    ax.set_xlabel("Puertas nativas de 2 qubits (CZ) en ibm_fez", fontsize=9.4)
    ax.set_title("(a) Sobrecosto de enrutamiento heavy-hex", fontsize=10.2, fontweight="bold", color="#1E1B2E")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.tick_params(labelsize=8.6)

    for idx, (b, cz, cx) in enumerate(zip(bars, real_cz, logical_cx)):
        if cz == 0:
            ax.text(1.2, b.get_y() + b.get_height() / 2, "0 CZ (0 SWAPs)", va="center", ha="left", fontsize=8.6, color="#0F766E", fontweight="bold")
        else:
            delta = cz - cx
            extra = f" (+{delta} SWAPs)" if delta > 0 else " (lineal)"
            ax.text(cz + 1.0, b.get_y() + b.get_height() / 2, f"{cz}{extra}", va="center", ha="left", fontsize=8.3, color="#1F2937", fontweight="bold" if idx == 3 else "normal")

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

    ax.axhline(0.50, color="#991B1B", linestyle=":", linewidth=1.2, alpha=0.85)
    ax.text(0.08, 0.506, "Azar puro (0.50)", fontsize=7.9, color="#991B1B", va="bottom", ha="left", fontweight="bold")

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
    ax.set_xlabel("Disparos de medición ($S$)", fontsize=9.4)
    ax.set_ylabel("ROC-AUC en holdout (FQK)", fontsize=9.4)
    ax.set_title("(b) Colapso bajo muestreo finito (IBM Heron)", fontsize=10.2, fontweight="bold", color="#1E1B2E")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.tick_params(labelsize=8.6)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.43), fontsize=7.7, frameon=True, facecolor="white", edgecolor="#D1D5DB")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(out_pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[OK] {out_pdf} (desde {t2_path})")


# ---------------------------------------------------------
# FIGURA D (Slide 3): Validación física en ibm_fez (ESPAÑOL, LIMPIA Y GRANDE)
# ---------------------------------------------------------
def make_ibm_fez_validation(out_pdf: Path) -> None:
    t4_path = find_artifact_file("table04_ibm_qpu_validation.csv", ("exp06", "hardware"))
    t4 = pd.read_csv(t4_path)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.65), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # --- Panel (a): PQK ROC-AUC (Ideal vs Gemelo digital vs QPU real ibm_fez) ---
    ax = axes[0]
    pqk = t4[t4["qpu_part"].astype(str).str.lower() == "pqk"].copy()
    pqk_models = [
        ("ga_pqk_pareto3d_knee", "GA-PQK\nPareto-3D\n(0 CZ)"),
        ("ga_pqk_pareto2d_knee", "GA-PQK\nPareto-2D\n(37 CZ)"),
        ("ga_pqk_single_obj_best", "GA-PQK\nMonoobj.\n(30 CZ)"),
        ("fixed_pqk_zz_linear_r1", "Fixed-PQK\nZZ-Lin (r=1)\n(14 CZ)"),
    ]
    x_pqk = np.arange(len(pqk_models))

    def get_pqk_series(pred) -> list[float]:
        vals = []
        for mid, _ in pqk_models:
            s = pqk[(pqk["model_id"] == mid) & pqk["regime"].astype(str).apply(pred)]
            vals.append(float(s["roc_auc"].iloc[0]) if not s.empty else np.nan)
        return vals

    y_ideal = get_pqk_series(lambda r: ("ideal" in r.lower()) and ("60" in r.lower()) and ("qpu" not in r.lower()) and ("1000" not in r.lower()))
    y_twin = get_pqk_series(lambda r: "twin" in r.lower())
    y_qpu = get_pqk_series(lambda r: "qpu_train60" in r.lower())
    y_id1k = get_pqk_series(lambda r: "1000" in r.lower())

    # Referencia clásica RBF
    rbf_rows = t4[t4["model_id"].astype(str).str.lower().str.contains("rbf")]
    rbf_auc = float(rbf_rows["roc_auc"].dropna().iloc[0]) if not rbf_rows.empty and not rbf_rows["roc_auc"].dropna().empty else 0.844
    ax.axhline(rbf_auc, color="#D97706", linestyle=":", lw=1.4, label=f"SVM RBF clásico ({rbf_auc:.3f})", zorder=2)

    if not all(np.isnan(y_ideal)):
        ax.plot(x_pqk, y_ideal, color="#111827", marker="o", linestyle="-", lw=1.8, markersize=5.5, label="Ideal (60→60)", zorder=3)
    if not all(np.isnan(y_twin)):
        ax.plot(x_pqk, y_twin, color=BLUE, marker="s", linestyle="--", lw=1.8, markersize=5.5, label="Gemelo digital (60→60)", zorder=3)
    if not all(np.isnan(y_id1k)):
        ax.plot(x_pqk, y_id1k, color=TEAL, marker="^", linestyle="-.", lw=1.8, markersize=5.8, label="Ideal(1000) → QPU(60)", zorder=4)
    if not all(np.isnan(y_qpu)):
        ax.plot(x_pqk, y_qpu, color="#EA580C", marker="D", linestyle="-", lw=2.3, markersize=6.2, label="QPU real ibm_fez (60→60)", zorder=5)

    # Anotar el pico en Pareto-2D real
    if not np.isnan(y_qpu[1]):
        ax.annotate(
            f"QPU: {y_qpu[1]:.4f}",
            xy=(1, y_qpu[1]), xytext=(1.55, 0.873),
            fontsize=8.0, color="#C2410C", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#EA580C", lw=1.1),
        )

    ax.set_xticks(x_pqk)
    ax.set_xticklabels([lbl for _, lbl in pqk_models], fontsize=8.3)
    ax.set_ylim(0.48, 0.90)
    ax.set_ylabel("ROC-AUC en prueba (N = 60)", fontsize=9.4)
    ax.set_title("(a) PQK: Ideal vs. Gemelo digital vs. ibm_fez", fontsize=10.1, fontweight="bold", color="#1E1B2E")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.tick_params(labelsize=8.6)
    ax.legend(loc="lower left", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#D1D5DB", framealpha=0.95)

    # --- Panel (b): FQK 16x16 Fidelidad diagonal en ibm_fez ---
    ax = axes[1]
    fqk = t4[t4["qpu_part"].astype(str).str.lower() == "fqk"].copy()
    fqk_models = [
        ("ga_fqk_pareto3d_knee", "GA-FQK\nPareto-3D\n(0 CZ)"),
        ("ga_fqk_single_obj_best", "GA-FQK\nMonoobj.\n(32 CZ)"),
        ("fixed_fqk_zz_linear_r1", "Fixed-FQK\nZZ-Lin (r=1)\n(28 CZ)"),
    ]
    x_fqk = np.arange(len(fqk_models))

    def get_fqk_diag(pred) -> list[float]:
        vals = []
        for mid, _ in fqk_models:
            s = fqk[(fqk["model_id"] == mid) & fqk["regime"].astype(str).apply(pred)]
            vals.append(float(s["mean_diag_fidelity"].iloc[0]) if not s.empty else np.nan)
        return vals

    f_ideal = get_fqk_diag(lambda r: "ideal" in r.lower())
    f_twin = get_fqk_diag(lambda r: "twin" in r.lower())
    f_qpu = get_fqk_diag(lambda r: "qpu" in r.lower())

    if not all(np.isnan(f_ideal)):
        ax.plot(x_fqk, f_ideal, color="#111827", marker="o", linestyle="-", lw=1.8, markersize=5.5, label="Ideal (1.00)", zorder=3)
    if not all(np.isnan(f_twin)):
        ax.plot(x_fqk, f_twin, color=BLUE, marker="s", linestyle="--", lw=1.8, markersize=5.5, label="Gemelo digital", zorder=4)
    if not all(np.isnan(f_qpu)):
        ax.plot(x_fqk, f_qpu, color="#EA580C", marker="D", linestyle="-", lw=2.4, markersize=6.4, label="QPU real ibm_fez", zorder=5)
        for xi, val in zip(x_fqk, f_qpu):
            if not np.isnan(val):
                ax.text(xi, val - 0.055, f"{val*100:.1f}%", ha="center", va="top", fontsize=8.4, color="#C2410C", fontweight="bold")

    ax.set_xticks(x_fqk)
    ax.set_xticklabels([lbl for _, lbl in fqk_models], fontsize=8.4)
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylim(0.0, 1.07)
    ax.set_ylabel("Fidelidad diagonal media $K(\\mathbf{x}_i, \\mathbf{x}_i)$", fontsize=9.4)
    ax.set_title("(b) FQK 16×16: Fidelidad física en ibm_fez", fontsize=10.1, fontweight="bold", color="#1E1B2E")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.tick_params(labelsize=8.6)
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#D1D5DB", framealpha=0.95)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(out_pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[OK] {out_pdf} (desde {t4_path})")


def main() -> None:
    out_dir = Path("slide/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    make_purity_vs_depth(out_dir / "slide_fig12_purity_vs_depth.pdf")
    make_noise_aware_efficiency(out_dir / "slide_fig13_noise_aware_efficiency.pdf")
    make_heavyhex_and_shots(out_dir / "slide_fig14_heavyhex_and_shots.pdf")
    make_ibm_fez_validation(out_dir / "slide_fig15_ibm_fez_validation.pdf")


if __name__ == "__main__":
    main()
