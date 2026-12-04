#!/usr/bin/env python3
"""Generate standalone Beamer figures for Classical SVM slides from Exp 1 & Exp 2 artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC, SVC


class PercentileClipper(BaseEstimator, TransformerMixin):
    """Clip each feature to training [low_q, high_q] percentiles (no leakage)."""

    def __init__(self, low_q: float = 1.0, high_q: float = 99.0) -> None:
        self.low_q = low_q
        self.high_q = high_q

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "PercentileClipper":
        X_arr = np.asarray(X, dtype=float)
        self.low_ = np.percentile(X_arr, self.low_q, axis=0)
        self.high_ = np.percentile(X_arr, self.high_q, axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        return np.clip(X_arr, self.low_, self.high_)


def find_artifact_file(filename: str, prefer_tokens: tuple[str, ...] = ()) -> Path:
    """Locate a data/table file inside results/ or data/, prioritizing _latest and non-dry-run."""
    candidates: list[Path] = []
    for root in (Path("results"), Path("data")):
        if root.exists():
            candidates.extend(root.rglob(filename))

    # Exclude dry_run artifacts unless nothing else exists
    prod = [p for p in candidates if "dry_run" not in str(p).lower()]
    pool = prod if prod else candidates
    if not pool:
        raise FileNotFoundError(
            f"No se encontró '{filename}' en ./results/ ni ./data/. "
            "Verifica que descargaste los artifacts _latest."
        )

    def score(path: Path) -> tuple[int, int, float]:
        s = str(path).lower()
        has_latest = 1 if "_latest" in s else 0
        token_hits = sum(1 for tok in prefer_tokens if tok.lower() in s)
        return (has_latest, token_hits, path.stat().st_mtime)

    pool.sort(key=score, reverse=True)
    return pool[0]


def make_learning_curve_roc_auc(csv_path: Path, out_pdf: Path) -> None:
    """Plot standalone panel (b): Holdout ROC-AUC vs. N_train."""
    df = pd.read_csv(csv_path)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "axes.edgecolor": "#4B5563",
        "axes.linewidth": 0.8,
    })

    fig, ax = plt.subplots(figsize=(6.4, 4.3))

    # Shaded quantum-comparable zone (N <= 2000)
    ax.axvspan(85, 2000, color="#EDE9FE", alpha=0.55, zorder=0)
    ax.axvline(2000, color="#4C1D95", linestyle=":", linewidth=1.1, zorder=1)
    ax.text(
        112,
        0.858,
        "Régimen cuántico\ncomparable ($N \\leq 2\\,000$)",
        fontsize=8.5,
        color="#3B1C5A",
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#C4B5FD", alpha=0.9),
    )

    series_spec = [
        ("rbf", "stratified", "RBF (Estratificado)", "#1D4ED8", "s", "-"),
        ("rbf", "balanced", "RBF (Balanceado 50/50)", "#0891B2", "o", "--"),
        ("linear", "stratified", "Lineal (Estratificado)", "#DC2626", "^", "-"),
        ("linear", "balanced", "Lineal (Balanceado 50/50)", "#D97706", "v", "--"),
    ]

    for kernel, pool, label, color, marker, ls in series_spec:
        sub = df[(df["kernel"] == kernel) & (df["pool"] == pool)].sort_values("n_train")
        if sub.empty:
            continue
        x = sub["n_train"].to_numpy(dtype=float)
        y = sub["roc_auc_mean"].to_numpy(dtype=float)
        std = sub["roc_auc_std"].fillna(0.0).to_numpy(dtype=float)

        ax.plot(
            x,
            y,
            label=label,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.0,
            markersize=5.5,
            zorder=3,
        )
        if np.any(std > 0):
            ax.fill_between(x, y - std, y + std, color=color, alpha=0.16, zorder=2)

    ax.set_xscale("log")
    ax.set_xlim(85, 62000)
    ax.set_ylim(0.705, 0.868)
    ax.set_xlabel("Tamaño de entrenamiento $N_{\\mathrm{train}}$ (escala log)", fontsize=10.5)
    ax.set_ylabel("ROC-AUC en holdout\\_10k", fontsize=10.5)
    ax.set_title("Curvas de aprendizaje clásicas: ROC-AUC (8 variables crudas)", fontsize=11, fontweight="bold", color="#1E1B2E")
    ax.grid(True, which="major", linestyle="--", alpha=0.45)
    ax.tick_params(labelsize=9.5)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white", edgecolor="#D1D5DB")

    fig.tight_layout()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Generada: {out_pdf} (desde {csv_path})")


def load_susy_8_raw(csv_path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load 8 raw kinematic features and binary labels from an official SUSY split CSV."""
    df = pd.read_csv(csv_path)
    label_candidates = ["signal", "label", "target", "y", "class"]
    label_col = next((c for c in label_candidates if c in df.columns), df.columns[0])

    raw_named = [
        "lepton_1_pT",
        "lepton_1_eta",
        "lepton_1_phi",
        "lepton_2_pT",
        "lepton_2_eta",
        "lepton_2_phi",
        "missing_energy_magnitude",
        "missing_energy_phi",
    ]
    if all(c in df.columns for c in raw_named):
        feat_cols = raw_named
    else:
        non_label = [c for c in df.columns if c != label_col]
        feat_cols = non_label[:8]

    X = df[feat_cols].to_numpy(dtype=float)
    y = df[label_col].to_numpy(dtype=int)
    return X, y, feat_cols


def load_exp02_hyperparams() -> tuple[float, float, float]:
    """Read tuned (C_rbf, gamma_rbf, C_linear) from exp02_summary.json if available."""
    c_rbf, gamma_rbf, c_lin = 17.32, 0.0220, 1.0
    try:
        summary_path = find_artifact_file("exp02_summary.json", prefer_tokens=("exp02",))
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        # Traverse flexibly to find best params for 8 raw features
        best_params = data.get("best_params", data.get("tuned_hyperparameters", {}))
        if isinstance(best_params, dict):
            rbf_cfg = best_params.get("rbf", best_params.get("rbf_low_level_8", {}))
            lin_cfg = best_params.get("linear", best_params.get("linear_low_level_8", {}))
            if isinstance(rbf_cfg, dict):
                c_rbf = float(rbf_cfg.get("C", rbf_cfg.get("clf__C", c_rbf)))
                g_val = rbf_cfg.get("gamma", rbf_cfg.get("clf__gamma", gamma_rbf))
                if isinstance(g_val, (int, float)):
                    gamma_rbf = float(g_val)
            if isinstance(lin_cfg, dict):
                c_lin = float(lin_cfg.get("C", lin_cfg.get("clf__C", c_lin)))
        print(f"[INFO] Hiperparámetros Exp 2 ({summary_path}): RBF(C={c_rbf:.2f}, gamma={gamma_rbf:.4f}), Linear(C={c_lin:.3g})")
    except Exception as exc:
        print(f"[INFO] Usando hiperparámetros oficiales del manuscrito ({exc}): RBF(C={c_rbf}, gamma={gamma_rbf}), Linear(C={c_lin})")
    return c_rbf, gamma_rbf, c_lin


def make_svm_hyperplane_slice(
    dev_csv: Path,
    holdout_csv: Path,
    out_pdf: Path,
    n_train: int = 10000,
    seed: int = 42,
) -> None:
    """Train real 8D Linear and RBF SVMs on SUSY and plot their 2D physical slice (pT1 vs ET_miss)."""
    X_dev, y_dev, feat_cols = load_susy_8_raw(dev_csv)
    X_test, y_test, _ = load_susy_8_raw(holdout_csv)
    c_rbf, gamma_rbf, c_lin = load_exp02_hyperparams()

    rng = np.random.default_rng(seed)
    # Stratified subsample of n_train from dev_50k (matches Exp 2 tuning regime, fast ~2s)
    idx0 = np.where(y_dev == 0)[0]
    idx1 = np.where(y_dev == 1)[0]
    n0 = int(round(n_train * len(idx0) / len(y_dev)))
    n1 = n_train - n0
    sel = np.concatenate([
        rng.choice(idx0, size=min(n0, len(idx0)), replace=False),
        rng.choice(idx1, size=min(n1, len(idx1)), replace=False),
    ])
    rng.shuffle(sel)
    X_tr, y_tr = X_dev[sel], y_dev[sel]

    def make_pipe(clf):
        return Pipeline([
            ("clip", PercentileClipper(1.0, 99.0)),
            ("scale", MinMaxScaler(feature_range=(0.0, 2.0 * np.pi))),
            ("clf", clf),
        ])

    lin_pipe = make_pipe(LinearSVC(C=c_lin, random_state=seed, max_iter=20000, dual="auto"))
    rbf_pipe = make_pipe(SVC(kernel="rbf", C=c_rbf, gamma=gamma_rbf, random_state=seed))

    print(f"[INFO] Entrenando SVM Lineal y RBF en 8 observables crudas (N={len(X_tr)})...")
    lin_pipe.fit(X_tr, y_tr)
    rbf_pipe.fit(X_tr, y_tr)

    # Physical 2D slice: x-axis = lepton_1_pT (idx 0), y-axis = missing_energy_magnitude (idx 6)
    ix = feat_cols.index("lepton_1_pT") if "lepton_1_pT" in feat_cols else 0
    iy = feat_cols.index("missing_energy_magnitude") if "missing_energy_magnitude" in feat_cols else 6
    other_idx = [i for i in range(X_tr.shape[1]) if i not in (ix, iy)]

    med = np.median(X_tr, axis=0)
    x_min, x_max = np.percentile(X_tr[:, ix], [1.0, 98.5])
    y_min, y_max = np.percentile(X_tr[:, iy], [1.0, 98.5])

    gx, gy = np.meshgrid(np.linspace(x_min, x_max, 180), np.linspace(y_min, y_max, 180))
    grid_8d = np.tile(med, (gx.size, 1))
    grid_8d[:, ix] = gx.ravel()
    grid_8d[:, iy] = gy.ravel()

    Z_lin = lin_pipe.decision_function(grid_8d).reshape(gx.shape)
    Z_rbf = rbf_pipe.decision_function(grid_8d).reshape(gx.shape)

    # Select real holdout events closest to the 6D median slice so scatter aligns faithfully with f(x)=0
    in_box = (
        (X_test[:, ix] >= x_min) & (X_test[:, ix] <= x_max) &
        (X_test[:, iy] >= y_min) & (X_test[:, iy] <= y_max)
    )
    X_box, y_box = X_test[in_box], y_test[in_box]
    iqr = np.percentile(X_tr[:, other_idx], 75, axis=0) - np.percentile(X_tr[:, other_idx], 25, axis=0)
    iqr = np.where(iqr > 1e-6, iqr, 1.0)
    dist_slice = np.linalg.norm((X_box[:, other_idx] - med[other_idx]) / iqr, axis=1)

    pts_per_class = 140
    bg_idx = np.where(y_box == 0)[0]
    sg_idx = np.where(y_box == 1)[0]
    bg_sel = bg_idx[np.argsort(dist_slice[bg_idx])[:pts_per_class]]
    sg_sel = sg_idx[np.argsort(dist_slice[sg_idx])[:pts_per_class]]

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.05), sharex=True, sharey=True)
    panels = [
        (axes[0], Z_lin, "SVM Lineal (8 crudas)"),
        (axes[1], Z_rbf, "SVM RBF (8 crudas)"),
    ]

    for ax, Z, title in panels:
        vmax = float(np.percentile(np.abs(Z), 98))
        vmax = max(vmax, 1.2)
        ax.contourf(
            gx, gy, Z,
            levels=np.linspace(-vmax, vmax, 21),
            cmap="RdBu_r",
            alpha=0.35,
            extend="both",
        )
        # Decision hyperplane f(x)=0 and soft-margin bands f(x)=+/-1
        ax.contour(gx, gy, Z, levels=[-1.0, 1.0], colors=["#374151"], linestyles="--", linewidths=0.9, alpha=0.85)
        ax.contour(gx, gy, Z, levels=[0.0], colors=["#111827"], linestyles="-", linewidths=1.8)

        ax.scatter(
            X_box[bg_sel, ix], X_box[bg_sel, iy],
            s=10, c="#1D4ED8", alpha=0.65, edgecolors="none", label="Fondo (0)",
        )
        ax.scatter(
            X_box[sg_sel, ix], X_box[sg_sel, iy],
            s=12, c="#B91C1C", marker="^", alpha=0.72, edgecolors="none", label="Señal (1)",
        )
        ax.set_title(title, fontsize=9.5, fontweight="bold", color="#1E1B2E", pad=4)
        ax.set_xlabel("$p_{T,1}$", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(True, linestyle=":", alpha=0.35)

    axes[0].set_ylabel("$E_T^{\\mathrm{miss}}$", fontsize=9)
    axes[1].legend(
        loc="upper right",
        fontsize=7.5,
        frameon=True,
        facecolor="white",
        edgecolor="#D1D5DB",
        handletextpad=0.3,
        borderpad=0.3,
    )

    fig.tight_layout(w_pad=0.8)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Generada: {out_pdf} (desde {dev_csv} y {holdout_csv})")


def main() -> None:
    lc_csv = find_artifact_file("table_05_learning_curve.csv", prefer_tokens=("exp02",))
    make_learning_curve_roc_auc(lc_csv, Path("slide/figures/fig04_learning_curve_roc_auc.pdf"))

    dev_csv = find_artifact_file("susy_dev_50k_stratified.csv", prefer_tokens=("exp01", "benchmark"))
    holdout_csv = find_artifact_file("susy_test_holdout_10k_stratified.csv", prefer_tokens=("exp01", "benchmark"))
    make_svm_hyperplane_slice(dev_csv, holdout_csv, Path("slide/figures/svm_fronteras_susy.pdf"))


if __name__ == "__main__":
    main()
