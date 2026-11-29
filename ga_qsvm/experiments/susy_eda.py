from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer, RobustScaler, StandardScaler

from ga_qsvm.datasets.susy import (
    SUSY_ALL_FEATURES,
    SUSY_COLUMNS,
    SUSY_FEATURE_GROUPS,
    SUSY_FEATURE_LABELS,
    SUSY_HIGH_LEVEL_FEATURES,
    SUSY_LOW_LEVEL_FEATURES,
    SUSY_SHORT_LABELS,
    SUSY_TARGET_COLUMN,
    compute_file_sha256,
    iter_susy_chunks,
)

BG_COLOR = "#1f77b4"
SIG_COLOR = "#d62728"
LOW_COLOR = "#1f77b4"
HIGH_COLOR = "#e67e22"

CRITICAL_ANGULAR_FEATURES: tuple[str, ...] = (
    "lepton_1_pT",
    "lepton_2_pT",
    "missing_energy_magnitude",
    "lepton_1_phi",
)


@dataclass
class _StreamingFeatureAccumulator:
    """Exact online Pébay (2008) 4th-order central moments + min/max accumulator."""

    n: int = 0
    mean: float = 0.0
    m2: float = 0.0
    m3: float = 0.0
    m4: float = 0.0
    min_val: float = math.inf
    max_val: float = -math.inf

    def update(self, values: np.ndarray) -> None:
        finite = values[np.isfinite(values)]
        n_b = int(finite.size)
        if n_b == 0:
            return
        mean_b = float(np.mean(finite))
        centered = finite - mean_b
        m2_b = float(np.sum(centered**2))
        m3_b = float(np.sum(centered**3))
        m4_b = float(np.sum(centered**4))
        min_b = float(np.min(finite))
        max_b = float(np.max(finite))

        if self.n == 0:
            self.n = n_b
            self.mean = mean_b
            self.m2 = m2_b
            self.m3 = m3_b
            self.m4 = m4_b
            self.min_val = min_b
            self.max_val = max_b
            return

        n_a = self.n
        n = n_a + n_b
        delta = mean_b - self.mean
        delta_n = delta / n
        delta_n2 = delta_n * delta_n
        term1 = delta * delta_n * n_a * n_b

        self.mean = self.mean + delta_n * n_b
        self.m4 = (
            self.m4
            + m4_b
            + term1 * delta_n2 * (n_a * n_a - n_a * n_b + n_b * n_b)
            + 6.0 * delta_n2 * (n_a * n_a * m2_b + n_b * n_b * self.m2)
            + 4.0 * delta_n * (n_a * m3_b - n_b * self.m3)
        )
        self.m3 = (
            self.m3
            + m3_b
            + term1 * delta_n * (n_a - n_b)
            + 3.0 * delta_n * (n_a * m2_b - n_b * self.m2)
        )
        self.m2 = self.m2 + m2_b + term1
        self.n = n
        self.min_val = min(self.min_val, min_b)
        self.max_val = max(self.max_val, max_b)

    @property
    def std(self) -> float:
        if self.n <= 1:
            return 0.0
        return float(math.sqrt(max(0.0, self.m2 / (self.n - 1))))

    @property
    def skewness(self) -> float:
        if self.n <= 2 or self.m2 <= 0.0:
            return 0.0
        var = self.m2 / self.n
        return float((self.m3 / self.n) / (var**1.5))

    @property
    def excess_kurtosis(self) -> float:
        if self.n <= 3 or self.m2 <= 0.0:
            return 0.0
        var = self.m2 / self.n
        return float((self.m4 / self.n) / (var * var) - 3.0)


def _escape_latex(text: str) -> str:
    return (
        str(text)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def _format_latex_cell(value: Any) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "True" if value else "False"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            return "--"
        if fval != 0.0 and abs(fval) < 1e-4:
            return f"{fval:.2e}"
        return f"{fval:.4f}"
    return _escape_latex(str(value))


def _write_table_csv_and_tex(
    df: pd.DataFrame,
    csv_path: Path,
    tex_path: Path,
    *,
    caption: str,
    label: str,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    col_align = []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            col_align.append("r")
        else:
            col_align.append("l")
    align_spec = "".join(col_align)
    header = " & ".join(_escape_latex(col) for col in df.columns) + r" \\"
    body_lines = [
        " & ".join(_format_latex_cell(val) for val in row) + r" \\"
        for row in df.itertuples(index=False, name=None)
    ]

    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{_escape_latex(caption)}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{align_spec}}}",
        r"\toprule",
        header,
        r"\midrule",
        *body_lines,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")


def _stream_population_audit(
    input_path: Path,
    *,
    chunk_size: int,
    max_rows: int | None,
) -> dict[str, Any]:
    accumulators = {feature: _StreamingFeatureAccumulator() for feature in SUSY_ALL_FEATURES}
    nan_counts = {col: 0 for col in SUSY_COLUMNS}
    inf_counts = {col: 0 for col in SUSY_COLUMNS}
    target_chunks: list[np.ndarray] = []
    total_rows = 0

    for chunk in iter_susy_chunks(input_path, chunk_size=chunk_size, max_rows=max_rows):
        n_rows = len(chunk)
        if n_rows == 0:
            continue
        total_rows += n_rows
        for col in SUSY_COLUMNS:
            arr = chunk[col].to_numpy(dtype=np.float64, copy=False)
            nan_counts[col] += int(np.isnan(arr).sum())
            inf_counts[col] += int(np.isinf(arr).sum())
        for feature in SUSY_ALL_FEATURES:
            accumulators[feature].update(chunk[feature].to_numpy(dtype=np.float64, copy=False))
        target_vals = np.rint(chunk[SUSY_TARGET_COLUMN].to_numpy(dtype=np.float64, copy=False)).astype(np.int8)
        target_chunks.append(target_vals)

    if total_rows == 0:
        raise ValueError(f"SUSY input file yielded 0 rows: {input_path}")

    y_all = np.concatenate(target_chunks)
    bg_count = int(np.sum(y_all == 0))
    sig_count = int(np.sum(y_all == 1))

    return {
        "total_rows": total_rows,
        "y_all": y_all,
        "background_count": bg_count,
        "signal_count": sig_count,
        "background_pct": 100.0 * bg_count / total_rows,
        "signal_pct": 100.0 * sig_count / total_rows,
        "nan_counts": nan_counts,
        "inf_counts": inf_counts,
        "nan_total": int(sum(nan_counts.values())),
        "inf_total": int(sum(inf_counts.values())),
        "accumulators": accumulators,
    }


def _stratified_counts(total_n: int, n_bg: int, n_sig: int) -> tuple[int, int]:
    total_avail = n_bg + n_sig
    target_n = min(total_n, total_avail)
    sig_ratio = n_sig / total_avail
    sig_n = int(round(target_n * sig_ratio))
    sig_n = max(1, min(sig_n, n_sig))
    bg_n = target_n - sig_n
    if bg_n > n_bg:
        bg_n = n_bg
        sig_n = min(n_sig, target_n - bg_n)
    return bg_n, sig_n


def _plan_disjoint_splits(
    y_all: np.ndarray,
    *,
    seed: int,
    dry_run: bool,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx_bg = np.flatnonzero(y_all == 0)
    idx_sig = np.flatnonzero(y_all == 1)
    if len(idx_bg) < 4 or len(idx_sig) < 4:
        raise ValueError(
            f"Need at least 4 samples per class to create disjoint splits; got bg={len(idx_bg)}, sig={len(idx_sig)}."
        )

    idx_bg = rng.permutation(idx_bg)
    idx_sig = rng.permutation(idx_sig)
    total_rows = len(y_all)

    full_mode = (not dry_run) and (total_rows >= 65_000) and (len(idx_bg) >= 32_500) and (len(idx_sig) >= 30_000)

    if full_mode:
        holdout_bg, holdout_sig = _stratified_counts(10_000, len(idx_bg), len(idx_sig))
        dev_bg, dev_sig = _stratified_counts(50_000, len(idx_bg) - holdout_bg, len(idx_sig) - holdout_sig)
        q5k_each = 2_500
        q2k_each = 1_000

        c_bg = 0
        c_sig = 0
        holdout_idx = np.concatenate([idx_bg[c_bg : c_bg + holdout_bg], idx_sig[c_sig : c_sig + holdout_sig]])
        c_bg += holdout_bg
        c_sig += holdout_sig

        dev_idx = np.concatenate([idx_bg[c_bg : c_bg + dev_bg], idx_sig[c_sig : c_sig + dev_sig]])
        c_bg += dev_bg
        c_sig += dev_sig

        q5k_bg_slice = idx_bg[c_bg : c_bg + q5k_each]
        q5k_sig_slice = idx_sig[c_sig : c_sig + q5k_each]
        c_bg += q5k_each
        c_sig += q5k_each

        quantum_5k_idx = np.concatenate([q5k_bg_slice, q5k_sig_slice])
        quantum_2k_idx = np.concatenate([q5k_bg_slice[:q2k_each], q5k_sig_slice[:q2k_each]])

        rem_bg = len(idx_bg) - c_bg
        rem_sig = len(idx_sig) - c_sig
        if rem_bg + rem_sig >= 200_000:
            ref_bg, ref_sig = _stratified_counts(200_000, rem_bg, rem_sig)
            ref_idx = np.concatenate([idx_bg[c_bg : c_bg + ref_bg], idx_sig[c_sig : c_sig + ref_sig]])
        else:
            ref_bg, ref_sig = _stratified_counts(min(200_000, total_rows), len(idx_bg), len(idx_sig))
            ref_rng = np.random.default_rng(seed + 101)
            ref_idx = np.concatenate(
                [
                    ref_rng.choice(idx_bg, size=ref_bg, replace=False),
                    ref_rng.choice(idx_sig, size=ref_sig, replace=False),
                ]
            )
    else:
        # Proportional scaling for --dry-run or small synthetic tests; holdout is ALWAYS strictly disjoint
        holdout_target = min(10_000, max(10, int(round(total_rows * 0.15))))
        holdout_bg, holdout_sig = _stratified_counts(holdout_target, len(idx_bg) - 2, len(idx_sig) - 2)
        holdout_idx = np.concatenate([idx_bg[:holdout_bg], idx_sig[:holdout_sig]])

        rem_bg_arr = idx_bg[holdout_bg:]
        rem_sig_arr = idx_sig[holdout_sig:]
        rem_total = len(rem_bg_arr) + len(rem_sig_arr)

        dev_target = min(50_000, max(10, int(round(rem_total * 0.60))))
        dev_bg, dev_sig = _stratified_counts(dev_target, len(rem_bg_arr), len(rem_sig_arr))

        q5k_target_each = min(2_500, max(2, int(round(total_rows * 0.05))))
        # Keep dev and quantum_5k disjoint whenever remaining rows allow
        if (len(rem_bg_arr) - dev_bg >= q5k_target_each) and (len(rem_sig_arr) - dev_sig >= q5k_target_each):
            dev_idx = np.concatenate([rem_bg_arr[:dev_bg], rem_sig_arr[:dev_sig]])
            q5k_bg_slice = rem_bg_arr[dev_bg : dev_bg + q5k_target_each]
            q5k_sig_slice = rem_sig_arr[dev_sig : dev_sig + q5k_target_each]
        else:
            dev_idx = np.concatenate([rem_bg_arr[:dev_bg], rem_sig_arr[:dev_sig]])
            q5k_each = min(q5k_target_each, len(rem_bg_arr), len(rem_sig_arr))
            q5k_bg_slice = rem_bg_arr[:q5k_each]
            q5k_sig_slice = rem_sig_arr[:q5k_each]

        q2k_each = max(1, min(1_000, int(round(len(q5k_bg_slice) * 0.4))))
        quantum_5k_idx = np.concatenate([q5k_bg_slice, q5k_sig_slice])
        quantum_2k_idx = np.concatenate([q5k_bg_slice[:q2k_each], q5k_sig_slice[:q2k_each]])

        if total_rows <= 200_000:
            ref_idx = np.arange(total_rows, dtype=np.int64)
        else:
            ref_bg, ref_sig = _stratified_counts(200_000, len(idx_bg), len(idx_sig))
            ref_idx = np.concatenate([idx_bg[:ref_bg], idx_sig[:ref_sig]])

    # Deterministically shuffle each split so rows are well-mixed
    return {
        "ref": rng.permutation(ref_idx),
        "holdout_10k": rng.permutation(holdout_idx),
        "dev_50k": rng.permutation(dev_idx),
        "quantum_5k": rng.permutation(quantum_5k_idx),
        "quantum_2k": rng.permutation(quantum_2k_idx),
    }


def _extract_splits_streaming(
    input_path: Path,
    split_indices: dict[str, np.ndarray],
    *,
    chunk_size: int,
    max_rows: int | None,
) -> dict[str, pd.DataFrame]:
    needed = np.unique(np.concatenate(list(split_indices.values())))
    collected_parts: list[pd.DataFrame] = []
    collected_ids: list[np.ndarray] = []

    offset = 0
    for chunk in iter_susy_chunks(input_path, chunk_size=chunk_size, max_rows=max_rows):
        n_rows = len(chunk)
        end = offset + n_rows
        lo = int(np.searchsorted(needed, offset, side="left"))
        hi = int(np.searchsorted(needed, end, side="left"))
        if hi > lo:
            matched_global = needed[lo:hi]
            local_pos = matched_global - offset
            collected_parts.append(chunk.iloc[local_pos].copy())
            collected_ids.append(matched_global)
        offset = end

    combined = pd.concat(collected_parts, ignore_index=True)
    global_ids = np.concatenate(collected_ids)
    id_index = pd.Index(global_ids)

    frames: dict[str, pd.DataFrame] = {}
    for name, indices in split_indices.items():
        positions = id_index.get_indexer(indices)
        frames[name] = combined.iloc[positions].reset_index(drop=True)
    return frames


def _build_population_stats_table(
    audit: dict[str, Any],
    ref_df: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for feature in SUSY_ALL_FEATURES:
        acc: _StreamingFeatureAccumulator = audit["accumulators"][feature]
        col = ref_df[feature].to_numpy(dtype=np.float64, copy=False)
        col = col[np.isfinite(col)]
        p01, q1, median, q3, p99 = np.percentile(col, [1, 25, 50, 75, 99])
        iqr = float(q3 - q1)
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        outlier_pct = float(100.0 * np.mean((col < lower_fence) | (col > upper_fence)))
        rows.append(
            {
                "feature": feature,
                "feature_group": SUSY_FEATURE_GROUPS[feature],
                "mean": acc.mean,
                "std": acc.std,
                "min": acc.min_val,
                "p01": float(p01),
                "q1": float(q1),
                "median": float(median),
                "q3": float(q3),
                "p99": float(p99),
                "max": acc.max_val,
                "iqr": iqr,
                "skewness": acc.skewness,
                "kurtosis": acc.excess_kurtosis,
                "outlier_pct_iqr": outlier_pct,
                "nan_count": audit["nan_counts"][feature],
                "inf_count": audit["inf_counts"][feature],
            }
        )
    return pd.DataFrame(rows)


def _stratified_subsample_df(df: pd.DataFrame, max_n: int, seed: int) -> pd.DataFrame:
    if len(df) <= max_n:
        return df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    y = df[SUSY_TARGET_COLUMN].to_numpy()
    idx_bg = rng.permutation(np.flatnonzero(y == 0))
    idx_sig = rng.permutation(np.flatnonzero(y == 1))
    bg_n, sig_n = _stratified_counts(max_n, len(idx_bg), len(idx_sig))
    chosen = rng.permutation(np.concatenate([idx_bg[:bg_n], idx_sig[:sig_n]]))
    return df.iloc[chosen].reset_index(drop=True)


def _balanced_subsample_df(df: pd.DataFrame, max_n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = df[SUSY_TARGET_COLUMN].to_numpy()
    idx_bg = rng.permutation(np.flatnonzero(y == 0))
    idx_sig = rng.permutation(np.flatnonzero(y == 1))
    per_class = min(max_n // 2, len(idx_bg), len(idx_sig))
    chosen = rng.permutation(np.concatenate([idx_bg[:per_class], idx_sig[:per_class]]))
    return df.iloc[chosen].reset_index(drop=True)


def _build_univariate_discriminability_table(
    ref_df: pd.DataFrame,
    *,
    seed: int,
    dry_run: bool,
) -> tuple[pd.DataFrame, int]:
    y = ref_df[SUSY_TARGET_COLUMN].to_numpy(dtype=np.int8)
    mi_cap = 5_000 if dry_run else 50_000
    mi_df = _stratified_subsample_df(ref_df, max_n=mi_cap, seed=seed + 11)
    mi_values = mutual_info_classif(
        mi_df[list(SUSY_ALL_FEATURES)].to_numpy(dtype=np.float64),
        mi_df[SUSY_TARGET_COLUMN].to_numpy(dtype=np.int8),
        random_state=seed,
    )
    mi_map = dict(zip(SUSY_ALL_FEATURES, mi_values))

    sig_mask = y == 1
    bg_mask = y == 0

    rows = []
    for feature in SUSY_ALL_FEATURES:
        x = ref_df[feature].to_numpy(dtype=np.float64)
        auc_raw = float(roc_auc_score(y, x))
        auc_sym = max(auc_raw, 1.0 - auc_raw)
        direction = "+" if auc_raw >= 0.5 else "-"
        ks_res = ks_2samp(x[sig_mask], x[bg_mask])
        w_dist = float(wasserstein_distance(x[sig_mask], x[bg_mask]))
        rows.append(
            {
                "feature": feature,
                "feature_group": SUSY_FEATURE_GROUPS[feature],
                "roc_auc": auc_sym,
                "roc_auc_raw": auc_raw,
                "direction": direction,
                "mutual_info": float(mi_map[feature]),
                "ks_stat": float(ks_res.statistic),
                "ks_pvalue": float(ks_res.pvalue),
                "wasserstein_1d": w_dist,
            }
        )
    df = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    return df, len(mi_df)


def _compute_fisher_f1(df: pd.DataFrame, features: tuple[str, ...]) -> dict[str, float]:
    y = df[SUSY_TARGET_COLUMN].to_numpy()
    sig = df.loc[y == 1, list(features)]
    bg = df.loc[y == 0, list(features)]
    f1: dict[str, float] = {}
    for feature in features:
        v_sig = float(sig[feature].var(ddof=1))
        v_bg = float(bg[feature].var(ddof=1))
        denom = v_sig + v_bg
        num = float((sig[feature].mean() - bg[feature].mean()) ** 2)
        f1[feature] = num / denom if denom > 0.0 else 0.0
    return f1


def _build_correlations_pca_and_separability(
    ref_df: pd.DataFrame,
    tables_dir: Path,
    *,
    seed: int,
    dry_run: bool,
) -> dict[str, Any]:
    low_cols = list(SUSY_LOW_LEVEL_FEATURES)
    pearson_low8 = ref_df[low_cols].corr(method="pearson")
    spearman_low8 = ref_df[low_cols].corr(method="spearman")
    y_ref = ref_df[SUSY_TARGET_COLUMN].to_numpy()
    corr_sig = ref_df.loc[y_ref == 1, low_cols].corr(method="pearson")
    corr_bg = ref_df.loc[y_ref == 0, low_cols].corr(method="pearson")
    corr_abs_diff = (corr_sig - corr_bg).abs()

    pearson_low8.to_csv(tables_dir / "corr_pearson_low8.csv")
    spearman_low8.to_csv(tables_dir / "corr_spearman_low8.csv")
    corr_abs_diff.to_csv(tables_dir / "corr_abs_diff_signal_vs_bg_low8.csv")

    # PCA on standardized 8 raw kinematic features
    scaler_low8 = StandardScaler()
    x_low8_std = scaler_low8.fit_transform(ref_df[low_cols].to_numpy(dtype=np.float64))
    pca_low8 = PCA(n_components=len(low_cols), random_state=seed)
    pca_low8.fit(x_low8_std)
    evr = pca_low8.explained_variance_ratio_
    cum_evr = np.cumsum(evr)
    pca_df = pd.DataFrame(
        {
            "component": [f"PC{i + 1}" for i in range(len(evr))],
            "explained_variance_ratio": evr,
            "cumulative_explained_variance": cum_evr,
        }
    )
    pca_df.to_csv(tables_dir / "pca_explained_variance_low8.csv", index=False)

    # Separability diagnostics on stratified sample
    sep_cap = 4_000 if dry_run else 20_000
    sep_df = _stratified_subsample_df(ref_df, max_n=sep_cap, seed=seed + 23)
    y_sep = sep_df[SUSY_TARGET_COLUMN].to_numpy(dtype=np.int8)

    sil_cap = min(2_000 if dry_run else 5_000, len(sep_df))
    sil_df = _stratified_subsample_df(sep_df, max_n=sil_cap, seed=seed + 29)
    y_sil = sil_df[SUSY_TARGET_COLUMN].to_numpy(dtype=np.int8)

    min_class_count = int(min(np.sum(y_sep == 0), np.sum(y_sep == 1)))
    n_splits = min(5, max(2, min_class_count))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    fisher_by_group: dict[str, dict[str, float]] = {}
    sep_rows: list[dict[str, Any]] = []

    for group_name, features in (("low_level_8", SUSY_LOW_LEVEL_FEATURES), ("all_18", SUSY_ALL_FEATURES)):
        f1_map = _compute_fisher_f1(sep_df, features)
        fisher_by_group[group_name] = f1_map
        max_f1_feature = max(f1_map, key=f1_map.get)

        x_sil_std = StandardScaler().fit_transform(sil_df[list(features)].to_numpy(dtype=np.float64))
        sil = float(silhouette_score(x_sil_std, y_sil))

        x_sep = sep_df[list(features)].to_numpy(dtype=np.float64)
        for model_name, clf in (
            ("LogisticRegression", LogisticRegression(max_iter=1000, random_state=seed)),
            ("LDA", LinearDiscriminantAnalysis()),
        ):
            pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
            scores = cross_validate(
                pipe,
                x_sep,
                y_sep,
                cv=cv,
                scoring=["accuracy", "roc_auc"],
                n_jobs=1,
            )
            sep_rows.append(
                {
                    "feature_set": group_name,
                    "n_features": len(features),
                    "model": model_name,
                    "sample_size": len(sep_df),
                    "cv_folds": n_splits,
                    "cv_accuracy_mean": float(np.mean(scores["test_accuracy"])),
                    "cv_accuracy_std": float(np.std(scores["test_accuracy"], ddof=1)),
                    "cv_roc_auc_mean": float(np.mean(scores["test_roc_auc"])),
                    "cv_roc_auc_std": float(np.std(scores["test_roc_auc"], ddof=1)),
                    "fisher_f1_max": float(f1_map[max_f1_feature]),
                    "fisher_f1_max_feature": max_f1_feature,
                    "fisher_f1_mean": float(np.mean(list(f1_map.values()))),
                    "silhouette_std_space": sil,
                }
            )

    sep_table = pd.DataFrame(sep_rows)
    return {
        "pearson_low8": pearson_low8,
        "spearman_low8": spearman_low8,
        "corr_abs_diff_low8": corr_abs_diff,
        "pca_df": pca_df,
        "separability_table": sep_table,
        "fisher_f1_all18": fisher_by_group["all_18"],
        "fisher_f1_low8": fisher_by_group["low_level_8"],
        "separability_sample_size": len(sep_df),
        "silhouette_sample_size": len(sil_df),
    }


def _histogram_entropy(values: np.ndarray, n_bins: int = 32) -> tuple[float, float]:
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    if vmax <= vmin:
        return 0.0, 0.0
    counts, _ = np.histogram(values, bins=n_bins, range=(vmin, vmax))
    probs = counts / np.sum(counts)
    probs = probs[probs > 0.0]
    entropy_bits = float(-np.sum(probs * np.log2(probs)))
    entropy_norm = float(entropy_bits / math.log2(n_bins))
    return entropy_bits, entropy_norm


def _build_scaling_diagnostics(
    ref_df: pd.DataFrame,
    *,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    low_cols = list(SUSY_LOW_LEVEL_FEATURES)
    x_raw = ref_df[low_cols].to_numpy(dtype=np.float64)

    x_std = StandardScaler().fit_transform(x_raw)
    x_minmax = MinMaxScaler(feature_range=(0.0, 2.0 * np.pi)).fit_transform(x_raw)
    x_robust = RobustScaler().fit_transform(x_raw)

    p01 = np.percentile(x_raw, 1, axis=0)
    p99 = np.percentile(x_raw, 99, axis=0)
    x_clipped = np.clip(x_raw, p01, p99)
    x_clip_minmax = MinMaxScaler(feature_range=(0.0, 2.0 * np.pi)).fit_transform(x_clipped)

    n_quantiles = min(1_000, len(x_raw))
    qt = QuantileTransformer(
        n_quantiles=n_quantiles,
        output_distribution="uniform",
        random_state=seed,
    )
    x_quantile = qt.fit_transform(x_raw) * (2.0 * np.pi)

    scaled_arrays = {
        "standard_scaler": x_std,
        "minmax_0_2pi": x_minmax,
        "robust_scaler": x_robust,
        "clip_p01_p99_minmax_0_2pi": x_clip_minmax,
        "quantile_uniform_0_2pi": x_quantile,
    }

    rows = []
    plot_cache: dict[str, dict[str, np.ndarray]] = {}
    for col_idx, feature in enumerate(low_cols):
        if feature in CRITICAL_ANGULAR_FEATURES:
            plot_cache[feature] = {
                "minmax_0_2pi": x_minmax[:, col_idx],
                "clip_p01_p99_minmax_0_2pi": x_clip_minmax[:, col_idx],
                "quantile_uniform_0_2pi": x_quantile[:, col_idx],
            }
        for scaler_name, mat in scaled_arrays.items():
            vals = mat[:, col_idx]
            vmin = float(np.min(vals))
            vmax = float(np.max(vals))
            q1, median, q3 = np.percentile(vals, [25, 50, 75])
            threshold_10 = vmin + 0.10 * (vmax - vmin)
            frac_bottom_10 = float(np.mean(vals <= threshold_10))
            entropy_bits, entropy_norm = _histogram_entropy(vals, n_bins=32)
            rows.append(
                {
                    "feature": feature,
                    "scaler": scaler_name,
                    "min": vmin,
                    "median": float(median),
                    "iqr": float(q3 - q1),
                    "max": vmax,
                    "frac_bottom_10pct": frac_bottom_10,
                    "hist_entropy_bits": entropy_bits,
                    "hist_entropy_norm": entropy_norm,
                }
            )
    return pd.DataFrame(rows), plot_cache


def _export_and_validate_datasets(
    split_frames: dict[str, pd.DataFrame],
    split_indices: dict[str, np.ndarray],
    *,
    input_path: Path,
    datasets_dir: Path,
    seed: int,
    dry_run: bool,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    datasets_dir.mkdir(parents=True, exist_ok=True)
    ref_df = split_frames["ref"]

    # Hard assertion against data leakage between holdout and dev/quantum sets
    holdout_set = set(split_indices["holdout_10k"].tolist())
    for other_key in ("dev_50k", "quantum_5k", "quantum_2k"):
        overlap = holdout_set.intersection(split_indices[other_key].tolist())
        if overlap:
            raise AssertionError(
                f"Data leakage detected: holdout_10k overlaps with {other_key} on {len(overlap)} rows."
            )
    if not set(split_indices["quantum_2k"].tolist()).issubset(set(split_indices["quantum_5k"].tolist())):
        raise AssertionError("quantum_2k must be a strict deterministic subset of quantum_5k.")

    dataset_specs = [
        ("holdout_10k", "susy_test_holdout_10k_stratified.csv", "stratified", False, None),
        ("dev_50k", "susy_dev_50k_stratified.csv", "stratified", True, None),
        ("quantum_5k", "susy_quantum_pool_5k_balanced.csv", "balanced_50_50", True, None),
        ("quantum_2k", "susy_quantum_pool_2k_balanced.csv", "balanced_50_50", True, "susy_quantum_pool_5k_balanced.csv"),
    ]

    try:
        portable_source = str(input_path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        portable_source = input_path.name

    manifest_entries: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []

    for key, filename, balance_type, disjoint_from_holdout, subset_of in dataset_specs:
        df = split_frames[key]
        csv_path = datasets_dir / filename
        df.to_csv(csv_path, index=False)

        y = df[SUSY_TARGET_COLUMN].to_numpy(dtype=np.int8)
        sig_count = int(np.sum(y == 1))
        bg_count = int(np.sum(y == 0))
        sha256 = compute_file_sha256(csv_path)

        manifest_entries.append(
            {
                "id": key,
                "filename": filename,
                "relative_path": f"datasets/{filename}",
                "num_rows": int(len(df)),
                "signal_count": sig_count,
                "background_count": bg_count,
                "signal_ratio": float(sig_count / len(df)),
                "balance_type": balance_type,
                "disjoint_from_holdout": disjoint_from_holdout,
                "subset_of": subset_of,
                "sha256": sha256,
            }
        )

        for feature in SUSY_LOW_LEVEL_FEATURES:
            ref_vals = ref_df[feature].to_numpy(dtype=np.float64)
            sub_vals = df[feature].to_numpy(dtype=np.float64)
            ks_res = ks_2samp(ref_vals, sub_vals)
            w_dist = float(wasserstein_distance(ref_vals, sub_vals))
            validation_rows.append(
                {
                    "dataset": key,
                    "balance_type": balance_type,
                    "num_rows": int(len(df)),
                    "feature": feature,
                    "ks_stat": float(ks_res.statistic),
                    "ks_pvalue": float(ks_res.pvalue),
                    "wasserstein_1d": w_dist,
                }
            )

    manifest = {
        "seed": seed,
        "dry_run": dry_run,
        "source_file": portable_source,
        "source_sha256": compute_file_sha256(input_path),
        "disjoint_holdout_verified": True,
        "quantum_2k_subset_of_5k_verified": True,
        "datasets": manifest_entries,
    }
    (datasets_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return pd.DataFrame(validation_rows), manifest


def _style_legend(ax: plt.Axes, **kwargs: Any) -> None:
    legend = ax.legend(
        frameon=True,
        fancybox=False,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.95,
        **kwargs,
    )
    if legend is not None:
        legend.get_frame().set_linewidth(0.8)


def _save_figure(fig: plt.Figure, figures_dir: Path, stem: str) -> dict[str, Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = figures_dir / f"{stem}.pdf"
    png_path = figures_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {"pdf": pdf_path, "png": png_path}


def _plot_fig01_kinematic_distributions(
    ref_df: pd.DataFrame,
    figures_dir: Path,
    *,
    seed: int,
) -> dict[str, Path]:
    sns.set_theme(style="white")
    plot_df = _stratified_subsample_df(ref_df, max_n=40_000, seed=seed + 31)
    y = plot_df[SUSY_TARGET_COLUMN].to_numpy()
    bg_df = plot_df.loc[y == 0]
    sig_df = plot_df.loc[y == 1]

    fig, axes = plt.subplots(2, 4, figsize=(20, 9.5))
    axes_flat = axes.ravel()

    for idx, feature in enumerate(SUSY_LOW_LEVEL_FEATURES):
        ax = axes_flat[idx]
        all_vals = plot_df[feature].to_numpy(dtype=np.float64)
        lo, hi = np.percentile(all_vals, [0.5, 99.5])
        clipped_note = ""
        if np.max(all_vals) > hi * 1.25:
            clipped_note = " (display $\\leq$ P99.5)"

        bg_vals = bg_df[feature].to_numpy(dtype=np.float64)
        sig_vals = sig_df[feature].to_numpy(dtype=np.float64)
        bg_disp = bg_vals[(bg_vals >= lo) & (bg_vals <= hi)]
        sig_disp = sig_vals[(sig_vals >= lo) & (sig_vals <= hi)]

        ax.hist(bg_disp, bins=40, density=True, alpha=0.25, color=BG_COLOR, label="Background (0)")
        ax.hist(sig_disp, bins=40, density=True, alpha=0.25, color=SIG_COLOR, label="Signal (1)")
        sns.kdeplot(bg_disp, ax=ax, color=BG_COLOR, linewidth=2.2, warn_singular=False)
        sns.kdeplot(sig_disp, ax=ax, color=SIG_COLOR, linewidth=2.2, linestyle="--", warn_singular=False)

        ax.set_title(f"{SUSY_FEATURE_LABELS[feature]}{clipped_note}", fontsize=14, pad=8)
        ax.set_xlabel("Feature Value", fontsize=12)
        if idx % 4 == 0:
            ax.set_ylabel("Density", fontsize=12)
        ax.tick_params(labelsize=11)
        ax.grid(axis="both", linestyle="--", alpha=0.6)
        if idx == 0:
            _style_legend(ax, loc="upper right", fontsize=10)

    fig.suptitle(
        "SUSY Raw Kinematic Distributions (8 Low-Level Features: Signal vs Background)",
        fontsize=18,
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    return _save_figure(fig, figures_dir, "fig01_kinematic_distributions")


def _plot_fig02_univariate_discriminability(
    univ_df: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, Path]:
    sns.set_theme(style="white")
    ordered = univ_df.sort_values("roc_auc", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(ordered))
    colors = [LOW_COLOR if grp == "low_level_8" else HIGH_COLOR for grp in ordered["feature_group"]]
    labels = [SUSY_FEATURE_LABELS.get(feat, feat) for feat in ordered["feature"]]

    fig, axes = plt.subplots(1, 2, figsize=(17, 8.5), sharey=True)

    # Panel A: ROC-AUC lollipop
    ax0 = axes[0]
    ax0.hlines(y=y_pos, xmin=0.5, xmax=ordered["roc_auc"], color=colors, linewidth=2.2, alpha=0.85)
    for y_i, auc_val, grp in zip(y_pos, ordered["roc_auc"], ordered["feature_group"]):
        marker = "o" if grp == "low_level_8" else "D"
        color = LOW_COLOR if grp == "low_level_8" else HIGH_COLOR
        ax0.plot(auc_val, y_i, marker=marker, color=color, markersize=9)
    ax0.axvline(0.5, color="#555555", linestyle=":", linewidth=1.4)
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(labels, fontsize=12)
    ax0.set_xlabel("Univariate ROC-AUC (max(AUC, 1-AUC))", fontsize=14)
    ax0.set_title("(a) Univariate ROC-AUC", fontsize=16, pad=10)
    ax0.set_xlim(0.49, max(0.82, float(ordered["roc_auc"].max()) + 0.04))
    ax0.grid(axis="both", linestyle="--", alpha=0.6)
    ax0.tick_params(labelsize=12)

    # Panel B: Mutual Information lollipop
    ax1 = axes[1]
    ax1.hlines(y=y_pos, xmin=0.0, xmax=ordered["mutual_info"], color=colors, linewidth=2.2, alpha=0.85)
    for y_i, mi_val, grp in zip(y_pos, ordered["mutual_info"], ordered["feature_group"]):
        marker = "o" if grp == "low_level_8" else "D"
        color = LOW_COLOR if grp == "low_level_8" else HIGH_COLOR
        ax1.plot(mi_val, y_i, marker=marker, color=color, markersize=9)
    ax1.set_xlabel("Mutual Information (nats)", fontsize=14)
    ax1.set_title("(b) Univariate Mutual Information", fontsize=16, pad=10)
    ax1.set_xlim(0.0, max(0.12, float(ordered["mutual_info"].max()) * 1.15))
    ax1.grid(axis="both", linestyle="--", alpha=0.6)
    ax1.tick_params(labelsize=12)

    # Custom shared legend
    handles = [
        plt.Line2D([0], [0], color=LOW_COLOR, marker="o", lw=2.2, markersize=9, label="Low-level kinematic (8)"),
        plt.Line2D([0], [0], color=HIGH_COLOR, marker="D", lw=2.2, markersize=9, label="High-level derived (10)"),
    ]
    _style_legend(ax1, handles=handles, loc="lower right", fontsize=12)

    fig.suptitle(
        "Univariate Discriminative Power: 8 Raw Kinematic vs 10 High-Level Derived Features",
        fontsize=18,
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    return _save_figure(fig, figures_dir, "fig02_univariate_discriminability")


def _plot_fig03_correlation_structure(
    pearson_df: pd.DataFrame,
    spearman_df: pd.DataFrame,
    abs_diff_df: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, Path]:
    sns.set_theme(style="white")
    short_names = [SUSY_SHORT_LABELS[f] for f in SUSY_LOW_LEVEL_FEATURES]

    fig, axes = plt.subplots(1, 3, figsize=(21, 6.5))
    panels = [
        (pearson_df, "(a) Pearson Correlation ($r$)", "RdBu_r", -1.0, 1.0),
        (spearman_df, "(b) Spearman Correlation ($\\rho$)", "RdBu_r", -1.0, 1.0),
        (abs_diff_df, "(c) Class Diff $|R_{\\mathrm{sig}} - R_{\\mathrm{bg}}|$", "magma_r", 0.0, max(0.25, float(abs_diff_df.to_numpy().max()))),
    ]

    for ax, (mat, title, cmap, vmin, vmax) in zip(axes, panels):
        sns.heatmap(
            mat.to_numpy(dtype=np.float64),
            ax=ax,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            annot=True,
            fmt=".2f",
            square=True,
            xticklabels=short_names,
            yticklabels=short_names,
            annot_kws={"size": 9},
            cbar_kws={"shrink": 0.8},
        )
        ax.set_title(title, fontsize=15, pad=10)
        ax.tick_params(labelsize=11)

    fig.suptitle("Correlation Structure of the 8 Raw SUSY Kinematic Features", fontsize=18, y=1.01)
    fig.tight_layout()
    return _save_figure(fig, figures_dir, "fig03_correlation_structure")


def _plot_fig04_pca_and_manifold_separability(
    ref_df: pd.DataFrame,
    pca_df: pd.DataFrame,
    figures_dir: Path,
    *,
    seed: int,
    dry_run: bool,
) -> dict[str, Path]:
    sns.set_theme(style="white")
    low_cols = list(SUSY_LOW_LEVEL_FEATURES)
    vis_n = 400 if dry_run else 2_000
    vis_df = _balanced_subsample_df(ref_df, max_n=min(vis_n, len(ref_df)), seed=seed + 41)
    y_vis = vis_df[SUSY_TARGET_COLUMN].to_numpy()
    x_vis_std = StandardScaler().fit_transform(vis_df[low_cols].to_numpy(dtype=np.float64))

    pca_2d = PCA(n_components=2, random_state=seed).fit_transform(x_vis_std)
    perplexity = min(30, max(5, (len(x_vis_std) - 1) // 3))
    tsne_2d = TSNE(
        n_components=2,
        perplexity=perplexity,
        max_iter=500,
        init="pca",
        learning_rate="auto",
        random_state=seed,
    ).fit_transform(x_vis_std)

    fig, axes = plt.subplots(1, 3, figsize=(21, 6.5))

    # (a) Cumulative PCA explained variance
    ax0 = axes[0]
    comps = np.arange(1, len(pca_df) + 1)
    cum_pct = 100.0 * pca_df["cumulative_explained_variance"].to_numpy()
    ind_pct = 100.0 * pca_df["explained_variance_ratio"].to_numpy()
    ax0.plot(comps, cum_pct, marker="o", linewidth=2.5, markersize=9, color=LOW_COLOR, label="Cumulative Variance (%)")
    ax0.plot(comps, ind_pct, marker="s", linewidth=2.0, markersize=7, linestyle="--", color=HIGH_COLOR, label="Per-Component (%)")
    ax0.axhline(90.0, color="#666666", linestyle=":", linewidth=1.4, label="90% threshold")
    ax0.axhline(95.0, color="#222222", linestyle="-.", linewidth=1.4, label="95% threshold")
    ax0.set_xticks(comps)
    ax0.set_ylim(0, 105)
    ax0.set_xlabel("Number of Principal Components", fontsize=14)
    ax0.set_ylabel("Explained Variance (%)", fontsize=14)
    ax0.set_title("(a) PCA Variance (8 Raw Features)", fontsize=15, pad=10)
    ax0.grid(axis="both", linestyle="--", alpha=0.6)
    ax0.tick_params(labelsize=12)
    _style_legend(ax0, loc="center right", fontsize=10)

    # (b) 2D PCA projection
    ax1 = axes[1]
    for cls, color, label in ((0, BG_COLOR, "Background (0)"), (1, SIG_COLOR, "Signal (1)")):
        mask = y_vis == cls
        ax1.scatter(pca_2d[mask, 0], pca_2d[mask, 1], s=14, alpha=0.45, color=color, label=label, edgecolors="none")
    ax1.set_xlabel("PC1", fontsize=14)
    ax1.set_ylabel("PC2", fontsize=14)
    ax1.set_title(f"(b) 2D PCA Projection (N={len(vis_df)})", fontsize=15, pad=10)
    ax1.grid(axis="both", linestyle="--", alpha=0.6)
    ax1.tick_params(labelsize=12)
    _style_legend(ax1, loc="upper right", fontsize=11)

    # (c) 2D t-SNE projection
    ax2 = axes[2]
    for cls, color, label in ((0, BG_COLOR, "Background (0)"), (1, SIG_COLOR, "Signal (1)")):
        mask = y_vis == cls
        ax2.scatter(tsne_2d[mask, 0], tsne_2d[mask, 1], s=14, alpha=0.45, color=color, label=label, edgecolors="none")
    ax2.set_xlabel("t-SNE 1", fontsize=14)
    ax2.set_ylabel("t-SNE 2", fontsize=14)
    ax2.set_title(f"(c) 2D t-SNE Manifold (N={len(vis_df)})", fontsize=15, pad=10)
    ax2.grid(axis="both", linestyle="--", alpha=0.6)
    ax2.tick_params(labelsize=12)
    _style_legend(ax2, loc="upper right", fontsize=11)

    fig.suptitle("Dimensionality Retention & Class Overlap in the 8-Qubit Raw Kinematic Space", fontsize=18, y=1.01)
    fig.tight_layout()
    return _save_figure(fig, figures_dir, "fig04_pca_and_manifold_separability")


def _plot_fig05_scaling_angular_diagnostics(
    scaling_df: pd.DataFrame,
    plot_cache: dict[str, dict[str, np.ndarray]],
    figures_dir: Path,
) -> dict[str, Path]:
    sns.set_theme(style="white")
    scaler_cols = [
        ("minmax_0_2pi", r"MinMax $[0, 2\pi]$", "#d62728"),
        ("clip_p01_p99_minmax_0_2pi", r"Clip P01–P99 + MinMax $[0, 2\pi]$", "#2ca02c"),
        ("quantile_uniform_0_2pi", r"Quantile Uniform $[0, 2\pi]$", "#1f77b4"),
    ]
    lookup = scaling_df.set_index(["feature", "scaler"])

    fig, axes = plt.subplots(len(CRITICAL_ANGULAR_FEATURES), 3, figsize=(18, 12), sharex=True)
    for row_idx, feature in enumerate(CRITICAL_ANGULAR_FEATURES):
        for col_idx, (scaler_key, scaler_title, color) in enumerate(scaler_cols):
            ax = axes[row_idx, col_idx]
            vals = plot_cache[feature][scaler_key]
            ax.hist(vals, bins=32, range=(0.0, 2.0 * np.pi), density=True, color=color, alpha=0.72, edgecolor="white", linewidth=0.4)
            stats_row = lookup.loc[(feature, scaler_key)]
            h_norm = float(stats_row["hist_entropy_norm"])
            bot10 = 100.0 * float(stats_row["frac_bottom_10pct"])
            ax.text(
                0.97,
                0.92,
                f"$H_{{\\mathrm{{norm}}}}$={h_norm:.2f}\nBottom 10%: {bot10:.1f}%",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=10,
                bbox={"boxstyle": "square,pad=0.3", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
            )
            if row_idx == 0:
                ax.set_title(scaler_title, fontsize=14, pad=10)
            if col_idx == 0:
                ax.set_ylabel(f"{SUSY_FEATURE_LABELS[feature]}\nDensity", fontsize=12)
            if row_idx == len(CRITICAL_ANGULAR_FEATURES) - 1:
                ax.set_xlabel("Encoded Rotation Angle (rad)", fontsize=12)
                ax.set_xticks([0.0, np.pi / 2, np.pi, 1.5 * np.pi, 2.0 * np.pi])
                ax.set_xticklabels(["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
            ax.grid(axis="both", linestyle="--", alpha=0.6)
            ax.tick_params(labelsize=11)

    fig.suptitle(
        "Angular Encoding Coverage Diagnostics: Outlier Compression vs Clipping & Quantile Scaling",
        fontsize=18,
        y=0.995,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.97])
    return _save_figure(fig, figures_dir, "fig05_scaling_angular_diagnostics")


def log_eda_to_wandb(
    *,
    output_dir: Path,
    summary: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    figures: dict[str, dict[str, Path]],
    wandb_project: str,
    wandb_group: str,
    wandb_job_type: str,
    wandb_entity: str | None,
    dry_run: bool,
    wandb_module: Any = None,
) -> dict[str, Any] | None:
    if os.environ.get("WANDB_MODE", "").strip().lower() == "disabled":
        return None
    wb = wandb_module
    if wb is None:
        import wandb as wb  # type: ignore[no-redef]

    init_kwargs: dict[str, Any] = {
        "project": wandb_project,
        "group": wandb_group,
        "job_type": wandb_job_type,
        "name": f"exp01-eda-susy-{'dry-run' if dry_run else 'full'}-s{summary['seed']}",
        "tags": ["exp01", "eda", "susy", "dry-run" if dry_run else "full"],
        "config": {
            "seed": summary["seed"],
            "dry_run": dry_run,
            "total_rows": summary["population"]["total_rows"],
            "quantile_sample_size": summary["population"]["quantile_sample_size"],
            "mi_sample_size": summary["univariate"]["mi_sample_size"],
            "separability_sample_size": summary["separability"]["sample_size"],
        },
    }
    if wandb_entity:
        init_kwargs["entity"] = wandb_entity

    run = wb.init(**init_kwargs)
    logged_artifacts: list[Any] = []
    try:
        scalars: dict[str, Any] = {
            "eda/total_rows": summary["population"]["total_rows"],
            "eda/signal_pct": summary["population"]["signal_pct"],
            "eda/background_pct": summary["population"]["background_pct"],
            "eda/nan_total": summary["population"]["nan_total"],
            "eda/inf_total": summary["population"]["inf_total"],
            "eda/low8_max_roc_auc": summary["univariate"]["low_level_8_max_roc_auc"],
            "eda/high10_max_roc_auc": summary["univariate"]["high_level_10_max_roc_auc"],
            "eda/low8_max_mutual_info": summary["univariate"]["low_level_8_max_mutual_info"],
            "eda/high10_max_mutual_info": summary["univariate"]["high_level_10_max_mutual_info"],
            "eda/pca_low8_cumvar_6pc": summary["pca_low8"]["cumvar_6pc"],
            "eda/pca_low8_cumvar_7pc": summary["pca_low8"]["cumvar_7pc"],
            "eda/subsample_min_ks_pvalue": summary["subsample_validation"]["min_ks_pvalue"],
            "eda/subsample_max_ks_stat": summary["subsample_validation"]["max_ks_stat"],
        }
        for key, value in summary["separability"]["linear_thermometer"].items():
            scalars[f"eda/{key}"] = value

        payload: dict[str, Any] = dict(scalars)
        if getattr(wb, "Table", None) is not None:
            for table_key, df in tables.items():
                payload[f"tables/{table_key}"] = wb.Table(
                    columns=list(df.columns),
                    data=df.values.tolist(),
                )
        if getattr(wb, "Image", None) is not None:
            for fig_key, paths in figures.items():
                payload[f"figures/{fig_key}"] = wb.Image(str(paths["png"]))

        wb.log(payload)

        log_fn = getattr(run, "log_artifact", None) or getattr(wb, "log_artifact", None)
        if getattr(wb, "Artifact", None) is not None and log_fn is not None:
            report_art = wb.Artifact(
                name="susy-eda-report",
                type="eda-report",
                metadata={
                    "seed": summary["seed"],
                    "dry_run": dry_run,
                    "total_rows": summary["population"]["total_rows"],
                },
            )
            if hasattr(report_art, "add_dir"):
                report_art.add_dir(str(output_dir / "tables"), name="tables")
                report_art.add_dir(str(output_dir / "figures"), name="figures")
            else:
                for path in sorted((output_dir / "tables").glob("*")):
                    if path.is_file():
                        report_art.add_file(str(path), name=f"tables/{path.name}")
                for path in sorted((output_dir / "figures").glob("*")):
                    if path.is_file():
                        report_art.add_file(str(path), name=f"figures/{path.name}")
            report_art.add_file(str(output_dir / "eda_summary.json"), name="eda_summary.json")
            log_fn(report_art)
            logged_artifacts.append(report_art)

            dataset_art = wb.Artifact(
                name="susy-benchmark-datasets",
                type="dataset",
                metadata={
                    "seed": summary["seed"],
                    "dry_run": dry_run,
                    "disjoint_holdout_verified": True,
                },
            )
            if hasattr(dataset_art, "add_dir"):
                dataset_art.add_dir(str(output_dir / "datasets"), name="datasets")
            else:
                for path in sorted((output_dir / "datasets").glob("*")):
                    if path.is_file():
                        dataset_art.add_file(str(path), name=f"datasets/{path.name}")
            log_fn(dataset_art)
            logged_artifacts.append(dataset_art)

        return {"run": run, "artifacts": logged_artifacts}
    finally:
        wb.finish()


def run_susy_eda(
    *,
    input_path: str | Path = "data/susy/SUSY.csv.gz",
    output_dir: str | Path = "results/exp01_eda_susy",
    seed: int = 42,
    chunk_size: int = 250_000,
    max_rows: int | None = None,
    dry_run: bool = False,
    enable_wandb: bool = False,
    wandb_project: str = "GA-QSVM-SUSY",
    wandb_group: str = "exp01-eda-susy",
    wandb_job_type: str = "full-eda",
    wandb_entity: str | None = None,
    wandb_module: Any = None,
) -> dict[str, Any]:
    """Execute the complete reproducible Experiment 1 (exp01-eda-susy) pipeline."""
    source_path = Path(input_path)
    out_root = Path(output_dir)
    tables_dir = out_root / "tables"
    figures_dir = out_root / "figures"
    datasets_dir = out_root / "datasets"
    for directory in (tables_dir, figures_dir, datasets_dir):
        directory.mkdir(parents=True, exist_ok=True)

    effective_max_rows = max_rows
    if dry_run and effective_max_rows is None:
        effective_max_rows = 20_000

    # Block A: Full streaming population audit + deterministic disjoint split extraction
    audit = _stream_population_audit(
        source_path,
        chunk_size=chunk_size,
        max_rows=effective_max_rows,
    )
    split_indices = _plan_disjoint_splits(audit["y_all"], seed=seed, dry_run=dry_run)
    split_frames = _extract_splits_streaming(
        source_path,
        split_indices,
        chunk_size=chunk_size,
        max_rows=effective_max_rows,
    )
    ref_df = split_frames["ref"]

    table_01 = _build_population_stats_table(audit, ref_df)
    _write_table_csv_and_tex(
        table_01,
        tables_dir / "table_01_population_stats.csv",
        tables_dir / "table_01_population_stats.tex",
        caption=(
            f"SUSY population summary statistics (exact streaming moments over N={audit['total_rows']:,}; "
            f"quantiles and IQR outliers over stratified reference sample N={len(ref_df):,})."
        ),
        label="tab:susy_population_stats",
    )

    # Block B: Univariate discriminative power (low-level 8 vs high-level 10)
    table_02, mi_sample_size = _build_univariate_discriminability_table(
        ref_df,
        seed=seed,
        dry_run=dry_run,
    )
    _write_table_csv_and_tex(
        table_02,
        tables_dir / "table_02_univariate_discriminability.csv",
        tables_dir / "table_02_univariate_discriminability.tex",
        caption="Univariate discriminative power of the 8 raw kinematic vs 10 high-level SUSY features.",
        label="tab:susy_univariate_discriminability",
    )

    # Block C: Correlations, PCA, and linear vs nonlinear separability diagnostics
    sep_bundle = _build_correlations_pca_and_separability(
        ref_df,
        tables_dir,
        seed=seed,
        dry_run=dry_run,
    )
    table_03 = sep_bundle["separability_table"]
    _write_table_csv_and_tex(
        table_03,
        tables_dir / "table_03_separability_diagnostics.csv",
        tables_dir / "table_03_separability_diagnostics.tex",
        caption="Linear separability diagnostics (Fisher F1, Silhouette, 5-fold Logistic Regression and LDA).",
        label="tab:susy_separability_diagnostics",
    )

    # Block D: Heavy tails and angular scaling diagnostics
    table_04, scaling_plot_cache = _build_scaling_diagnostics(ref_df, seed=seed)
    _write_table_csv_and_tex(
        table_04,
        tables_dir / "table_04_scaling_diagnostics.csv",
        tables_dir / "table_04_scaling_diagnostics.tex",
        caption="Heavy-tail and angular encoding coverage diagnostics across scaling schemes (8 raw kinematic features).",
        label="tab:susy_scaling_diagnostics",
    )

    # Block E: Reproducible disjoint datasets and KS/Wasserstein validation
    table_05, manifest = _export_and_validate_datasets(
        split_frames,
        split_indices,
        input_path=source_path,
        datasets_dir=datasets_dir,
        seed=seed,
        dry_run=dry_run,
    )
    _write_table_csv_and_tex(
        table_05,
        tables_dir / "table_05_subsample_validation.csv",
        tables_dir / "table_05_subsample_validation.tex",
        caption="Distributional fidelity of generated SUSY benchmark splits vs population reference (KS and 1D Wasserstein).",
        label="tab:susy_subsample_validation",
    )

    # Block F: 5 publication-quality figures (PDF + 300 DPI PNG)
    figures = {
        "fig01_kinematic_distributions": _plot_fig01_kinematic_distributions(ref_df, figures_dir, seed=seed),
        "fig02_univariate_discriminability": _plot_fig02_univariate_discriminability(table_02, figures_dir),
        "fig03_correlation_structure": _plot_fig03_correlation_structure(
            sep_bundle["pearson_low8"],
            sep_bundle["spearman_low8"],
            sep_bundle["corr_abs_diff_low8"],
            figures_dir,
        ),
        "fig04_pca_and_manifold_separability": _plot_fig04_pca_and_manifold_separability(
            ref_df,
            sep_bundle["pca_df"],
            figures_dir,
            seed=seed,
            dry_run=dry_run,
        ),
        "fig05_scaling_angular_diagnostics": _plot_fig05_scaling_angular_diagnostics(
            table_04,
            scaling_plot_cache,
            figures_dir,
        ),
    }

    low_univ = table_02[table_02["feature_group"] == "low_level_8"]
    high_univ = table_02[table_02["feature_group"] == "high_level_10"]
    cumvar = sep_bundle["pca_df"]["cumulative_explained_variance"].to_numpy()

    linear_thermometer: dict[str, float] = {}
    for row in table_03.to_dict(orient="records"):
        prefix = f"{row['model'].lower()}_{row['feature_set']}"
        linear_thermometer[f"{prefix}_accuracy"] = float(row["cv_accuracy_mean"])
        linear_thermometer[f"{prefix}_roc_auc"] = float(row["cv_roc_auc_mean"])

    summary: dict[str, Any] = {
        "experiment": "exp01-eda-susy",
        "seed": seed,
        "dry_run": dry_run,
        "input_file": manifest["source_file"],
        "population": {
            "total_rows": audit["total_rows"],
            "background_count": audit["background_count"],
            "background_pct": audit["background_pct"],
            "signal_count": audit["signal_count"],
            "signal_pct": audit["signal_pct"],
            "nan_total": audit["nan_total"],
            "inf_total": audit["inf_total"],
            "quantile_sample_size": int(len(ref_df)),
            "moments_method": "exact_streaming_pebay_full_population",
            "quantiles_method": (
                "exact_full_population"
                if len(ref_df) == audit["total_rows"]
                else f"stratified_reference_sample_{len(ref_df)}"
            ),
        },
        "univariate": {
            "mi_sample_size": mi_sample_size,
            "low_level_8_max_roc_auc": float(low_univ["roc_auc"].max()),
            "low_level_8_top_feature": str(low_univ.iloc[0]["feature"]),
            "high_level_10_max_roc_auc": float(high_univ["roc_auc"].max()),
            "high_level_10_top_feature": str(high_univ.iloc[0]["feature"]),
            "low_level_8_max_mutual_info": float(low_univ["mutual_info"].max()),
            "high_level_10_max_mutual_info": float(high_univ["mutual_info"].max()),
        },
        "pca_low8": {
            "explained_variance_ratio": [float(v) for v in sep_bundle["pca_df"]["explained_variance_ratio"]],
            "cumulative_explained_variance": [float(v) for v in cumvar],
            "cumvar_6pc": float(cumvar[5]),
            "cumvar_7pc": float(cumvar[6]),
        },
        "separability": {
            "sample_size": sep_bundle["separability_sample_size"],
            "silhouette_sample_size": sep_bundle["silhouette_sample_size"],
            "linear_thermometer": linear_thermometer,
            "fisher_f1_low8": sep_bundle["fisher_f1_low8"],
            "fisher_f1_all18": sep_bundle["fisher_f1_all18"],
        },
        "subsample_validation": {
            "min_ks_pvalue": float(table_05["ks_pvalue"].min()),
            "max_ks_stat": float(table_05["ks_stat"].max()),
            "max_wasserstein_1d": float(table_05["wasserstein_1d"].max()),
            "stratified_min_ks_pvalue": float(
                table_05.loc[table_05["balance_type"] == "stratified", "ks_pvalue"].min()
            ),
        },
        "datasets_manifest": "datasets/dataset_manifest.json",
        "figures": {key: {fmt: f"figures/{p.name}" for fmt, p in paths.items()} for key, paths in figures.items()},
    }

    (out_root / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    tables_dict = {
        "table_01_population_stats": table_01,
        "table_02_univariate_discriminability": table_02,
        "table_03_separability_diagnostics": table_03,
        "table_04_scaling_diagnostics": table_04,
        "table_05_subsample_validation": table_05,
    }

    wandb_result = None
    if enable_wandb:
        wandb_result = log_eda_to_wandb(
            output_dir=out_root,
            summary=summary,
            tables=tables_dict,
            figures=figures,
            wandb_project=wandb_project,
            wandb_group=wandb_group,
            wandb_job_type=wandb_job_type,
            wandb_entity=wandb_entity,
            dry_run=dry_run,
            wandb_module=wandb_module,
        )

    return {
        "output_dir": out_root,
        "summary": summary,
        "manifest": manifest,
        "tables": tables_dict,
        "figures": figures,
        "wandb": wandb_result,
    }
