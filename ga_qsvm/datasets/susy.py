from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pandas as pd

SUSY_TARGET_COLUMN = "signal"

SUSY_LOW_LEVEL_FEATURES: tuple[str, ...] = (
    "lepton_1_pT",
    "lepton_1_eta",
    "lepton_1_phi",
    "lepton_2_pT",
    "lepton_2_eta",
    "lepton_2_phi",
    "missing_energy_magnitude",
    "missing_energy_phi",
)

SUSY_HIGH_LEVEL_FEATURES: tuple[str, ...] = (
    "MET_rel",
    "axial_MET",
    "M_R",
    "M_TR_2",
    "R",
    "MT2",
    "S_R",
    "M_Delta_R",
    "dPhi_r_b",
    "cos_theta_r1",
)

SUSY_ALL_FEATURES: tuple[str, ...] = SUSY_LOW_LEVEL_FEATURES + SUSY_HIGH_LEVEL_FEATURES
SUSY_COLUMNS: tuple[str, ...] = (SUSY_TARGET_COLUMN,) + SUSY_ALL_FEATURES

SUSY_FEATURE_GROUPS: dict[str, str] = {
    **{feature: "low_level_8" for feature in SUSY_LOW_LEVEL_FEATURES},
    **{feature: "high_level_10" for feature in SUSY_HIGH_LEVEL_FEATURES},
}

SUSY_FEATURE_LABELS: dict[str, str] = {
    "lepton_1_pT": r"Lepton 1 $p_T$",
    "lepton_1_eta": r"Lepton 1 $\eta$",
    "lepton_1_phi": r"Lepton 1 $\phi$",
    "lepton_2_pT": r"Lepton 2 $p_T$",
    "lepton_2_eta": r"Lepton 2 $\eta$",
    "lepton_2_phi": r"Lepton 2 $\phi$",
    "missing_energy_magnitude": r"$E_T^{\mathrm{miss}}$",
    "missing_energy_phi": r"$\phi^{\mathrm{miss}}$",
    "MET_rel": r"$\mathrm{MET}_{\mathrm{rel}}$",
    "axial_MET": r"Axial MET",
    "M_R": r"$M_R$",
    "M_TR_2": r"$M_{T}^{R2}$",
    "R": r"$R$",
    "MT2": r"$M_{T2}$",
    "S_R": r"$S_R$",
    "M_Delta_R": r"$M_{\Delta}^{R}$",
    "dPhi_r_b": r"$\Delta\phi(r, b)$",
    "cos_theta_r1": r"$\cos\theta_{R+1}$",
}

SUSY_SHORT_LABELS: dict[str, str] = {
    "lepton_1_pT": r"$p_{T,1}$",
    "lepton_1_eta": r"$\eta_1$",
    "lepton_1_phi": r"$\phi_1$",
    "lepton_2_pT": r"$p_{T,2}$",
    "lepton_2_eta": r"$\eta_2$",
    "lepton_2_phi": r"$\phi_2$",
    "missing_energy_magnitude": r"$E_T^{\mathrm{miss}}$",
    "missing_energy_phi": r"$\phi^{\mathrm{miss}}$",
}


def compute_file_sha256(path: str | Path, block_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file using bounded memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(block_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def iter_susy_chunks(
    path: str | Path,
    *,
    chunk_size: int = 250_000,
    max_rows: int | None = None,
    usecols: Sequence[str] | None = None,
    feature_dtype: type = np.float64,
) -> Iterator[pd.DataFrame]:
    """Stream chunks of the headerless Baldi et al. (2014) SUSY CSV/CSV.GZ file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"SUSY dataset file not found: {file_path}")

    read_kwargs: dict = {
        "header": None,
        "names": list(SUSY_COLUMNS),
        "chunksize": chunk_size,
        "nrows": max_rows,
    }
    if usecols is not None:
        read_kwargs["usecols"] = list(usecols)

    reader = pd.read_csv(file_path, **read_kwargs)
    for chunk in reader:
        if SUSY_TARGET_COLUMN in chunk.columns:
            # Keep NaN/Inf detection accurate before integer cast if clean
            target_series = chunk[SUSY_TARGET_COLUMN]
            if not target_series.isna().any() and np.isfinite(target_series.to_numpy(dtype=np.float64)).all():
                chunk[SUSY_TARGET_COLUMN] = target_series.round().astype(np.int8)
        for col in chunk.columns:
            if col != SUSY_TARGET_COLUMN:
                chunk[col] = chunk[col].astype(feature_dtype, copy=False)
        yield chunk


def load_susy_dataframe(
    path: str | Path,
    *,
    max_rows: int | None = None,
    usecols: Sequence[str] | None = None,
    feature_dtype: type = np.float64,
) -> pd.DataFrame:
    """Load the SUSY file (or a prefix of it) into a single DataFrame with canonical names."""
    chunks = list(
        iter_susy_chunks(
            path,
            chunk_size=max_rows if max_rows is not None and max_rows > 0 else 250_000,
            max_rows=max_rows,
            usecols=usecols,
            feature_dtype=feature_dtype,
        )
    )
    if not chunks:
        cols = list(usecols) if usecols is not None else list(SUSY_COLUMNS)
        return pd.DataFrame(columns=cols)
    return pd.concat(chunks, ignore_index=True)
