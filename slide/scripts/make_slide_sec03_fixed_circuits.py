#!/usr/bin/env python3
"""Render ZFeatureMap (r=1) and EfficientSU2 (r=1, linear) for 8 qubits in Nguyen et al. (2026) Fig. 5 style."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from qiskit.circuit.library import EfficientSU2, ZFeatureMap
from qiskit.converters import circuit_to_dag

BG_CANVAS = "#FAFAFC"
WIRE_COLOR = "#111827"
TEXT_COLOR = "#111827"

# Paleta fiel a la Figura 5 de Nguyen et al. (2026)
GATE_COLORS = {
    "h": "#00A896",   # Turquesa
    "ry": "#0088FF",  # Azul vivo
    "rz": "#00B86B",  # Verde esmeralda
    "p": "#00B86B",   # Fase Z (equivalente a R_Z salvo fase global)
    "rx": "#F5C400",  # Amarillo dorado
    "cx": "#E87AA4",  # Rosa CNOT
}

GATE_LABELS = {
    "h": r"$\mathrm{H}$",
    "ry": r"$\mathrm{R_Y}$",
    "rz": r"$\mathrm{R_Z}$",
    "p": r"$\mathrm{R_Z}$",
    "rx": r"$\mathrm{R_X}$",
}


def extract_layers(qc) -> list[list[tuple[str, list[int]]]]:
    """Extract ordered DAG layers of (gate_name, qubit_indices) excluding barriers."""
    dag = circuit_to_dag(qc)
    layers: list[list[tuple[str, list[int]]]] = []
    for layer in dag.layers():
        ops: list[tuple[str, list[int]]] = []
        for node in layer["graph"].op_nodes():
            name = node.op.name.lower()
            if name == "barrier":
                continue
            q_idxs = [qc.find_bit(q).index for q in node.qargs]
            ops.append((name, q_idxs))
        if ops:
            layers.append(ops)
    return layers


def draw_circuit_block(
    ax: plt.Axes,
    layers: list[list[tuple[str, list[int]]]],
    n_qubits: int,
    y_bottom: float,
    dy: float,
    dx: float,
    x_start: float,
    title: str,
    panel_tag: str,
    x_wire_end_override: float | None = None,
) -> tuple[float, float]:
    """Draw one circuit block on an equal-aspect axes; return (x_wire_end, y_top)."""
    n_cols = len(layers)
    x_wire_start = x_start - 0.62
    x_wire_end = (
        x_wire_end_override
        if x_wire_end_override is not None
        else x_start + (n_cols - 1) * dx + 0.68
    )
    y_top = y_bottom + (n_qubits - 1) * dy

    # Etiqueta de panel (a) / (b) a la izquierda
    ax.text(
        x_wire_start - 1.15,
        0.5 * (y_bottom + y_top),
        panel_tag,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#3B1C5A",
    )

    # Título compacto encima del bloque
    ax.text(
        x_wire_start,
        y_top + 0.68,
        title,
        ha="left",
        va="bottom",
        fontsize=9.6,
        fontweight="bold",
        color="#1E1B2E",
    )

    # Cables horizontales negros y etiquetas q_0..q_7
    for q in range(n_qubits):
        y = y_top - q * dy
        ax.plot([x_wire_start, x_wire_end], [y, y], color=WIRE_COLOR, linewidth=1.05, zorder=1)
        ax.text(
            x_wire_start - 0.18,
            y,
            rf"$q_{{{q}}}$",
            ha="right",
            va="center",
            fontsize=9.2,
            color=TEXT_COLOR,
        )

    box_w = 0.80
    box_h = 0.64

    for col_idx, ops in enumerate(layers):
        x = x_start + col_idx * dx
        for name, q_idxs in ops:
            if name == "cx":
                c_idx, t_idx = q_idxs
                yc = y_top - c_idx * dy
                yt = y_top - t_idx * dy
                pink = GATE_COLORS["cx"]
                ax.plot([x, x], [yc, yt], color=pink, linewidth=1.65, zorder=2)
                ctrl = patches.Circle((x, yc), radius=0.115, facecolor=pink, edgecolor="none", zorder=4)
                ax.add_patch(ctrl)
                targ = patches.Circle((x, yt), radius=0.285, facecolor=pink, edgecolor="none", zorder=3)
                ax.add_patch(targ)
                plus_r = 0.165
                ax.plot([x - plus_r, x + plus_r], [yt, yt], color="white", linewidth=1.55, zorder=5)
                ax.plot([x, x], [yt - plus_r, yt + plus_r], color="white", linewidth=1.55, zorder=5)
            else:
                q_idx = q_idxs[0]
                y = y_top - q_idx * dy
                bg = GATE_COLORS.get(name, "#0088FF")
                lbl = GATE_LABELS.get(name, name.upper())
                rect = patches.Rectangle(
                    (x - box_w / 2, y - box_h / 2),
                    box_w,
                    box_h,
                    facecolor=bg,
                    edgecolor="none",
                    zorder=3,
                )
                ax.add_patch(rect)
                ax.text(
                    x,
                    y,
                    lbl,
                    ha="center",
                    va="center",
                    fontsize=7.9,
                    color="white",
                    fontweight="bold",
                    zorder=4,
                )

    return x_wire_end, y_top


def main() -> None:
    n_qubits = 8
    qc_z = ZFeatureMap(feature_dimension=n_qubits, reps=1).decompose()
    qc_su2 = EfficientSU2(num_qubits=n_qubits, reps=1, entanglement="linear").decompose()

    layers_z = extract_layers(qc_z)
    layers_su2 = extract_layers(qc_su2)

    dy = 0.84
    dx = 1.32
    x_start = 0.60
    x_end_common = x_start + (max(len(layers_z), len(layers_su2)) - 1) * dx + 0.68

    y_bot_su2 = 0.45
    y_top_su2 = y_bot_su2 + (n_qubits - 1) * dy
    y_bot_z = y_top_su2 + 1.85

    fig, ax = plt.subplots(figsize=(6.35, 5.45))
    fig.patch.set_facecolor(BG_CANVAS)
    ax.set_facecolor(BG_CANVAS)

    _, y_top_z = draw_circuit_block(
        ax,
        layers_z,
        n_qubits=n_qubits,
        y_bottom=y_bot_z,
        dy=dy,
        dx=dx,
        x_start=x_start,
        title=r"Mejor fijo PQK: ZFeatureMap ($r=1,\; d_{\mathrm{tr}}=3,\; n_{\mathrm{CX}}=0$)",
        panel_tag="(a)",
        x_wire_end_override=x_end_common,
    )

    draw_circuit_block(
        ax,
        layers_su2,
        n_qubits=n_qubits,
        y_bottom=y_bot_su2,
        dy=dy,
        dx=dx,
        x_start=x_start,
        title=r"Mejor fijo FQK: EfficientSU2 (linear, $r=1,\; d_{\mathrm{tr}}=11,\; n_{\mathrm{CX}}=7$)",
        panel_tag="(b)",
        x_wire_end_override=x_end_common,
    )

    ax.set_aspect("equal")
    ax.set_xlim(-1.65, x_end_common + 0.45)
    ax.set_ylim(-0.15, y_top_z + 1.40)
    ax.axis("off")

    out_pdf = Path("slide/figures/slide_fig07_fixed_circuits_comparison.pdf")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.05, facecolor=BG_CANVAS)
    plt.close(fig)
    print(f"[OK] Generada sin línea divisoria y con cables igualados: {out_pdf}")


if __name__ == "__main__":
    main()
