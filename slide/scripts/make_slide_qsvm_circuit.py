#!/usr/bin/env python3
"""Render our Experiment 3 fixed QSVM ansatz (EfficientSU2, linear, r=1, 8 qubits) cleanly for Backup."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from qiskit.circuit import Parameter
from qiskit.circuit.library import EfficientSU2
from qiskit.converters import circuit_to_dag

SUSY_LABELS = ["pT1", "η1", "φ1", "pT2", "η2", "φ2", "ET", "φM"]
SUSY_QUBIT_MATH = [
    r"$q_0\;(p_{T,1})$",
    r"$q_1\;(\eta_1)$",
    r"$q_2\;(\phi_1)$",
    r"$q_3\;(p_{T,2})$",
    r"$q_4\;(\eta_2)$",
    r"$q_5\;(\phi_2)$",
    r"$q_6\;(E_T^{\mathrm{miss}})$",
    r"$q_7\;(\phi_{\mathrm{MET}})$",
]


def build_exp03_efficientsu2():
    """Build EfficientSU2(8, reps=1, linear, insert_barriers=True) with Exp 3 cyclic binding."""
    obs_params = [Parameter(lbl) for lbl in SUSY_LABELS]
    ansatz = EfficientSU2(num_qubits=8, reps=1, entanglement="linear", insert_barriers=True)
    bound = ansatz.assign_parameters([obs_params[i % 8] for i in range(ansatz.num_parameters)])
    return bound.decompose()


def draw_with_matplotlib_dag(qc, out_pdf: Path) -> None:
    dag = circuit_to_dag(qc)
    raw_layers = [list(layer["graph"].op_nodes()) for layer in dag.layers()]
    n_qubits = qc.num_qubits

    # Calcular posiciones X diferenciando barreras (espacio angosto) y compuertas (cajas anchas)
    x_positions: list[float] = []
    barrier_xs: list[float] = []
    cur_x = 0.75
    for nodes in raw_layers:
        is_barrier = all(node.op.name.lower() == "barrier" for node in nodes)
        if is_barrier:
            x_positions.append(cur_x - 0.15)
            barrier_xs.append(cur_x - 0.15)
            cur_x += 0.65
        else:
            x_positions.append(cur_x)
            cur_x += 1.48

    x_end = cur_x - 0.35

    fig, ax = plt.subplots(figsize=(10.2, 4.9))
    fig.patch.set_facecolor("#FAFAFC")
    ax.set_facecolor("#FAFAFC")

    # Cables horizontales y etiquetas físicas
    for q in range(n_qubits):
        y = n_qubits - 1 - q
        ax.plot([-0.15, x_end], [y, y], color="#64748B", linewidth=1.15, zorder=1)
        ax.text(
            -0.30, y, SUSY_QUBIT_MATH[q],
            ha="right", va="center", fontsize=9.2, color="#1E1B2E", fontweight="bold",
        )

    # Líneas divisorias sutiles donde Qiskit coloca barreras
    for bx in barrier_xs:
        ax.plot([bx, bx], [-0.48, n_qubits - 0.52], color="#94A3B8", linestyle="--", linewidth=1.0, zorder=1)

    # Paleta fresca y legible (azul acero, turquesa y coral)
    gate_colors = {
        "ry": ("#0284C7", "#FFFFFF"),
        "rz": ("#0D9488", "#FFFFFF"),
        "cx": ("#EA580C", "#FFFFFF"),
    }

    for x, nodes in zip(x_positions, raw_layers):
        for node in nodes:
            name = node.op.name.lower()
            if name == "barrier":
                continue
            q_idxs = [qc.find_bit(q).index for q in node.qargs]

            if name == "cx":
                c_idx, t_idx = q_idxs
                yc = n_qubits - 1 - c_idx
                yt = n_qubits - 1 - t_idx
                color = gate_colors["cx"][0]
                ax.plot([x, x], [yc, yt], color=color, linewidth=2.0, zorder=2)
                ax.scatter([x], [yc], s=48, color=color, zorder=4)
                circ = patches.Circle((x, yt), radius=0.23, facecolor="#FAFAFC", edgecolor=color, linewidth=2.0, zorder=3)
                ax.add_patch(circ)
                ax.plot([x - 0.14, x + 0.14], [yt, yt], color=color, linewidth=1.8, zorder=4)
                ax.plot([x, x], [yt - 0.14, yt + 0.14], color=color, linewidth=1.8, zorder=4)
            else:
                q_idx = q_idxs[0]
                y = n_qubits - 1 - q_idx
                bg, fg = gate_colors.get(name, ("#0284C7", "#FFFFFF"))
                w, h = 1.24, 0.58
                box = patches.FancyBboxPatch(
                    (x - w / 2, y - h / 2), w, h,
                    boxstyle="round,pad=0.03,rounding_size=0.09",
                    facecolor=bg, edgecolor="#0F172A", linewidth=0.55, zorder=3,
                )
                ax.add_patch(box)
                param_str = str(node.op.params[0]) if node.op.params else ""
                label = f"{name.upper()}({param_str})" if param_str else name.upper()
                ax.text(x, y, label, ha="center", va="center", fontsize=7.6, color=fg, fontweight="bold", zorder=4)

    # Títulos de etapa alineados exactamente con las barreras
    if len(barrier_xs) >= 2:
        x_s1 = 0.5 * (0.0 + barrier_xs[0])
        x_s2 = 0.5 * (barrier_xs[0] + barrier_xs[1])
        x_s3 = 0.5 * (barrier_xs[1] + x_end)
        ax.text(x_s1, n_qubits - 0.18, "1. Codificación inicial", ha="center", va="bottom", fontsize=9.2, color="#0369A1", fontweight="bold")
        ax.text(x_s2, n_qubits - 0.18, "2. Entrelazamiento lineal (7 CX)", ha="center", va="bottom", fontsize=9.2, color="#C2410C", fontweight="bold")
        ax.text(x_s3, n_qubits - 0.18, "3. Capa final", ha="center", va="bottom", fontsize=9.2, color="#0F766E", fontweight="bold")

    ax.set_title(
        "EfficientSU2 (linear, r=1) — Circuito real de 8 qubits en SUSY ($d_{\\mathrm{tr}}=11,\\; n_{\\mathrm{CX}}=7$)",
        fontsize=11.0, fontweight="bold", color="#1E1B2E", pad=16,
    )
    ax.set_xlim(-2.35, x_end + 0.25)
    ax.set_ylim(-0.65, n_qubits + 0.35)
    ax.axis("off")

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[OK] Circuito real actualizado: {out_pdf}")


def main() -> None:
    qc = build_exp03_efficientsu2()
    draw_with_matplotlib_dag(qc, Path("slide/figures/circuito_cuantico.pdf"))


if __name__ == "__main__":
    main()
