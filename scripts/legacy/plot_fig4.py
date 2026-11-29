import wandb
import matplotlib.pyplot as plt
import pandas as pd

# Tu usuario de W&B
ENTITY = "isabeln-universidaddistrital"
TARGET_DATE = "2026-08-29" # Filtro estricto para las ejecuciones de hoy

print(f"Conectando a Weights & Biases y descargando datos del {TARGET_DATE}...")
api = wandb.Api()

# Buscar todos los proyectos relacionados con esta prueba
projects = [p.name for p in api.projects(ENTITY) if "GA-QSVM-exp1-digits" in p.name]

all_runs_data = []
for proj in projects:
    runs = api.runs(f"{ENTITY}/{proj}")
    for run in runs:
        run_date = run.created_at.split("T")[0]
        if run_date != TARGET_DATE:
            continue

        c = run.config
        d = c.get("depth", [25])[0] if isinstance(c.get("depth"), list) else c.get("depth", 25)
        nc = c.get("num_circuit", [16])[0] if isinstance(c.get("num_circuit"), list) else c.get("num_circuit", 16)
        ncx = c.get("num_cnot", 10)
        p = c.get("prob_mutate", [0.1])[0] if isinstance(c.get("prob_mutate"), list) else c.get("prob_mutate", 0.1)
        
        hist = run.history(keys=["generation", "best_fitness"])
        if not hist.empty:
            all_runs_data.append({
                "depth": d, "num_circuit": nc, "num_cnot": ncx, "prob_mutate": p, 
                "hist": hist
            })

print(f"Se procesaron {len(all_runs_data)} ejecuciones válidas. Generando gráfica...")

fig, axs = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
fig.subplots_adjust(hspace=0.15, wspace=0.1)

# Función mágica para replicar la línea plana hasta 200
def plot_padded(ax, hist_df, label):
    gens = hist_df["generation"].tolist()
    fits = hist_df["best_fitness"].tolist()
    if gens and gens[-1] < 200:
        gens.append(200)
        fits.append(fits[-1])
    ax.plot(gens, fits, label=label)

# Panel (a): Profundidad (d)
seen_d = set()
for run in all_runs_data:
    if run["num_circuit"] == 16 and run["num_cnot"] == 10 and run["prob_mutate"] == 0.1:
        if run["depth"] not in seen_d:
            plot_padded(axs[0, 0], run["hist"], label=f"d = {run['depth']}")
            seen_d.add(run["depth"])
axs[0, 0].set_ylabel("Best Fitness")
axs[0, 0].text(0.05, 0.05, "(a)", transform=axs[0, 0].transAxes, fontsize=12)
axs[0, 0].legend(loc="lower right")
axs[0, 0].grid(True, linestyle='--', alpha=0.5)

# Panel (b): Población (n_circuit)
seen_nc = set()
for run in all_runs_data:
    if run["depth"] == 25 and run["num_cnot"] == 10 and run["prob_mutate"] == 0.1:
        if run["num_circuit"] not in seen_nc:
            plot_padded(axs[0, 1], run["hist"], label=f"$n_{{circuit}}$ = {run['num_circuit']}")
            seen_nc.add(run["num_circuit"])
axs[0, 1].text(0.05, 0.05, "(b)", transform=axs[0, 1].transAxes, fontsize=12)
axs[0, 1].legend(loc="lower right")
axs[0, 1].grid(True, linestyle='--', alpha=0.5)

# Panel (c): Compuertas CX (n_cx)
seen_ncx = set()
for run in all_runs_data:
    if run["depth"] == 25 and run["num_circuit"] == 16 and run["prob_mutate"] == 0.1:
        if run["num_cnot"] not in seen_ncx:
            plot_padded(axs[1, 0], run["hist"], label=f"$n_{{cx}}$ = {run['num_cnot']}")
            seen_ncx.add(run["num_cnot"])
axs[1, 0].set_xlabel("Generation")
axs[1, 0].set_ylabel("Best Fitness")
axs[1, 0].text(0.05, 0.05, "(c)", transform=axs[1, 0].transAxes, fontsize=12)
axs[1, 0].legend(loc="lower right")
axs[1, 0].grid(True, linestyle='--', alpha=0.5)

# Panel (d): Probabilidad (p)
seen_p = set()
for run in all_runs_data:
    if run["depth"] == 25 and run["num_circuit"] == 16 and run["num_cnot"] == 10:
        if run["prob_mutate"] not in seen_p:
            plot_padded(axs[1, 1], run["hist"], label=f"p = {run['prob_mutate']}")
            seen_p.add(run["prob_mutate"])
axs[1, 1].set_xlabel("Generation")
axs[1, 1].text(0.05, 0.05, "(d)", transform=axs[1, 1].transAxes, fontsize=12)
axs[1, 1].legend(loc="lower right")
axs[1, 1].grid(True, linestyle='--', alpha=0.5)

for ax in axs.flat:
    ax.set_ylim(0.60, 0.82)
    ax.set_xlim(0, 200)

plt.savefig("figura_4_replicada.png", dpi=300, bbox_inches="tight")
print("¡Gráfica guardada exitosamente como 'figura_4_replicada.png'!")
