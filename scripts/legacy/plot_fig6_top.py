import wandb
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

ENTITY = "isabeln-universidaddistrital"
TARGET_DATE = "2026-09-01" # Ajustado a la fecha actual

print("Conectando a W&B para descargar datos del Experimento 2...")
api = wandb.Api()

# 1. Extraer datos de los Baselines
baselines_data = []
try:
    for run in api.runs(f"{ENTITY}/GA-QSVM-baselines"):
        if run.created_at.split("T")[0] != TARGET_DATE:
            continue
        c = run.config
        acc = run.summary.get("accuracy", 0)
        baselines_data.append({
            "dataset": c.get("dataset"),
            "model": c.get("model"),
            "qubits": c.get("qubits"),
            "accuracy": acc * 100 # Convertir a porcentaje como en el paper
        })
except Exception as e:
    print(f"Aviso: No se encontraron baselines o hubo un error: {e}")

# 2. Extraer datos de los GA-QSVM evolucionados
ga_data = []
projects = [p.name for p in api.projects(ENTITY) if "GA-QSVM-exp2" in p.name]
for proj in projects:
    for run in api.runs(f"{ENTITY}/{proj}"):
        if run.created_at.split("T")[0] != TARGET_DATE:
            continue
        c = run.config
        # La máxima aptitud alcanzada equivale a la precisión en el conjunto de prueba
        hist = run.history(keys=["best_fitness"])
        if not hist.empty:
            max_acc = hist["best_fitness"].max() * 100
            
            # Extraer dataset y kernel del nombre del proyecto (ej: GA-QSVM-exp2-digits-fqk...)
            parts = proj.split("-")
            dataset = parts[3]
            kernel = parts[4].upper()
            qubits = c.get("qubits", [3])[0] if isinstance(c.get("qubits"), list) else c.get("qubits", 3)
            
            ga_data.append({
                "dataset": dataset,
                "model": f"GA-{kernel}",
                "qubits": qubits,
                "accuracy": max_acc
            })

# Consolidar todo en un DataFrame
df_base = pd.DataFrame(baselines_data)
df_ga = pd.DataFrame(ga_data)
df = pd.concat([df_base, df_ga], ignore_index=True)

# 3. Graficar los 3 paneles (Digits, Wine, Breast Cancer)
datasets = ["digits", "wine", "cancer"]
fig, axs = plt.subplots(1, 3, figsize=(15, 5), sharey=False)
fig.subplots_adjust(wspace=0.25)

model_styles = {
    "GA-FQK": {"marker": "o", "color": "royalblue", "linestyle": "-."},
    "GA-PQK": {"marker": "D", "color": "darkorange", "linestyle": "-."},
    "FQK-ZZ": {"marker": "^", "color": "mediumseagreen", "linestyle": ":", "label": "FQK"},
    "PQK-ZZ": {"marker": "v", "color": "crimson", "linestyle": ":", "label": "PQK"},
    "RBF": {"marker": "s", "color": "mediumpurple", "linestyle": ":", "label": "RBF"}
}

for i, ds in enumerate(datasets):
    ax = axs[i]
    df_ds = df[df["dataset"] == ds]
    
    if df_ds.empty:
        continue
        
    for model, style in model_styles.items():
        df_model = df_ds[df_ds["model"] == model].sort_values("qubits")
        if not df_model.empty:
            label = style.get("label", model)
            ax.plot(df_model["qubits"], df_model["accuracy"], 
                    marker=style["marker"], color=style["color"], 
                    linestyle=style["linestyle"], markersize=8, label=label, alpha=0.8)
            
    ax.set_xlabel("Number of Qubits")
    ax.set_xticks([3, 4, 5, 6, 7])
    ax.grid(True, linestyle='--', alpha=0.3)
    
    # Ajustes estéticos similares al paper
    if i == 0:
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("(a) Digits", y=-0.2)
        ax.set_ylim(45, 100)
    elif i == 1:
        ax.set_title("(b) Wine", y=-0.2)
        ax.legend(loc="lower right")
    elif i == 2:
        ax.set_title("(c) Breast Cancer", y=-0.2)

plt.savefig("figura_6_top_replicada.png", dpi=300, bbox_inches="tight")
print("¡Gráfica guardada como 'figura_6_top_replicada.png'!")
