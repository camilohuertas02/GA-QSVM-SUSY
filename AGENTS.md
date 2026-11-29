# AGENTS.md — Reglas del Proyecto GA-QSVM (Investigación SUSY / NISQ)

## Contexto científico activo
- **Problema:** Clasificación binaria en física de altas energías usando el dataset **SUSY** (8 características cinemáticas crudas mapeadas directamente a 8 qubits, sin reducción de dimensionalidad por PCA).
- **Arquitectura:** GA-QSVM con optimización multiobjetivo (Frente de Pareto: maximizar `Accuracy` y minimizar profundidad del circuito).
- **Modelos de ruido NISQ objetivo:** (1) despolarización en compuertas entrelazadas, (2) relajación térmica (T1/T2) y (3) errores coherentes de rotación.
- **Baselines de comparación:** SVM clásico (RBF), QSVM estándar y ansätze cuánticos fijos.

## Reglas técnicas y de arquitectura
- **Gestor de entorno obligatorio:** Usa siempre `uv` (`uv run python ...`, `uv sync --dev`, `uv run pytest`). No instales paquetes en Python global ni en Conda.
- **Tracking:** Mantén la entidad de Weights & Biases en `WANDB_ENTITY="isabeln-universidaddistrital"`.
- **Límites de código:** Mantén la lógica de aplicación y orquestación en `ga_qsvm/` (`cli/`, `datasets/`, `runners/`, `search/`, `tracking/`, `experiments/`). Mantén los cambios en `qoop/` mínimos, explícitos y documentados.
- **Rutas portables:** Nunca quemes rutas absolutas de una máquina específica (ej. `/home/david/...` o `/home/laura/...`) en scripts o manifiestos; resuélvelas de forma relativa o dinámica.

## Flujo de trabajo en 2 máquinas (sin transferir carpetas por AnyDesk)
- **PC Debian local (desarrollo, pruebas y análisis):** desarrolla código, ejecuta pruebas (`uv run pytest -q`), descarga corridas desde W&B (`uv run python -m ga_qsvm.cli.fetch_run --run-path <entity>/<project>/<run_id> --output-dir results/downloaded`) y genera gráficas (`uv run python -m ga_qsvm.experiments.pareto_analysis --dir <ruta>`).
- **PC potente remota (ejecución pura):** sincroniza código y entorno con `git pull origin develop && uv sync`, lanza entrenamientos/benchmarks dentro de `tmux` configurando `WANDB_ENTITY="isabeln-universidaddistrital"`, `WANDB_PROJECT` y `WANDB_RUN_GROUP`. Las salidas locales quedan ordenadas bajo `results/` y los archivos clave (`best_circuit.qpy`, `metadata.json`, `funcs.json`, `pareto_history.json`, CSVs) se suben automáticamente como W&B Artifacts.

## Protocolo de cierre para sincronizar con Gemini Notebook
Al terminar cambios importantes o cuando el usuario pida el reporte de estado:
1. Ejecuta `./scripts/export_repo_status.sh`.
2. Entrega un resumen breve (máximo 10 líneas) de qué se modificó, qué pruebas pasaron y qué quedó pendiente, listo para copiar al Gemini Notebook.

## Language Directive (Permanent)
- All orders/prompts for `agy` and all repository code artifacts (Python modules, CLI, tests, Bash scripts, identifiers, docstrings, comments, logs, and figure labels generated in code) must be written strictly in **English**.
- The modular LaTeX manuscript under `paper/` remains in **Spanish**.
