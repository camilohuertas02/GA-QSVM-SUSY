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

## Protocolo de cierre para sincronizar con Gemini Notebook
Al terminar cambios importantes o cuando el usuario pida el reporte de estado:
1. Ejecuta `./scripts/export_repo_status.sh`.
2. Entrega un resumen breve (máximo 10 líneas) de qué se modificó, qué pruebas pasaron y qué quedó pendiente, listo para copiar al Gemini Notebook.
