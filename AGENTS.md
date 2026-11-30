# AGENTS.md — Reglas Permanentes del Proyecto GA-QSVM-SUSY

## 1. Contexto científico activo
- **Problema:** Clasificación binaria en física de altas energías sobre el dataset **SUSY** (8 características cinemáticas crudas mapeadas directamente a 8 qubits, sin PCA).
- **Contribución central:** GA-QSVM con optimización multiobjetivo (**Frente de Pareto**: maximizar desempeño y minimizar profundidad del circuito), comparado explícitamente frente al enfoque mono-objetivo (`opt_mode=0` vs. `opt_mode=1`).
- **Modelos de ruido NISQ objetivo:** (1) despolarización en compuertas entrelazadas, (2) relajación térmica ($T_1/T_2$) y (3) errores coherentes de rotación.
- **Baselines:** SVM clásico (Linear, Poly, RBF, Sigmoid), QSVM estándar y *ansätze* cuánticos fijos.

## 2. Repositorio, ramas y versionamiento
- **Repositorio privado independiente:** `camilohuertas02/GA-QSVM-SUSY` (ya NO es un fork público).
- **Flujo de ramas:** `develop` es la rama de integración; cada experimento se desarrolla en su propia rama creada desde `develop` (ej. `exp2-svm`, `exp3-qsvm`, etc.) y se fusiona a `develop` al cerrar el hito.
- **Carpeta `paper/`:** SÍ se versiona y sube al repositorio privado (manuscrito modular en español en `paper/sections/`). Mantener ignorados en `.gitignore` los temporales de LaTeX (`paper/*.aux`, `*.log`, `*.out`, `*.toc`, `paper/main.pdf`), `results/` y los archivos crudos pesados (`data/susy/SUSY.csv.gz`, `data/susy/susy.zip`).
- **Flujo en 2 máquinas (sin SSH entre ellas):**
  - PC Debian local: desarrollo con `agy`, pruebas `uv run pytest`, validación `DRY_RUN=1`, descarga de W&B Artifacts (`ga_qsvm.cli.fetch_run`), gráficas y redacción del manuscrito.
  - PC potente (AnyDesk, sin editar código): ejecución pesada en `tmux` y subida automática de métricas y Artifacts a W&B.

## 3. Regla obligatoria de portabilidad (CERO rutas absolutas)
- Usa **EXCLUSIVAMENTE rutas relativas a la raíz del repositorio** en código Python, scripts Bash, manifiestos, CSV y JSON de resumen.
- **NUNCA** quemes ni serialices rutas absolutas de una máquina específica (`/home/...`, `Path.resolve()` guardado en JSON/CSV/manifiestos). Todo nuevo experimento debe incluir un test automático que verifique ausencia de rutas absolutas en sus salidas.

## 4. Arquitectura, protección de `qoop/` y pruebas
- **Gestor de entorno obligatorio:** Usa estrictamente `uv` (`uv run python ...`, `uv sync`, `uv run pytest`). No instales paquetes fuera del entorno gestionado por `uv`.
- **Frontera estricta con `qoop/`:** **NO modifiques `qoop/`** salvo autorización explícita del usuario; si se autoriza un cambio puntual, debe ser mínimo, aislado y cubierto por tests. Toda lógica nueva de experimentos y orquestación vive en `ga_qsvm/` (`experiments/`, `runners/`, `cli/`, `datasets/`, `tracking/`).
- **Estabilidad de pruebas:** **NO rompas pruebas existentes.** Antes de entregar cualquier cambio, ejecuta `uv run pytest -q` y confirma 0 fallos. Todo módulo o experimento nuevo debe incluir pruebas unitarias y un *smoke test* en modo `--dry-run`.
- **Estándar de CLIs y scripts:**
  - Los CLIs en `ga_qsvm/cli/` deben ser delgados, exponer `build_parser()` y `main(argv=None) -> int`, y **nunca** ejecutar `parse_args()` al importarse.
  - Los scripts en `scripts/` deben ser ejecutables (`chmod +x`), usar rutas relativas y soportar `DRY_RUN=1` para validación rápida local.

## 5. Paralelismo seguro y configuración de hardware (cuando sea aplicable)
- **Separación estricta:** El **protocolo científico** (semillas, splits, rejillas, CV, métricas) permanece **fijo por defecto** para garantizar reproducibilidad exacta entre máquinas. Únicamente la **capa de hardware** (`--n-jobs` / `N_JOBS` / `GA_QSVM_MAX_WORKERS`, presupuesto de caché/RAM, rutas relativas de entrada/salida) es configurable en tiempo de ejecución.
- **Cuándo APLICAR paralelismo multiproceso:** en tareas CPU independientes y seguras en memoria (validación cruzada, *grid search*, barridos multi-semilla, evaluación paralela de poblaciones del GA):
  - Usar resolución segura de trabajadores (`auto` o entero positivo con recorte automático al máximo seguro, reservando margen para SO/AnyDesk: `>=64` CPUs reserva 8 y en `auto` prioriza ~núcleos físicos; `16..63` reserva 4; `8..15` reserva 2; `<8` reserva 1) e imprimir en consola `CPUs detectados | Solicitados | Efectivos`.
  - **Anti-oversubscription:** cuando `n_jobs_effective > 1`, fijar `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` y `NUMEXPR_NUM_THREADS=1` antes de lanzar *workers*.
  - Calcular cachés/memoria por proceso de forma dinámica y portable (sin fallar si falta `psutil`).
- **Cuándo NO aplicar paralelismo multiproceso (mantener secuencial o delegado):**
  - Al medir tiempos limpios de referencia (`fit_time_s`, `predict_time_s`) en modelos finales donde la contención de caché distorsione la medición.
  - En simulaciones cuánticas donde el backend ya paraleliza internamente por hilos (ej. Qiskit Aer multihilo) o donde multiplicar procesos de vectores de estado / matrices de densidad implique riesgo de agotar RAM (OOM).
  - En ejecuciones contra hardware cuántico real (IBM QPU) o tareas puramente secuenciales/ligeras donde paralelizar añade complejidad o rompe el determinismo.
- Siempre registrar en el JSON resumen y en W&B la ficha de hardware usada (`cpu_count`, `n_jobs_requested`, `n_jobs_effective`, `ram_gb`).

## 6. Rigor experimental, cero data leakage y entregables
- **Cero data leakage:** Todos los escaladores, transformadores y selección de variables deben vivir dentro de `sklearn.pipeline.Pipeline`, ajustados exclusivamente sobre el conjunto de entrenamiento de cada *fold* o *split*.
- **Splits sellados e integridad:** `susy_test_holdout_10k_stratified.csv` queda **SELLADO** solo para evaluación final. Resolver datasets localmente primero (`results/exp01_eda_susy/datasets`) y descargar automáticamente desde W&B Artifact `isabeln-universidaddistrital/GA-QSVM-SUSY/susy-benchmark-datasets:latest` como respaldo, validando siempre los hashes SHA-256 contra `dataset_manifest.json`.
- **Tracking W&B oficial:** Entity `isabeln-universidaddistrital`, Project único `GA-QSVM-SUSY`, `group` por experimento (`exp01-eda-susy`, `exp02-classical-svm`, etc.), convención `<exp>__<subgrupo>__<detalle>__seed<S>`, siempre tolerante a `WANDB_MODE=disabled` / `offline`.
- **Estándar de publicación:** Figuras en PDF vectorial + PNG 300 DPI siguiendo `docs/PLOTTING_STYLE.md`, tablas en CSV + LaTeX `booktabs` listas para `\input{}` y subida de resultados como W&B Artifact.

## 7. Protocolo de cierre para sincronizar con Gemini Notebook
Al terminar cambios importantes o cuando el usuario pida el reporte de estado:
1. NO hagas `git commit` salvo que el usuario lo pida explícitamente.
2. Ejecuta `./scripts/export_repo_status.sh`.
3. Entrega únicamente un resumen conciso (máximo 10 líneas) con: rama activa, archivos creados/modificados, resultado de `uv run pytest -q`, resultado de `DRY_RUN=1` (si aplica) y pendientes.

## Language Directive (Permanent)
- All orders/prompts for `agy` and all repository code artifacts (Python modules, CLI, tests, Bash scripts, identifiers, docstrings, comments, logs, and figure labels generated in code) must be written strictly in **English**.
- The modular LaTeX manuscript under `paper/` remains in **Spanish**.
