#!/bin/bash

DATASETS=("digits" "wine" "cancer")
KERNELS=("fqk" "pqk")

echo "=== Fase 1: Entrenando Baselines (RBF, FQK-ZZ, PQK-ZZ) ==="
uv run python run_baselines.py

echo "=== Fase 2: Entrenando GA-QSVM (Kernels Evolucionados) ==="
for d in "${DATASETS[@]}"; do
    for k in "${KERNELS[@]}"; do
        echo "-> Evolucionando Dataset: $d | Kernel: $k"
        # Usamos los hiperparámetros base del paper para este experimento
        uv run python -m ga_qsvm.cli.train \
            --data $d \
            --kernel $k \
            --qubits 3 4 5 6 7 \
            --num-generation 200 \
            --training-size 100 \
            --test-size 100 \
            --depth 5 \
            --num-circuit 16 \
            --prob-mutate 0.1 
    done
done

echo "=== ¡Experimento 2 completado con éxito! ==="
