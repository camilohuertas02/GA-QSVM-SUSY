#!/bin/bash

echo "=== Iniciando Experimento 3 (Fase 1): Entrenando modelo base Digits (10 Qubits) ==="

KERNELS=("fqk" "pqk")

for k in "${KERNELS[@]}"; do
    echo "-> Evolucionando Dataset: digits | Kernel: $k | Qubits: 10"
    uv run python -m ga_qsvm.cli.train \
        --data digits \
        --kernel $k \
        --qubits 10 \
        --num-generation 200 \
        --training-size 100 \
        --test-size 100 \
        --depth 5 \
        --num-circuit 16 \
        --prob-mutate 0.1
done

echo "=== Entrenamiento base completado ==="
