#!/bin/bash


echo "=== Iniciando parte 1 ==="
uv run python -m ga_qsvm.cli.train --data digits --qubits 5 --num-generation 200 --training-size 100 --test-size 100 --num-circuit 16 --prob-mutate 0.1 --num-cnot 10 --depth 5 10 15 20 25

echo "=== Iniciando parte 2 ==="
uv run python -m ga_qsvm.cli.train --data digits --qubits 5 --num-generation 200 --training-size 100 --test-size 100 --depth 25 --prob-mutate 0.1 --num-cnot 10 --num-circuit 4 8 16 20

echo "=== Iniciando parte 3 ==="
for c in 5 10 15 20 25; do 
    echo " -> Evauliando n_cx = $c"
    uv run python -m ga_qsvm.cli.train --data digits --qubits 5 --num-generation 200 --training-size 100 --test-size 100 --depth 25 --num-circuit 16 --prob-mutate 0.1 --num-cnot $c; 
done

echo "=== Iniciando parte 4 ==="
uv run python -m ga_qsvm.cli.train --data digits --qubits 5 --num-generation 200 --training-size 100 --test-size 100 --depth 25 --num-circuit 16 --num-cnot 10 --prob-mutate 0.001 0.01 0.1 0.3 0.5

echo "=== Todas las partes han finalizado ==="

echo "=== Generando figura 4  ==="
uv run python plot_fig4.py

