import qiskit

from qoop.evolution.environment import EEnvironment
from qoop.evolution.environment_synthesis import MetadataSynthesis
from qoop.evolution.selection import elitist_selection


def _parameterized_circuit(name="c", extra_depth=0):
    circuit = qiskit.QuantumCircuit(1, name=name)
    circuit.rx(qiskit.circuit.Parameter("theta"), 0)
    for _ in range(extra_depth):
        circuit.h(0)
    return circuit


def test_evolution_stops_after_50_generations_without_improvement():
    metadata = MetadataSynthesis(
        num_qubits=1,
        num_circuit=4,
        num_generation=60,
        depth=1,
    )

    def generator(_metadata):
        return _parameterized_circuit()

    def fitness(circuit):
        return 0.0, circuit.depth(), 0.0

    def selection(circuits, _fitnesss):
        return circuits

    def crossover(circuit1, circuit2):
        return circuit1.copy(), circuit2.copy()

    def mutate(circuit):
        return circuit

    def threshold(_fitness):
        return False

    env = EEnvironment(
        metadata=metadata,
        fitness_func=fitness,
        generator_func=generator,
        selection_func=selection,
        crossover_func=crossover,
        mutate_func=mutate,
        threshold_func=threshold,
    )

    env.evol(verbose=False, mode="serial", auto_save=False)

    assert env.metadata.current_generation == 51


def test_best_circuit_snapshot_is_not_mutated_by_next_generation():
    metadata = MetadataSynthesis(
        num_qubits=1,
        num_circuit=4,
        num_generation=1,
        depth=1,
    )

    def generator(_metadata):
        return _parameterized_circuit()

    def fitness(circuit):
        return 1.0, circuit.depth(), 0.0

    def selection(circuits, _fitnesss):
        return circuits

    def crossover(circuit1, circuit2):
        return circuit1.copy(), circuit2.copy()

    def mutate(circuit):
        circuit.rz(qiskit.circuit.Parameter(f"mutated_{len(circuit.parameters)}"), 0)
        return circuit

    def threshold(_fitness):
        return False

    env = EEnvironment(
        metadata=metadata,
        fitness_func=fitness,
        generator_func=generator,
        selection_func=selection,
        crossover_func=crossover,
        mutate_func=mutate,
        threshold_func=threshold,
    )

    env.evol(verbose=False, mode="serial", auto_save=False)

    assert env.best_circuit.num_parameters == 1
    assert env.best_circuits[0].num_parameters == 1


def test_opt_mode_0_vs_opt_mode_1_selection_behavior():
    specs = [
        ("A", 0.90, 10),  # Front 0: max accuracy, deep
        ("B", 0.85, 10),  # Dominated by A (lower accuracy, same depth)
        ("C", 0.80, 2),   # Front 0: lower accuracy, shallow (non-dominated)
        ("D", 0.50, 12),  # Dominated by A, B, C
    ]
    acc_by_name = {name: acc for name, acc, _ in specs}

    def run_single_generation(opt_mode):
        candidates = iter(
            _parameterized_circuit(name=name, extra_depth=depth - 1)
            for name, _, depth in specs
        )
        observed = {}

        def generator(_metadata):
            return next(candidates)

        def fitness(circuit):
            return acc_by_name[circuit.name], circuit.depth(), 0.0

        def recording_selection(circuits, fitness_values):
            observed["fitness_values"] = list(fitness_values)
            selected = elitist_selection(circuits, fitness_values)
            observed["selected_names"] = [c.name for c in selected]
            return selected

        def crossover(circuit1, circuit2):
            return circuit1.copy(), circuit2.copy()

        def mutate(circuit):
            return circuit

        def threshold(_fitness):
            return False

        metadata = MetadataSynthesis(
            num_qubits=1,
            num_circuit=4,
            num_generation=1,
            depth=12,
        )
        env = EEnvironment(
            metadata=metadata,
            fitness_func=fitness,
            generator_func=generator,
            selection_func=recording_selection,
            crossover_func=crossover,
            mutate_func=mutate,
            threshold_func=threshold,
            opt_mode=opt_mode,
        )
        env.evol(verbose=False, mode="serial", auto_save=False)
        return env, observed

    env_mode_0, obs_mode_0 = run_single_generation(opt_mode=0)
    env_mode_1, obs_mode_1 = run_single_generation(opt_mode=1)

    # opt_mode=0: single-objective accuracy maximization picks A (0.90) and B (0.85)
    assert obs_mode_0["fitness_values"] == [0.90, 0.85, 0.80, 0.50]
    assert obs_mode_0["selected_names"] == ["A", "B"]

    # opt_mode=1: Pareto front (max accuracy, min depth) picks non-dominated A (0.90, 10) and C (0.80, 2)
    assert obs_mode_1["fitness_values"] == [(0.90, 10), (0.85, 10), (0.80, 2), (0.50, 12)]
    assert obs_mode_1["selected_names"] == ["A", "C"]

    assert env_mode_0.best_fitness == 0.90
    assert env_mode_1.best_fitness == 0.90
    assert env_mode_1.pareto_history == [[(0.90, 10), (0.85, 10), (0.80, 2), (0.50, 12)]]
