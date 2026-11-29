import wandb
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms import QSVC as QiskitQSVC

# Para el kernel proyectado
from squlearn import Executor
from squlearn.encoding_circuit import QiskitEncodingCircuit
from squlearn.kernel import ProjectedQuantumKernel, QSVC as ProjectedQSVC

# Importar el cargador de datasets de tu repositorio
from ga_qsvm.datasets import get_dataset_loader

# Configuración del experimento
DATASETS = ["digits", "wine", "cancer"]
QUBITS_RANGE = [3, 4, 5, 6, 7]
TRAIN_SIZE = 100
TEST_SIZE = 100
ENTITY = "isabeln-universidaddistrital" # Ajusta a tu usuario si es distinto

def evaluate_baselines():
    for dataset_name in DATASETS:
        loader = get_dataset_loader(dataset_name)
        
        for n_qubits in QUBITS_RANGE:
            print(f"\n--- Evaluando {dataset_name.upper()} con {n_qubits} qubits ---")
            
            # 1. Cargar y preparar los datos (con PCA interno del framework a n_qubits)
            x_train, x_test, y_train, y_test = loader(
                training_size=TRAIN_SIZE, test_size=TEST_SIZE, n_features=n_qubits
            )
            
            # 2. Configurar el Ansatz estándar (ZZFeatureMap)
            zz_feature_map = ZZFeatureMap(feature_dimension=n_qubits, reps=2, entanglement="linear")
            
            # ==========================================
            # BASELINE 1: SVM Clásico (RBF)
            # ==========================================
            print("Entrenando Classical SVM (RBF)...")
            clf_rbf = SVC(kernel="rbf")
            clf_rbf.fit(x_train, y_train)
            acc_rbf = accuracy_score(y_test, clf_rbf.predict(x_test))
            
            wandb.init(project="GA-QSVM-baselines", entity=ENTITY, name=f"{dataset_name}-RBF-N{n_qubits}", reinit=True,
                       config={"dataset": dataset_name, "model": "RBF", "qubits": n_qubits})
            wandb.log({"accuracy": acc_rbf})
            wandb.finish()

            # ==========================================
            # BASELINE 2: QSVM Estándar (FQK + ZZ)
            # ==========================================
            print("Entrenando QSVM FQK (ZZFeatureMap)...")
            fqk = FidelityQuantumKernel(feature_map=zz_feature_map)
            clf_fqk = QiskitQSVC(quantum_kernel=fqk)
            clf_fqk.fit(x_train, y_train)
            acc_fqk = accuracy_score(y_test, clf_fqk.predict(x_test))
            
            wandb.init(project="GA-QSVM-baselines", entity=ENTITY, name=f"{dataset_name}-FQK-ZZ-N{n_qubits}", reinit=True,
                       config={"dataset": dataset_name, "model": "FQK-ZZ", "qubits": n_qubits})
            wandb.log({"accuracy": acc_fqk})
            wandb.finish()

            # ==========================================
            # BASELINE 3: QSVM Estándar (PQK + ZZ)
            # ==========================================
            print("Entrenando QSVM PQK (ZZFeatureMap)...")
            enc_circ = QiskitEncodingCircuit(zz_feature_map, mode="features")
            pqk = ProjectedQuantumKernel(
                encoding_circuit=enc_circ,
                executor=Executor(),
                initial_parameters=np.random.rand(enc_circ.num_parameters)
            )
            clf_pqk = ProjectedQSVC(quantum_kernel=pqk)
            clf_pqk.fit(x_train, y_train)
            acc_pqk = accuracy_score(y_test, clf_pqk.predict(x_test))
            
            wandb.init(project="GA-QSVM-baselines", entity=ENTITY, name=f"{dataset_name}-PQK-ZZ-N{n_qubits}", reinit=True,
                       config={"dataset": dataset_name, "model": "PQK-ZZ", "qubits": n_qubits})
            wandb.log({"accuracy": acc_pqk})
            wandb.finish()

if __name__ == "__main__":
    evaluate_baselines()
