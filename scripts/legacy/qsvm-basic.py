import numpy as np
from sklearn.svm import SVC
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score

from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel

# 1. Generar un dataset clásico de juguete (2 clases, 2 características)
# Hacemos un dataset muy pequeño (40 muestras) porque simular 
# matrices de kernel cuántico es computacionalmente costoso.
X, y = make_blobs(n_samples=40, centers=2, n_features=2, random_state=42)

# Es fundamental escalar los datos clásicos, idealmente entre 0 y 2π, 
# para que funcionen correctamente como ángulos en la esfera de Bloch.
scaler = MinMaxScaler(feature_range=(0, 2 * np.pi))
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# 2. Definir el Mapa de Características (Quantum Feature Map)
# Usaremos 2 qubits porque tenemos 2 características (features).
# El ZZFeatureMap inyectará entrelazamiento para la codificación.
feature_map = ZZFeatureMap(feature_dimension=2, reps=1, entanglement='linear')

# 3. Construir el Kernel Cuántico
# Esta herramienta toma el feature map y se encarga de calcular el 
# producto interno (la fidelidad) entre cada par de puntos de datos.
qkernel = FidelityQuantumKernel(feature_map=feature_map)

print("Calculando matriz del Kernel Cuántico para entrenamiento...")
# Al llamar a .evaluate(), Qiskit simula internamente los circuitos 
# para construir la matriz NxN (donde N es el tamaño del dataset).
matrix_train = qkernel.evaluate(x_vec=X_train)

# 4. Entrenar el clasificador clásico usando el Kernel Cuántico
print("Entrenando el modelo SVC clásico...")
# Usamos el SVC de scikit-learn, pero le decimos que el kernel ya 
# está "precalculado" (nuestra matriz cuántica).
qsvm = SVC(kernel='precomputed')
qsvm.fit(matrix_train, y_train)

# 5. Evaluar el modelo
print("Calculando matriz del Kernel Cuántico para prueba...")
# Para predecir, debemos calcular la fidelidad entre los puntos 
# de prueba y los puntos de entrenamiento.
matrix_test = qkernel.evaluate(x_vec=X_test, y_vec=X_train)

y_pred = qsvm.predict(matrix_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Precisión del QSVM: {accuracy * 100}%")
