
# ================================================================
# QUANTUM COMPUTING PRACTICAL
# IRIS FLOWER CLASSIFICATION USING QISKIT
# VARIATIONAL QUANTUM CLASSIFIER (VQC)
# ================================================================


# ------------------------------------------------
# STEP 1: INSTALL REQUIRED LIBRARIES
# ------------------------------------------------

!pip -q install qiskit qiskit-aer scikit-learn matplotlib scipy pandas


# ------------------------------------------------
# STEP 2: IMPORT REQUIRED LIBRARIES
# ------------------------------------------------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import MinMaxScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from qiskit import QuantumCircuit, transpile

from qiskit.quantum_info import (
    Statevector,
    SparsePauliOp
)

from qiskit.visualization import plot_histogram

from qiskit_aer import AerSimulator

from scipy.optimize import minimize


print("All libraries imported successfully!")


# ------------------------------------------------
# STEP 3: LOAD THE IRIS DATASET
# ------------------------------------------------

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = iris.target

print("\nFirst five rows of the dataset:")

print(df.head())

print("\nOriginal dataset shape:", df.shape)


# ------------------------------------------------
# STEP 4: SELECT TWO FLOWER SPECIES AND TWO FEATURES
# ------------------------------------------------

# Select Iris Setosa and Iris Versicolor

df_binary = df[df["species"] < 2].copy()

# Select Petal Length and Petal Width

X = df_binary.iloc[:, [2, 3]].values

# Select target labels

y = df_binary["species"].values

print("\nSelected dataset shape:", X.shape)

print("Target shape:", y.shape)


# ------------------------------------------------
# STEP 5: SPLIT DATA INTO TRAINING AND TESTING SETS
# ------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))

print("Testing samples:", len(X_test))


# ------------------------------------------------
# STEP 6: NORMALIZE THE DATA
# ------------------------------------------------

scaler = MinMaxScaler(
    feature_range=(0, np.pi)
)

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

print("\nNormalized training data:")

print(X_train_scaled[:5])


# ------------------------------------------------
# STEP 7: CREATE ANGLE ENCODING FUNCTION
# ------------------------------------------------

def angle_encoding(data):

    # Create a two-qubit quantum circuit

    qc = QuantumCircuit(2)

    # Encode first feature into qubit 0

    qc.ry(float(data[0]), 0)

    # Encode second feature into qubit 1

    qc.ry(float(data[1]), 1)

    # Apply CNOT gate for entanglement

    qc.cx(0, 1)

    return qc


# ------------------------------------------------
# STEP 8: ENCODE A SAMPLE INTO QUANTUM STATES
# ------------------------------------------------

sample = X_train_scaled[0]

encoded_circuit = angle_encoding(sample)

print("\nEncoded quantum circuit:")

# TEXT-BASED DRAWING: DOES NOT REQUIRE PYLATEXENC

print(encoded_circuit.draw(output="text"))


# ------------------------------------------------
# STEP 9: SIMULATE QUANTUM ENCODING USING QISKIT AER
# ------------------------------------------------

# Create quantum simulator

simulator = AerSimulator()

# Copy the encoded circuit

measured_circuit = encoded_circuit.copy()

# Add measurement operations

measured_circuit.measure_all()

# Compile circuit for simulation

compiled_circuit = transpile(
    measured_circuit,
    simulator
)

# Execute circuit with 1024 shots

job = simulator.run(
    compiled_circuit,
    shots=1024
)

# Retrieve simulation results

result = job.result()

# Obtain measurement counts

counts = result.get_counts()

print("\nQuantum measurement results:")

print(counts)

# Plot measurement histogram

plot_histogram(counts)

plt.title("Quantum Measurement Results")

plt.show()


# ------------------------------------------------
# STEP 10: CREATE VARIATIONAL QUANTUM CIRCUIT
# ------------------------------------------------

def create_vqc_circuit(data, weights):

    # Create two-qubit circuit

    qc = QuantumCircuit(2)

    # FEATURE ENCODING

    qc.ry(float(data[0]), 0)

    qc.ry(float(data[1]), 1)

    # ENTANGLEMENT

    qc.cx(0, 1)

    # TRAINABLE ROTATION GATES

    qc.ry(float(weights[0]), 0)

    qc.ry(float(weights[1]), 1)

    # ADDITIONAL ENTANGLEMENT

    qc.cx(0, 1)

    return qc


# ------------------------------------------------
# STEP 11: DEFINE PAULI-Z OBSERVABLE
# ------------------------------------------------

# Measure Pauli-Z on qubit 0.
# Qiskit uses the rightmost character
# for qubit 0 in a two-qubit Pauli string.

observable = SparsePauliOp.from_list([
    ("IZ", 1.0)
])


# ------------------------------------------------
# STEP 12: CALCULATE QUANTUM EXPECTATION VALUE
# ------------------------------------------------

def quantum_output(data, weights):

    # Create quantum circuit

    qc = create_vqc_circuit(
        data,
        weights
    )

    # Simulate quantum state

    state = Statevector.from_instruction(qc)

    # Calculate expectation value

    expectation = state.expectation_value(
        observable
    )

    return float(np.real(expectation))


# ------------------------------------------------
# STEP 13: TEST QUANTUM CLASSIFIER
# ------------------------------------------------

initial_weights = np.array([0.5, 0.5])

test_sample = X_train_scaled[0]

output = quantum_output(
    test_sample,
    initial_weights
)

print("\nInitial quantum output:", output)


# ------------------------------------------------
# STEP 14: CONVERT CLASS LABELS
# ------------------------------------------------

# Iris Setosa (0) = +1
# Iris Versicolor (1) = -1

y_train_target = np.where(
    y_train == 0,
    1.0,
    -1.0
)

y_test_target = np.where(
    y_test == 0,
    1.0,
    -1.0
)

print("\nConverted target labels:")

print(y_train_target[:10])


# ------------------------------------------------
# STEP 15: DEFINE LOSS FUNCTION
# ------------------------------------------------

def loss_function(weights):

    errors = []

    # Iterate through training samples

    for i in range(len(X_train_scaled)):

        # Obtain quantum output

        prediction = quantum_output(
            X_train_scaled[i],
            weights
        )

        # Calculate squared error

        error = (
            prediction - y_train_target[i]
        ) ** 2

        errors.append(error)

    # Return mean squared error

    return np.mean(errors)


# ------------------------------------------------
# STEP 16: INITIALIZE TRAINABLE PARAMETERS
# ------------------------------------------------

np.random.seed(42)

initial_weights = np.random.uniform(
    0,
    2 * np.pi,
    size=2
)

print("\nInitial weights:")

print(initial_weights)

initial_loss = loss_function(
    initial_weights
)

print("\nInitial loss:", initial_loss)


# ------------------------------------------------
# STEP 17: TRAIN THE VQC USING COBYLA
# ------------------------------------------------

loss_history = []

# Record loss during optimization

def record_loss(weights):

    current_loss = loss_function(weights)

    loss_history.append(current_loss)


# Optimize the quantum circuit parameters

optimization_result = minimize(
    loss_function,
    initial_weights,
    method="COBYLA",
    callback=record_loss,
    options={
        "maxiter": 100,
        "rhobeg": 0.5
    }
)

# Obtain optimized weights

trained_weights = optimization_result.x

# Calculate final loss

final_loss = loss_function(
    trained_weights
)

print("\n========== TRAINING RESULTS ==========")

print("Training completed!")

print("Optimized weights:")

print(trained_weights)

print("Initial loss:", initial_loss)

print("Final loss:", final_loss)

print("Optimization successful:")

print(optimization_result.success)

print("Optimizer message:")

print(optimization_result.message)


# ------------------------------------------------
# STEP 18: VISUALIZE TRAINING LOSS
# ------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    loss_history,
    marker="o",
    markersize=3
)

plt.xlabel("Optimization Iteration")

plt.ylabel("Mean Squared Error")

plt.title("VQC Training Loss")

plt.grid(True)

plt.show()


# ------------------------------------------------
# STEP 19: CREATE PREDICTION FUNCTION
# ------------------------------------------------

def predict(data, weights):

    # Obtain quantum output

    output = quantum_output(
        data,
        weights
    )

    # Convert output into class label

    if output >= 0:

        return 0

    else:

        return 1


# ------------------------------------------------
# STEP 20: PREDICT TESTING SAMPLES
# ------------------------------------------------

y_pred = []

for sample in X_test_scaled:

    prediction = predict(
        sample,
        trained_weights
    )

    y_pred.append(prediction)

y_pred = np.array(y_pred)

print("\nActual labels:")

print(y_test)

print("\nPredicted labels:")

print(y_pred)


# ------------------------------------------------
# STEP 21: CALCULATE EVALUATION METRICS
# ------------------------------------------------

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

print("\n========== MODEL EVALUATION ==========")

print("Accuracy:", accuracy * 100, "%")

print("Precision:", precision)

print("Recall:", recall)

print("F1 Score:", f1)


# ------------------------------------------------
# STEP 22: GENERATE CLASSIFICATION REPORT
# ------------------------------------------------

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "Iris Setosa",
            "Iris Versicolor"
        ],
        zero_division=0
    )
)


# ------------------------------------------------
# STEP 23: GENERATE CONFUSION MATRIX
# ------------------------------------------------

cm = confusion_matrix(
    y_test,
    y_pred
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Iris Setosa",
        "Iris Versicolor"
    ]
)

display.plot(cmap="Blues")

plt.title("VQC Confusion Matrix")

plt.show()


# ------------------------------------------------
# STEP 24: ACTUAL VS PREDICTED GRAPH
# ------------------------------------------------

plt.figure(figsize=(10, 5))

plt.plot(
    range(len(y_test)),
    y_test,
    "o-",
    label="Actual Labels"
)

plt.plot(
    range(len(y_pred)),
    y_pred,
    "x--",
    label="Predicted Labels"
)

plt.xlabel("Testing Sample")

plt.ylabel("Flower Class")

plt.title("Actual vs Predicted Flower Classification")

plt.yticks(
    [0, 1],
    [
        "Iris Setosa",
        "Iris Versicolor"
    ]
)

plt.legend()

plt.grid(True)

plt.show()


# ------------------------------------------------
# STEP 25: FINAL PRACTICAL SUMMARY
# ------------------------------------------------

print("\n========================================")

print("       FINAL PRACTICAL SUMMARY")

print("========================================")

print("Dataset: Iris Flower Dataset")

print("Classification: Binary Classification")

print("Features: Petal Length and Petal Width")

print("Number of Qubits: 2")

print("Encoding: Angle Encoding")

print("Algorithm: Variational Quantum Classifier")

print("Optimizer: COBYLA")

print("Training Samples:", len(X_train))

print("Testing Samples:", len(X_test))

print("Initial Loss:", initial_loss)

print("Final Loss:", final_loss)

print("Accuracy:", accuracy * 100, "%")

print("Precision:", precision)

print("Recall:", recall)

print("F1 Score:", f1)

print("========================================")

print("PRACTICAL EXECUTION COMPLETED!")
