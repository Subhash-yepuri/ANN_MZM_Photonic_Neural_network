from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import pandas as pd
import os
from sklearn.model_selection import train_test_split

column_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']
data = pd.read_csv('D:\subhash\iris.data', names = column_names)

X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
y = encoder.fit_transform(y.reshape(-1, 1))

# Parameters to set
k_bit = 2
Vpi = 3.6

# parameters to set for model
input_size = X.shape[1]
hidden1_size = 2
hidden2_size = 10
output_size = y.shape[1]
epochs = 500
learning_rate = 0.001


V = np.linspace(0, Vpi, 2**k_bit)

#input LUT Creation
inputs = []
V_list = []

# Calculate inputs for each V1
for v in V:
    input_value = np.cos(np.pi * v /(2*Vpi))**2
    inputs.append(input_value)
    V_list.append(v)

# Create lookup table
Lut_table_input = np.column_stack((V_list, inputs))


# weight LUT Creation
V1 = np.linspace(0, Vpi, 2**k_bit)
V2 = Vpi - V1
# Initialize lists for weights and corresponding voltages
weights = []
V1_list = []
V2_list = []

# Calculate weights for each combination of V2 and V3
for v1 in V1:
    for v2 in V2:
        weight = np.cos(np.pi * v1 / (2*Vpi))**2 - np.cos(np.pi * v2 / (2*Vpi))**2
        weights.append(weight)
        V1_list.append(v1)
        V2_list.append(v2)

Lut_table_w = np.column_stack((V1_list, V2_list, weights))


class NeuralNetwork:
    def __init__(self, input_size, hidden1_size, hidden2_size, output_size):
        self.input_size = input_size
        self.hidden1_size = hidden1_size
        self.hidden2_size = hidden2_size
        self.output_size = output_size

        # Initialize weights
        self.weights_input_hidden1 = np.random.randn(self.input_size, self.hidden1_size)
        self.weights_hidden1_hidden2 = np.random.randn(self.hidden1_size, self.hidden2_size)
        self.weights_hidden2_output = np.random.randn(self.hidden2_size, self.output_size)

        # Latent weights for backward pass
        self.latent_weights_input_hidden1 = self.weights_input_hidden1.copy()
        self.latent_weights_hidden1_hidden2 = self.weights_hidden1_hidden2.copy()
        self.latent_weights_hidden2_output = self.weights_hidden2_output.copy()

        # Initialize biases
        self.bias_hidden1 = np.zeros((1, self.hidden1_size))
        self.bias_hidden2 = np.zeros((1, self.hidden2_size))
        self.bias_output = np.zeros((1, self.output_size))

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def sigmoid_derivative(self, x):
        return x * (1 - x)

    def quantize_activation_lut(self, x, lut_table_input):
        """Vectorized nearest neighbor to LUT."""
        diffs = np.abs(x.reshape(-1, 1) - lut_table_input[:, 1].reshape(1, -1))
        closest_idx = np.argmin(diffs, axis=1)
        return lut_table_input[closest_idx, 1].reshape(x.shape)

    def map_to_LUT(self, matrix, lut_weights):
        """Vectorized weight quantization."""
        diffs = np.abs(matrix.reshape(-1, 1) - lut_weights[:, 2].reshape(1, -1))
        closest_idx = np.argmin(diffs, axis=1)
        return lut_weights[closest_idx, 2].reshape(matrix.shape)

    def feedforward(self, X):
        self.hidden1_activation = np.dot(X, self.weights_input_hidden1) + self.bias_hidden1
        self.hidden1_output = self.sigmoid(self.hidden1_activation)
        self.hidden1_output = self.quantize_activation_lut(self.hidden1_output, Lut_table_input)

        self.hidden2_activation = np.dot(self.hidden1_output, self.weights_hidden1_hidden2) + self.bias_hidden2
        self.hidden2_output = self.sigmoid(self.hidden2_activation)
        self.hidden2_output = self.quantize_activation_lut(self.hidden2_output, Lut_table_input)

        self.output_activation = np.dot(self.hidden2_output, self.weights_hidden2_output) + self.bias_output
        self.predicted_output = self.sigmoid(self.output_activation)
        #self.predicted_output = self.quantize_activation(self.predicted_output)

        return self.predicted_output

    def backward(self, X, y, learning_rate):
        output_error = (self.predicted_output - y)
        output_delta = output_error * self.sigmoid_derivative(self.predicted_output)

        hidden2_error = np.dot(output_delta, self.latent_weights_hidden2_output.T)
        hidden2_delta = hidden2_error * self.sigmoid_derivative(self.hidden2_output)

        hidden1_error = np.dot(hidden2_delta, self.latent_weights_hidden1_hidden2.T)
        hidden1_delta = hidden1_error * self.sigmoid_derivative(self.hidden1_output)

        # Update weights
        self.latent_weights_hidden2_output -= np.dot(self.hidden2_output.T, output_delta) * learning_rate
        self.bias_output -= np.sum(output_delta, axis=0, keepdims=True) * learning_rate
        self.latent_weights_hidden1_hidden2 -= np.dot(self.hidden1_output.T, hidden2_delta) * learning_rate
        self.bias_hidden2 -= np.sum(hidden2_delta, axis=0, keepdims=True) * learning_rate
        self.latent_weights_input_hidden1 -= np.dot(X.T, hidden1_delta) * learning_rate
        self.bias_hidden1 -= np.sum(hidden1_delta, axis=0, keepdims=True) * learning_rate

        # Clip & map weights
        self.latent_weights_hidden2_output = np.clip(self.latent_weights_hidden2_output, -1, 1)
        self.latent_weights_hidden1_hidden2 = np.clip(self.latent_weights_hidden1_hidden2, -1, 1)
        self.latent_weights_input_hidden1 = np.clip(self.latent_weights_input_hidden1, -1, 1)

        self.weights_hidden2_output = self.map_to_LUT(self.latent_weights_hidden2_output, Lut_table_w)
        self.weights_hidden1_hidden2 = self.map_to_LUT(self.latent_weights_hidden1_hidden2, Lut_table_w)
        self.weights_input_hidden1 = self.map_to_LUT(self.latent_weights_input_hidden1, Lut_table_w)

    def train(self, X_train, y_train, X_test, y_test, epochs, learning_rate):
        train_losses, test_losses, train_acc, test_acc = [], [], [], []
        for epoch in range(epochs):
            self.feedforward(X_train)
            self.backward(X_train, y_train, learning_rate)

            train_loss = np.mean(np.square(y_train - self.predicted_output))
            train_accuracy = self.accuracy(X_train, y_train)
            train_losses.append(train_loss)
            train_acc.append(train_accuracy)

            self.feedforward(X_test)
            test_loss = np.mean(np.square(y_test - self.predicted_output))
            test_accuracy = self.accuracy(X_test, y_test)
            test_losses.append(test_loss)
            test_acc.append(test_accuracy)

            if ((epoch+1) % 50 == 0):
                print(f"Epoch {epoch+1} | Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}, "
                      f"Train Acc: {train_accuracy:.4f}, Test Acc: {test_accuracy:.4f}")

        return train_losses, test_losses, train_acc, test_acc

    def predict(self, X):
        return self.feedforward(X)

    def accuracy(self, X, y):
        predictions = self.predict(X)
        correct_predictions = np.sum(np.argmax(predictions, axis=1) == np.argmax(y, axis=1))
        return correct_predictions / y.shape[0]


def fast_map_to_LUT(matrix, lut_column):
    data_flat = matrix.reshape(-1, 1)
    diffs = np.abs(data_flat - lut_column.reshape(1, -1))
    closest_indices = np.argmin(diffs, axis=1)
    mapped = lut_column[closest_indices]
    return mapped.reshape(matrix.shape)



X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

X_train = np.array([[fast_map_to_LUT(val, Lut_table_input[:, 1]) for val in row] for row in X_train])
X_test = np.array([[fast_map_to_LUT(val, Lut_table_input[:, 1]) for val in row] for row in X_test])

nn = NeuralNetwork(input_size, hidden1_size, hidden2_size, output_size)


train_losses, test_losses, train_acc, test_acc = nn.train(
    X_train, y_train, X_test, y_test, epochs, learning_rate
    )


hidden1_weights = nn.weights_input_hidden1
hidden1_hidden2_weights = nn.weights_hidden1_hidden2
hidden2_output_weights = nn.weights_hidden2_output
print("Hidden Layer 1 Weights:\n", hidden1_weights.shape)
print("Hidden Layer 1 to Hidden Layer 2 Weights:\n", hidden1_hidden2_weights.shape) 
print("Hidden Layer 2 to Output Weights:\n", hidden2_output_weights.shape)

np.savez(
    "ann_weights_biases.npz",
    hidden1=nn.weights_input_hidden1,
    hidden2=nn.weights_hidden1_hidden2,
    output=nn.weights_hidden2_output,
    bias1=nn.bias_hidden1,
    bias2=nn.bias_hidden2,
    bias_output=nn.bias_output,
    lut_weights=Lut_table_w,
    lut_input = Lut_table_input
)


# Plotting Loss and Accuracy
# plt.figure(figsize=(12, 5))
# plt.subplot(1, 2, 1)
# plt.plot(train_losses, label='Train Loss')
# plt.plot(test_losses, label='Test Loss')
# plt.xlabel('Epochs')
# plt.ylabel('Loss')
# plt.title('Loss over Epochs')
# plt.legend()

# plt.subplot(1, 2, 2)
# plt.plot(train_acc, label='Train Accuracy')
# plt.plot(test_acc, label='Test Accuracy')
# plt.xlabel('Epochs')
# plt.ylabel('Accuracy')
# plt.title('Accuracy over Epochs')
# plt.legend()

# plt.tight_layout()
# plt.show()