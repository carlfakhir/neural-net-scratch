"""
Neural network built from scratch using only NumPy.
Trains on MNIST to ~97% accuracy.

Usage:
    python neural_net.py

Requirements:
    pip install numpy
    pip install scikit-learn   # for MNIST data loader
"""

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer


# ── Activations ──────────────────────────────────────────────

def relu(z):
    return np.maximum(0, z)

def relu_grad(z):
    return (z > 0).astype(float)

def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ── Loss ─────────────────────────────────────────────────────

def cross_entropy(y_pred, y_true):
    eps = 1e-9
    return -np.mean(np.sum(y_true * np.log(y_pred + eps), axis=1))


# ── Network ──────────────────────────────────────────────────

class NeuralNetwork:
    """
    Feedforward neural network with configurable hidden layers.
    Uses ReLU activations and softmax output.

    Parameters
    ----------
    layer_sizes : list[int]
        Sizes of each layer including input and output.
        Example: [784, 128, 64, 10]
    lr : float
        Learning rate.
    """

    def __init__(self, layer_sizes: list[int], lr: float = 0.01):
        self.lr = lr
        self.weights = []
        self.biases  = []
        for i in range(len(layer_sizes) - 1):
            fan_in = layer_sizes[i]
            fan_out = layer_sizes[i + 1]
            # He initialization for ReLU layers
            std = np.sqrt(2.0 / fan_in)
            self.weights.append(np.random.randn(fan_in, fan_out) * std)
            self.biases.append(np.zeros((1, fan_out)))

    def forward(self, X):
        """Run forward pass, caching activations for backprop."""
        self.cache = {'A': [X]}
        self.cache['Z'] = []
        A = X
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            Z = A @ W + b
            self.cache['Z'].append(Z)
            A = softmax(Z) if i == len(self.weights) - 1 else relu(Z)
            self.cache['A'].append(A)
        return A

    def backward(self, y_true):
        """Compute gradients via backpropagation."""
        m = y_true.shape[0]
        dA = self.cache['A'][-1] - y_true   # softmax + cross-entropy gradient

        grads_W, grads_b = [], []
        for i in reversed(range(len(self.weights))):
            A_prev = self.cache['A'][i]
            Z      = self.cache['Z'][i]
            dZ = dA if i == len(self.weights) - 1 else dA * relu_grad(Z)
            grads_W.insert(0, A_prev.T @ dZ / m)
            grads_b.insert(0, dZ.mean(axis=0, keepdims=True))
            dA = dZ @ self.weights[i].T

        # SGD update
        for i in range(len(self.weights)):
            self.weights[i] -= self.lr * grads_W[i]
            self.biases[i]  -= self.lr * grads_b[i]

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)

    def accuracy(self, X, y):
        return (self.predict(X) == y).mean()

    def fit(self, X, y_onehot, X_val, y_val, epochs=20, batch_size=64):
        y_labels = np.argmax(y_onehot, axis=1)
        n = X.shape[0]
        for epoch in range(1, epochs + 1):
            idx = np.random.permutation(n)
            X, y_onehot = X[idx], y_onehot[idx]
            losses = []
            for start in range(0, n, batch_size):
                Xb = X[start:start + batch_size]
                yb = y_onehot[start:start + batch_size]
                out = self.forward(Xb)
                losses.append(cross_entropy(out, yb))
                self.backward(yb)
            val_acc = self.accuracy(X_val, y_val)
            print(f"Epoch {epoch:2d}/{epochs}  loss={np.mean(losses):.4f}  val_acc={val_acc:.4f}")


# ── Main ─────────────────────────────────────────────────────

if __name__ == '__main__':
    print("Loading MNIST...")
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
    X = mnist.data.astype(np.float32) / 255.0
    y = mnist.target.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

    lb = LabelBinarizer()
    y_train_oh = lb.fit_transform(y_train).astype(np.float32)

    print("Training neural network [784 → 256 → 128 → 10]...")
    nn = NeuralNetwork(layer_sizes=[784, 256, 128, 10], lr=0.05)
    nn.fit(X_train, y_train_oh, X_test, y_test, epochs=25, batch_size=128)

    final_acc = nn.accuracy(X_test, y_test)
    print(f"\nTest accuracy: {final_acc * 100:.2f}%")
