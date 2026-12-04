import numpy as np
np.random.seed(1)

W1 = np.random.randn(3, 4)
b1 = np.zeros(4)

W2 = np.random.randn(4, 1)
b2 = np.zeros(1)

def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def forward(x):

    # Hidden layer calculation
    z1 = x @ W1 + b1
    a1 = relu(z1)

    # Output layer calculation
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)

    return a1, a2

x = np.array([[0.5, -1.2, 3.0]])

hidden_values, output = forward(x)

print("W1 shape:", W1.shape)
print("b1 shape:", b1.shape)
print("W2 shape:", W2.shape)
print("b2 shape:", b2.shape)

print("\nInput shape:", x.shape)
print("Hidden layer shape:", hidden_values.shape)
print("Output shape:", output.shape)

print("\nHidden layer values:")
print(hidden_values)

print("\nOutput probability:")
print(output)
