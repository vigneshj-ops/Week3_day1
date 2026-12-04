import os
import numpy as np
import matplotlib.pyplot as plt

# 1. Softmax function
def softmax(logits):
    exp_values = np.exp(logits - np.max(logits))
    return exp_values / np.sum(exp_values)


logits = np.array([2.0, 1.0, 0.1])

result = softmax(logits)

print("Softmax:", result)
print("Softmax Sum:", np.sum(result))


# 2. Activation functions
x = np.linspace(-6, 6, 200)

relu = np.maximum(0, x)
sigmoid = 1 / (1 + np.exp(-x))
tanh = np.tanh(x)

plt.figure(figsize=(10, 6))

plt.plot(x, relu, label="ReLU")
plt.plot(x, sigmoid, label="Sigmoid")
plt.plot(x, tanh, label="Tanh")

plt.title("Activation Functions")
plt.xlabel("Input")
plt.ylabel("Output")

plt.legend()
plt.grid()
os.makedirs("outputs", exist_ok=True)
plt.savefig("outputs/activation_functions.png")
plt.show()


# 3. MSE loss
def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


# 4. Cross Entropy loss
def cross_entropy(y_true, y_prob):
    epsilon = 1e-7
    y_prob = np.clip(y_prob, epsilon, 1 - epsilon)

    loss = -np.mean(
        y_true * np.log(y_prob) +
        (1 - y_true) * np.log(1 - y_prob)
    )

    return loss


# 5. Test three predictions
y_true = np.array([1, 0, 1])
y_prob = np.array([0.9, 0.2, 0.8])

print("\nActual:", y_true)
print("Predicted:", y_prob)

print("MSE:", mse(y_true, y_prob))
print("Cross Entropy:", cross_entropy(y_true, y_prob))


# 6. Confident wrong vs uncertain
actual = np.array([1])

confident_wrong = np.array([0.01])
uncertain = np.array([0.40])

print("\nConfident Wrong Loss:",
      cross_entropy(actual, confident_wrong))

print("Uncertain Loss:",
      cross_entropy(actual, uncertain))


# 7. Activation and loss selection
print("\nActivation and Loss Selection")

print("House Price: Linear + MSE")
print("Spam Detection: Sigmoid + Binary Cross Entropy")
print("5-Class Image: Softmax + Categorical Cross Entropy")
