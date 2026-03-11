import numpy as np
import matplotlib.pyplot as plt

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([[0], [1], [1], [0]])

input_size = 2
hidden_size = 2
output_size = 1

w1 = np.random.randn(input_size, hidden_size)
b1 = np.zeros((1, hidden_size))

w2 = np.random.randn(hidden_size, output_size)
b2 = np.zeros((1, output_size))

lr = 0.01
epochs = 100000
plot_update_frequency = 100

plt.ion()
fig, ax = plt.subplots(figsize=(8, 6))

for epoch in range(epochs):
    z1 = np.dot(X, w1) + b1
    a1 = sigmoid(z1)

    z2 = np.dot(a1, w2) + b2
    y_pred = sigmoid(z2)

    error = y_pred - y

    delta2 = error * sigmoid_derivative(z2)
    dw2 = np.dot(a1.T, delta2)
    db2 = np.sum(delta2, axis=0, keepdims=True)

    delta1 = np.dot(delta2, w2.T) * sigmoid_derivative(z1)
    dw1 = np.dot(X.T, delta1)
    db1 = np.sum(delta1, axis=0, keepdims=True)

    w2 -= lr * dw2
    b2 -= lr * db2
    w1 -= lr * dw1
    b1 -= lr * db1

    if epoch % plot_update_frequency == 0 or epoch == epochs - 1:
        ax.cla()

        h = 0.02
        x_min, x_max = X[:, 0].min() - 10, X[:, 0].max() + 10
        y_min, y_max = X[:, 1].min() - 10, X[:, 1].max() + 10
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                             np.arange(y_min, y_max, h))

        grid_points = np.c_[xx.ravel(), yy.ravel()]
        z1_grid = np.dot(grid_points, w1) + b1
        a1_grid = sigmoid(z1_grid)
        z2_grid = np.dot(a1_grid, w2) + b2
        pred_grid = sigmoid(z2_grid)
        pred_grid = pred_grid.reshape(xx.shape)

        ax.contourf(xx, yy, pred_grid, levels=20, cmap='RdYlBu', alpha=0.6)
        
        ax.contour(xx, yy, pred_grid, levels=[0.5], colors='black', linewidths=2, linestyles='--')

        for i in range(len(X)):
            if y[i] == 0:
                ax.scatter(X[i, 0], X[i, 1], color='maroon', marker='o', s=150, edgecolors='black', linewidth=2, label='0' if i == 0 else "")
            else:
                ax.scatter(X[i, 0], X[i, 1], color='navy', marker='s', s=150, edgecolors='white', linewidth=2, label='1' if i == 1 else "")

        ax.set_xlabel('Girdi 1 (x1)')
        ax.set_ylabel('Girdi 2 (x2)')
        ax.set_title(f'XOR Eğitimi - Epoch: {epoch}')
        ax.legend(loc='upper right')
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)

        plt.draw()
        plt.pause(0.001)

print("Eğitim Tamamlandı.")
print("Gizli Katman Ağırlıkları (w1):")
print(w1)
print("Gizli Katman Biasları (b1):")
print(b1)
print("Çıkış Katmanı Ağırlıkları (w2):")
print(w2)
print("Çıkış Katmanı Biasları (b2):")
print(b2)

z1 = np.dot(X, w1) + b1
a1 = sigmoid(z1)
z2 = np.dot(a1, w2) + b2
final_predictions = sigmoid(z2)

print("\nEğitim Sonrası Tahminler (Ham):")
print(final_predictions)
print("\nEğitim Sonrası Tahminler (Yuvarlanmış):")
print(final_predictions.round())

plt.ioff()
plt.show()