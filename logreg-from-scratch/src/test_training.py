import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath('src'))
from preprocessing import load_and_preprocess_data
from logistic_regression import LogisticRegressionFromScratch

print("Loading data...")
X_train, X_test, y_train, y_test = load_and_preprocess_data('data/cdc_diabetes_health_indicators.csv')

lrs = [0.001, 0.01, 0.1, 0.5, 1.0, 5.0]
plt.figure(figsize=(10, 6))

for lr in lrs:
    print(f"Training with lr={lr}...")
    model = LogisticRegressionFromScratch(learning_rate=lr, n_iterations=500)
    model.fit(X_train, y_train)
    plt.plot(range(500), model.loss_history, label=f'lr={lr}')
    print(f"Final loss (lr={lr}): {model.loss_history[-1]:.4f}")

plt.legend()
plt.title("Convergence Diagnostics")
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.savefig("convergence.png")
print("Plot saved to convergence.png")
