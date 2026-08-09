# Logistic Regression From Scratch

Binary logistic regression implemented from first principles in NumPy — sigmoid, binary cross-entropy loss, and gradient descent compared against `sklearn.linear_model.LogisticRegression` on the same dataset.

## Dataset

**CDC Diabetes Health Indicators** (BRFSS 2015, balanced 50-50 split, 70,692 rows, 21 features)
Source: [UCI ML Repository](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators) / [Kaggle](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)

Target: `Diabetes_binary` (0 = no diabetes, 1 = prediabetes or diabetes)
Features: demographic, lifestyle, and self-reported health survey responses (HighBP, HighChol, BMI, Smoker, PhysActivity, GenHlth, Age, Income, etc. — see UCI data dictionary for full list)

## Gradient derivation

**Sigmoid (link function):**
$$p = \sigma(z) = \frac{1}{1 + e^{-z}}, \quad z = Xw$$

**Loss (binary cross-entropy, from Bernoulli negative log-likelihood):**
$$J = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i \ln(p_i) + (1-y_i)\ln(1-p_i)\right]$$

**Gradient (vectorized, full-batch):**
$$\nabla_w J = \frac{1}{n}X^T(\hat{y} - y)$$

## Numerical stability note

Large positive $z$ causes overflow in the raw form 

 $$e^z/(1+e^z)$$

the rewritten form $1/(1+e^{-z})$ protects that case, but very negative $z$ can still underflow $e^{-z}$ toward infinity. 

To prevent this, $z$ is clipped to a safe range (`np.clip(z, -500, 500)`) before computing the exponential. Additionally, epsilon clipping is applied to $p$ (`np.clip(p, 1e-15, 1 - 1e-15)`) before taking logs to avoid a `log(0)` calculation during the cross-entropy loss step.

## Results

| Metric | From-scratch | sklearn |
|---|---|---|
| Accuracy | 0.7397 | 0.7408 |
| F1 | 0.7455 | 0.7460 |
| Training time | ~8.6s | ~0.9s |

---
**Learning Rate Convergence Diagnostics:**
The custom implementation converges smoothly and rapidly for learning rates `0.01` and `0.1`. However, a learning rate of `0.5` causes the gradients to blow up, resulting in numerical instability and rapid divergence (prevented from crashing solely by our numerical clipping).

![Convergence Diagnostics](convergence.png)

## Features to add

- **Mini-batch Gradient Descent (SGD):** Full-batch gradient descent requires computing the gradient over all rows at every iteration, which is too slow and memory-intensive. Switching to mini-batches would speed up convergence significantly.

- **Class Weights:** Since the full dataset is highly imbalanced, introducing a `class_weight` parameter to penalize minority class misclassifications more heavily during the cross-entropy loss computation would be critical.

- **Early Stopping:** Adding a validation set check to stop training when validation loss plateaus to avoid unnecessary compute cycles.
