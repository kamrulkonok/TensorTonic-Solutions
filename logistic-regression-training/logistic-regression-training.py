import numpy as np

def _sigmoid(z):
    """Numerically stable sigmoid implementation."""
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X, y, lr=0.1, steps=1000):
    """
    Train logistic regression via gradient descent.
    Return (w, b).
    """
    # Convert inputs
    X = np.asarray(X, dtype=float)   # shape (N, D)
    y = np.asarray(y, dtype=float)   # shape (N,)

    N, D = X.shape

    # Initialize parameters
    w = np.zeros(D, dtype=float)
    b = 0.0

    # Gradient descent loop
    for _ in range(steps):
        # Linear combination
        z = X @ w + b               # shape (N,)
        
        # Predictions
        p = _sigmoid(z)             # shape (N,)

        # Gradients
        error = p - y               # shape (N,)
        dw = (X.T @ error) / N      # shape (D,)
        db = np.mean(error)         # scalar

        # Update
        w -= lr * dw
        b -= lr * db

    return w, float(b)