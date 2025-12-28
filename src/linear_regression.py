from __future__ import annotations

import numpy as np


class LinearRegression:
    """
    Линейная регрессия, обучаемая градиентным спуском (Batch Gradient Descent).

    Модель:
        y_pred = X @ weights + bias

    Attributes:
        weights (np.ndarray): Вектор весов размера (n_features,).
        bias (float): Смещение (bias).
    """

    def __init__(self, learning_rate: float = 0.01, iterations: int = 1000) -> None:
        """
        Args:
            learning_rate: Скорость обучения.
            iterations: Количество итераций градиентного спуска.
        """
        self.learning_rate = float(learning_rate)
        self.iterations = int(iterations)

        self.weights: np.ndarray | None = None
        self.bias: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegression":
        """
        Обучает модель на данных X и y.

        Args:
            X: Матрица признаков формы (n_samples, n_features).
            y: Вектор целевых значений формы (n_samples,) или (n_samples, 1).

        Returns:
            self
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features, dtype=float)
        self.bias = 0.0

        for _ in range(self.iterations):
            y_pred = self.predict(X)
            self.update_weights(X, y, y_pred)

        return self

    def update_weights(self, X: np.ndarray, y: np.ndarray, y_pred: np.ndarray) -> None:
        """
        Обновляет веса и bias (один шаг градиентного спуска).

        Args:
            X: Матрица признаков формы (n_samples, n_features).
            y: Вектор целевых значений формы (n_samples,).
            y_pred: Предсказания формы (n_samples,).
        """
        n_samples = X.shape[0]

        # градиенты MSE
        dw = (2 / n_samples) * (X.T @ (y_pred - y))
        db = (2 / n_samples) * np.sum(y_pred - y)

        self.weights -= self.learning_rate * dw
        self.bias -= self.learning_rate * db

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Делает предсказания.

        Args:
            X: Матрица признаков формы (n_samples, n_features).

        Returns:
            Вектор предсказаний формы (n_samples,).
        """
        if self.weights is None:
            raise ValueError("Модель не обучена. Сначала вызовите fit().")

        X = np.asarray(X, dtype=float)
        return X @ self.weights + self.bias
