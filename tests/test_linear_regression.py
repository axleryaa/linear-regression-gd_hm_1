import numpy as np
import pytest

from src.linear_regression import LinearRegression


def test_fit_updates_weights():
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([2.0, 4.0, 6.0, 8.0])

    model = LinearRegression(learning_rate=0.1, iterations=1000)
    model.fit(X, y)

    assert model.weights is not None
    assert abs(model.weights[0] - 2.0) < 0.1
    assert abs(model.bias) < 0.1


def test_predict_raises_if_not_fitted():
    model = LinearRegression()

    with pytest.raises(ValueError):
        model.predict(np.array([[1.0]]))
