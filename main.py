import numpy as np
import pandas as pd

from src.linear_regression import LinearRegression


def main() -> None:
    df = pd.read_csv("data/salary_data.csv")

    X = df.iloc[:, :-1].values
    y = df.iloc[:, 1].values

    model = LinearRegression(iterations=1000, learning_rate=0.01)
    model.fit(X, y)

    y_pred = model.predict(X)

    print("Weights:", *np.round(model.weights, 2))
    print("Bias:", np.round(model.bias, 2))
    print("First 5 predictions:", np.round(y_pred[:5], 2))


if __name__ == "__main__":
    main()
