import matplotlib.pyplot as plt
import numpy as np

def plot_feature_importance(model, feature_names):
    importance = model.feature_importances_
    idx = np.argsort(importance)[::-1]
    plt.figure(figsize=(10, 6))
    plt.barh(np.array(feature_names)[idx], importance[idx])
    plt.title("Важность признаков")
    plt.tight_layout()
    plt.show()

def plot_predictions(model, X, y):
    pred = model.predict(X)
    plt.figure(figsize=(7, 7))
    plt.scatter(y, pred)
    plt.xlabel("Настоящее G3")
    plt.ylabel("Предсказанное G3")
    plt.title("Predicted vs True")
    plt.show()
