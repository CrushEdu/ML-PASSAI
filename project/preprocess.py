import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def load_and_preprocess(path):
    # CSV с ; — это правильно
    data = pd.read_csv(path, sep=";")

    # Целевые переменные
    y_reg = data["G3"]                     # регрессия G3
    y_clf = (data["G2"] >= 10).astype(int) # классификация по G2 (НЕ G3)

    # Убираем оценки, чтобы не было утечки
    X = data.drop(columns=["G1", "G2", "G3"])

    # One-hot
    X = pd.get_dummies(X, drop_first=True)

    # Масштабирование
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X = pd.DataFrame(X_scaled, columns=X.columns)

    # Разделение
    X_train_reg, X_test_reg, y_reg_train, y_reg_test = train_test_split(
        X, y_reg, test_size=0.2, random_state=42
    )

    X_train_clf, X_test_clf, y_clf_train, y_clf_test = train_test_split(
        X, y_clf, test_size=0.2, random_state=42
    )

    return {
        "data": data,
        "X": X,
        "X_train_reg": X_train_reg,
        "X_test_reg": X_test_reg,
        "y_reg_train": y_reg_train,
        "y_reg_test": y_reg_test,
        "X_train_clf": X_train_clf,
        "X_test_clf": X_test_clf,
        "y_clf_train": y_clf_train,
        "y_clf_test": y_clf_test,
        "feature_names": list(X.columns)
    }
