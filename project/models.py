from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, accuracy_score
import joblib

def train_models(X_train_reg, y_reg_train, X_train_clf, y_clf_train):
    # ✔️ Регрессор для G3
    reg = RandomForestRegressor(n_estimators=200, random_state=42)
    reg.fit(X_train_reg, y_reg_train)

    # ✔️ Классификатор для прохождения по G2
    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train_clf, y_clf_train)

    joblib.dump(reg, "regressor.joblib")
    joblib.dump(clf, "classifier.joblib")

    return {"regressor": reg, "classifier": clf}

def evaluate_models(reg, clf, X_test_reg, y_reg_test, X_test_clf, y_clf_test):
    pred_reg = reg.predict(X_test_reg)
    pred_clf = clf.predict(X_test_clf)

    print("MAE (G3):", mean_absolute_error(y_reg_test, pred_reg))
    print("Accuracy (G2 pass/fail):", accuracy_score(y_clf_test, pred_clf))


def predict_sample(reg, clf, feature_names):
    print("\nВведите данные студента:")

    sample = []
    for f in feature_names:
        try:
            val = float(input(f"{f}: "))
        except:
            val = 0
        sample.append(val)

    pred_G3 = reg.predict([sample])[0]
    pred_pass = clf.predict([sample])[0]

    print("\nПредсказание итоговой оценки G3:", round(pred_G3, 2))
    print("По оценке второго периода (модель):", "Сдаст" if pred_pass == 1 else "Не сдаст")
