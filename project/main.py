from preprocess import load_and_preprocess
from models import train_models, evaluate_models, predict_sample
from visual import plot_feature_importance, plot_predictions
from utils import save_json

def main():
    data_bundle = None
    models = None

    while True:
        print("\n=== Student Performance Prediction ===")
        print("1 — Загрузить и обработать CSV")
        print("2 — Обучить модели")
        print("3 — Оценить модели")
        print("4 — Предсказать результат для одного студента")
        print("5 — Построить визуализации")
        print("6 — Сохранить результаты в JSON")
        print("7 — Выход")

        choice = input("Выберите пункт: ")

        if choice == "1":
            path = input("Введите путь к CSV: ")
            try:
                data_bundle = load_and_preprocess(path)
                print("Данные успешно обработаны!")
            except Exception as e:
                print("Ошибка загрузки:", e)

        elif choice == "2":
            if data_bundle is None:
                print("Сначала загрузите данные!")
            else:
                models = train_models(
                    data_bundle["X_train_reg"],
                    data_bundle["y_reg_train"],
                    data_bundle["X_train_clf"],
                    data_bundle["y_clf_train"]
                )
                print("Модели обучены!")

        elif choice == "3":
            if models is None:
                print("Сначала обучите модели!")
            else:
                evaluate_models(
                    models["regressor"],
                    models["classifier"],
                    data_bundle["X_test_reg"],
                    data_bundle["y_reg_test"],
                    data_bundle["X_test_clf"],
                    data_bundle["y_clf_test"]
                )

        elif choice == "4":
            if models is None:
                print("Сначала обучите модели!")
            else:
                predict_sample(models["regressor"], models["classifier"], data_bundle["feature_names"])

        elif choice == "5":
            if models is None:
                print("Сначала обучите модели!")
            else:
                plot_feature_importance(models["regressor"], data_bundle["feature_names"])
                plot_predictions(models["regressor"], data_bundle["X"], data_bundle["data"]["G3"])

        elif choice == "6":
            save_json()
            print("JSON сохранён!")

        elif choice == "7":
            print("Выход…")
            break

        else:
            print("Неверный пункт. Попробуйте снова.")


if __name__ == "__main__":
    main()
