import json

def save_json():
    data = {
        "project": "Student Performance Prediction",
        "author": "Your Name",
        "description": "ML prediction of student exam results"
    }

    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

    print("Файл results.json сохранён!")
