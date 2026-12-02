# -*- coding: utf-8 -*-
"""Run a single prediction from the command line."""

import pickle
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "trained_model.sav"


def main() -> None:
    with MODEL_PATH.open("rb") as model_file:
        model = pickle.load(model_file)

    # Pregnancies, Glucose, BloodPressure, SkinThickness,
    # Insulin, BMI, DiabetesPedigreeFunction, Age
    features = (6, 148, 72, 35, 0, 33.6, 0.627, 50)
    prediction = model.predict(np.asarray(features).reshape(1, -1))

    if prediction[0] == 0:
        print("The person is not diabetic")
    else:
        print("The person is diabetic")


if __name__ == "__main__":
    main()
