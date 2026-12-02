# Diabetes Predictor

A small Streamlit app that predicts whether a person is diabetic from eight
clinical features.

> The trained model (`daibetes/model/trained_model.sav`) was produced with
> scikit-learn 1.2.2. Loading it with a newer version prints an
> `InconsistentVersionWarning`; retrain if the prediction must match exactly.

## Setup

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## Run the web app

```sh
streamlit run daibetes/diabetespredictor.py
```

Then fill in the eight fields and press **Diabetes Prediction Result**.

## Run a sample prediction

```sh
python daibetes/daibetes.py
```

Inputs are: pregnancies, glucose, blood pressure, skin thickness, insulin,
BMI, diabetes pedigree function, and age.

## Layout

```
daibetes/
  daibetes.py            # command-line sample
  diabetespredictor.py   # Streamlit app
  trained_model.sav      # model used by the CLI
  model/trained_model.sav# model used by the Streamlit app
```
