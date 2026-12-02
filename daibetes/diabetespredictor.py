#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jun 22 08:00:37 2024

@author: frecklehead
"""

import numpy as np
import pickle
import streamlit as st
import os

# Define the model path (this file lives in daibetes/, next to model/)
model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model', 'trained_model.sav')

# Load the model
try:
    if os.path.exists(model_path):
        with open(model_path, 'rb') as file:
            model = pickle.load(file)
        st.success("Model loaded successfully!")
    else:
        st.error(f"Model file not found at {model_path}")
        st.stop()
except ModuleNotFoundError as e:
    st.error(f"Required module not found: {e}")
    st.stop()
except FileNotFoundError as e:
    st.error(f"File not found: {e}")
    st.stop()
except Exception as e:
    st.error(f"An error occurred: {e}")
    st.stop()

# Prediction function
def prediction(input):
    input_data_as_numpy_array = np.asarray(input, dtype=float)
    # Reshape the array as we are predicting for one instance
    input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)
    
    # Make prediction
    prediction = model.predict(input_data_reshaped)
    if prediction[0] == 0:
        return 'The person is not diabetic'
    else:
        return 'The person is diabetic'

# Main function to define Streamlit app
def main():
    st.title('Diabetes Predictor')
    
    # Input fields. number_input only accepts numbers, so the feature vector
    # is always well formed.
    Pregnancy = st.number_input('Pregnancies', min_value=0, step=1, value=1)
    Glucose = st.number_input('Glucose', min_value=0.0, value=120.0)
    BloodPressure = st.number_input('Blood Pressure', min_value=0.0, value=70.0)
    SkinThickness = st.number_input('Skin Thickness', min_value=0.0, value=20.0)
    Insulin = st.number_input('Insulin', min_value=0.0, value=80.0)
    BMI = st.number_input('BMI', min_value=0.0, value=25.0)
    DiabetesPedigreeFunction = st.number_input('Diabetes Pedigree Function', min_value=0.0, value=0.5)
    Age = st.number_input('Age', min_value=0, step=1, value=30)

    # Only render a result banner after the user asks for a prediction.
    if st.button('Diabetes Prediction Result'):
        try:
            inputs = [Pregnancy, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age]
            st.success(prediction(inputs))
        except ValueError as e:
            st.error(f"Invalid input: {e}")
        except Exception as e:
            st.error(f"An error occurred: {e}")

if __name__ == '__main__':
    main()
