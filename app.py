
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load the K-means model and feature names
kmeans_model = joblib.load('kmeans_model.pkl')
feature_names = joblib.load('feature_names.pkl')

st.title('Wholesale Customer Segmentation')
st.write('Enter the customer\'s purchasing data to predict their segment.')

# Create input fields for each feature
input_data = {}
for feature in feature_names:
    input_data[feature] = st.number_input(f'Enter value for {feature}', min_value=0.0, value=0.0)

if st.button('Predict Cluster'):
    # Convert input data to a DataFrame, ensuring the correct order of columns
    input_df = pd.DataFrame([input_data])

    # Ensure the order of columns matches what the model was trained on
    input_array = input_df[feature_names].values

    # Predict the cluster
    predicted_cluster = kmeans_model.predict(input_array)[0]

    st.success(f'The predicted customer segment is: Cluster {predicted_cluster}')
