import streamlit as st                  # Imports Streamlit to build the web app interface
import pandas as pd                     # Imports Pandas to create data tables (DataFrames)
import numpy as np                      # Imports NumPy for math functions like log1p and expm1
import joblib                           # Imports Joblib to load our saved .pkl model file
import shap                             # Imports SHAP to explain why the models made their predictions
import matplotlib.pyplot as plt         # Imports Matplotlib to draw and display charts

# Load the saved models, imputers, and scalers from our .pkl file
data = joblib.load("planetary_defense_models.pkl")

# Display the main title at the top of the web page
st.title("Planetary Defense Analytics")

# Create an empty dictionary to store the 11 user inputs
vals = {}

# Loop through all 11 feature names and create a sidebar number box for each
for col in ['H', 'albedo', 'e', 'a', 'i', 'om', 'w', 'ma', 'n', 'per_y', 'moid_ld']:
    vals[col] = st.sidebar.number_input(col, value=1.0)  # Default value is 1.0

# Convert the dictionary of user inputs into a 1-row Pandas table
df_in = pd.DataFrame([vals])

# Apply log transformation (log1p) to skewed features 'a' and 'per_y' to match training
df_in['a'] = np.log1p(df_in['a'])
df_in['per_y'] = np.log1p(df_in['per_y'])

# --- CASE 1: CLASSIFICATION (POTENTIALLY HAZARDOUS ASTEROID) ---
st.subheader("1. Hazard Status (PHA)")  # Section heading for Case 1

# Fill missing values (imputer) and standardize numbers (scaler) for the classifier
X1 = pd.DataFrame(data['clf_scaler'].transform(data['clf_imputer'].transform(df_in[data['clf_features']])), columns=data['clf_features'])

# Predict 1 (Hazardous) or 0 (Safe) using the trained classification model
pred1 = data['clf_model'].predict(X1)[0]

# Display the prediction result on the screen
st.write("Hazardous:" if pred1 == 1 else "Safe:")

# Create a blank chart canvas and draw the SHAP waterfall plot for Case 1
fig1, _ = plt.subplots()
shap.plots.waterfall(shap.TreeExplainer(data['clf_model'])(X1)[0], show=False)
st.pyplot(fig1)                         # Render the SHAP plot in Streamlit

# --- CASE 2: REGRESSION (ESTIMATED DIAMETER IN KM) ---
st.subheader("2. Predicted Diameter")   # Section heading for Case 2

# Impute and scale the user inputs for the regression model
X2 = pd.DataFrame(data['reg_scaler'].transform(data['reg_imputer'].transform(df_in[data['reg_features']])), columns=data['reg_features'])

# Predict log-diameter and reverse the log using expm1 to get actual kilometers
pred2 = np.expm1(data['reg_model'].predict(X2)[0])

# Display the predicted diameter rounded to 2 decimal places
st.write(f"Diameter: {pred2:.2f} km")

# Create a blank chart canvas and draw the SHAP waterfall plot for Case 2
fig2, _ = plt.subplots()
shap.plots.waterfall(shap.TreeExplainer(data['reg_model'])(X2)[0], show=False)
st.pyplot(fig2)                         # Render the SHAP plot in Streamlit

# --- CASE 3: CLUSTERING (ORBITAL GROUPING) ---
st.subheader("3. Orbital Cluster")      # Section heading for Case 3

# Prepare and scale the 5 orbital features (converting per_y years into days * 365.25)
X3 = data['cluster_scaler'].transform([[df_in['a'][0], vals['e'], vals['i'], np.log1p(vals['per_y']*365.25), np.log1p(vals['moid_ld'])]])

# Predict and display which K-Means cluster this asteroid belongs to
st.write("Cluster:", data['cluster_model'].predict(X3)[0])

# Create a scatter plot showing background asteroids colored by cluster
fig3, ax3 = plt.subplots()
ax3.scatter(data['cluster_bg']['a'], data['cluster_bg']['e'], c=data['cluster_bg']['Cluster'], alpha=0.4)

# Plot the user's input asteroid on top as a large red star (*)
ax3.scatter(vals['a'], vals['e'], color='red', s=150, marker='*')
st.pyplot(fig3)                         # Render the cluster plot in Streamlit