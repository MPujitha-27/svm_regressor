import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Page Config
st.set_page_config(
    page_title="SVM House Price Prediction",
    layout="centered"
)

# Load CSS
def load_css(file):
    with open(file) as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css("style.css")

# Title
st.markdown("""
<div class="card">
<h1>SVM Regressor</h1>
<p>Predict <b>California House Price</b> using <b>Support Vector Machine</b></p>
</div>
""", unsafe_allow_html=True)

# Load Data
@st.cache_data
def load_data():
    housing = fetch_california_housing()
    df = pd.DataFrame(
        housing.data,
        columns=housing.feature_names
    )
    df["Price"] = housing.target
    return df

df = load_data()

# Dataset Preview
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Dataset Preview")
st.dataframe(df.head())
st.markdown('</div>', unsafe_allow_html=True)

# Features and Target
x = df.drop("Price", axis=1)
y = df["Price"]

# Split
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

# Scaling
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# Model
model = SVR(
    kernel='rbf',
    C=100,
    gamma='scale',
    epsilon=0.1
)

# Train
model.fit(x_train, y_train)

# Predict
y_pred = model.predict(x_test)

# Metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

# Visualization
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Actual vs Predicted Prices")

fig, ax = plt.subplots()
ax.scatter(y_test, y_pred, alpha=0.5)
ax.set_xlabel("Actual Price")
ax.set_ylabel("Predicted Price")

st.pyplot(fig)
st.markdown('</div>', unsafe_allow_html=True)

# Performance
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Model Performance")

c1, c2 = st.columns(2)
c1.metric("MAE", f"{mae:.3f}")
c2.metric("RMSE", f"{rmse:.3f}")

c3, c4 = st.columns(2)
c3.metric("R² Score", f"{r2:.3f}")
c4.metric("Kernel", "RBF")

st.markdown('</div>', unsafe_allow_html=True)

# Prediction Section
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Predict House Price")

MedInc = st.slider("Median Income", 0.0, 15.0, 5.0)
HouseAge = st.slider("House Age", 1.0, 52.0, 20.0)
AveRooms = st.slider("Average Rooms", 1.0, 15.0, 5.0)
AveBedrms = st.slider("Average Bedrooms", 0.5, 5.0, 1.0)
Population = st.slider("Population", 1.0, 40000.0, 1000.0)
AveOccup = st.slider("Average Occupancy", 1.0, 20.0, 3.0)
Latitude = st.slider("Latitude", 32.0, 42.0, 35.0)
Longitude = st.slider("Longitude", -125.0, -114.0, -120.0)

input_df = pd.DataFrame(
    [[
        MedInc,
        HouseAge,
        AveRooms,
        AveBedrms,
        Population,
        AveOccup,
        Latitude,
        Longitude
    ]],
    columns=x.columns
)

scaled_input = scaler.transform(input_df)
prediction = model.predict(scaled_input)[0]

st.markdown(
    f'<div class="prediction-box">Predicted Price: ${prediction:.3f} lakh</div>',
    unsafe_allow_html=True
)

st.markdown('</div>', unsafe_allow_html=True)