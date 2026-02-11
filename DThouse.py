import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_squared_error

# ---------------------------------------------------
# Page configuration
# ---------------------------------------------------
st.set_page_config(
    page_title="California Housing - Decision Tree Regressor",
    layout="wide"
)

# ---------------------------------------------------
# STEP 1: Load Dataset
# ---------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("housing.csv")
    return df

st.title("🏠 California Housing Price Prediction")
st.markdown("## Step 1: Load Dataset")

df = load_data()
st.success("Dataset loaded successfully")
st.dataframe(df.head())

# ---------------------------------------------------
# STEP 2: Data Preprocessing
# ---------------------------------------------------
st.markdown("## Step 2: Data Preprocessing")

# Handle missing values
df['total_bedrooms'].fillna(df['total_bedrooms'].median(), inplace=True)

# Encode categorical column
df = pd.get_dummies(df, drop_first=True)

st.write("✔ Missing values handled using median")
st.write("✔ Categorical feature encoded using One-Hot Encoding")

# ---------------------------------------------------
# STEP 3: Feature Selection (X & y)
# ---------------------------------------------------
st.markdown("## Step 3: Feature Selection")

X = df.drop("median_house_value", axis=1)
y = df["median_house_value"]

st.write("**Input Features (X):**")
st.code(list(X.columns))

st.write("**Target Variable (y): median_house_value**")

# ---------------------------------------------------
# STEP 4: Train-Test Split
# ---------------------------------------------------
st.markdown("## Step 4: Train-Test Split")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

st.info("80% data used for training, 20% for testing")

# ---------------------------------------------------
# Sidebar: Model Settings (Pruning)
# ---------------------------------------------------
st.sidebar.header("🌳 Decision Tree Settings")

st.sidebar.subheader("Pre-Pruning")
max_depth = st.sidebar.slider("Max Depth", 1, 30, 5)
min_samples_split = st.sidebar.slider("Min Samples Split", 2, 20, 2)
min_samples_leaf = st.sidebar.slider("Min Samples Leaf", 1, 20, 1)

st.sidebar.subheader("Post-Pruning")
ccp_alpha = st.sidebar.slider("CCP Alpha (Cost Complexity)", 0.0, 0.05, 0.0)

# ---------------------------------------------------
# STEP 5: Model Training
# ---------------------------------------------------
st.markdown("## Step 5: Model Training")

model = DecisionTreeRegressor(
    max_depth=max_depth,
    min_samples_split=min_samples_split,
    min_samples_leaf=min_samples_leaf,
    ccp_alpha=ccp_alpha,
    random_state=42
)

model.fit(X_train, y_train)

st.success("Decision Tree Regressor trained successfully")

# ---------------------------------------------------
# STEP 6: Prediction (User Input)
# ---------------------------------------------------
st.markdown("## Step 6: Prediction")

st.sidebar.header("📌 Enter House Details")

longitude = st.sidebar.number_input("longitude", -130.0, -110.0, -119.57)
latitude = st.sidebar.number_input("latitude", 32.0, 42.0, 35.63)
housing_median_age = st.sidebar.number_input("housing_median_age", 1.0, 60.0, 28.64)
total_rooms = st.sidebar.number_input("total_rooms", 100.0, 10000.0, 2635.76)
total_bedrooms = st.sidebar.number_input("total_bedrooms", 50.0, 3000.0, 536.84)
population = st.sidebar.number_input("population", 100.0, 5000.0, 1000.0)
households = st.sidebar.number_input("households", 50.0, 3000.0, 400.0)
median_income = st.sidebar.number_input("median_income", 0.5, 15.0, 4.0)

# Ocean proximity (reference category = INLAND)
near_bay = st.sidebar.checkbox("NEAR BAY")
near_ocean = st.sidebar.checkbox("NEAR OCEAN")
lt_1h_ocean = st.sidebar.checkbox("<1H OCEAN")
island = st.sidebar.checkbox("ISLAND")

# Create input dataframe
input_data = {
    "longitude": longitude,
    "latitude": latitude,
    "housing_median_age": housing_median_age,
    "total_rooms": total_rooms,
    "total_bedrooms": total_bedrooms,
    "population": population,
    "households": households,
    "median_income": median_income,
    "ocean_proximity_NEAR BAY": int(near_bay),
    "ocean_proximity_NEAR OCEAN": int(near_ocean),
    "ocean_proximity_<1H OCEAN": int(lt_1h_ocean),
    "ocean_proximity_ISLAND": int(island)
}

input_df = pd.DataFrame([input_data])
input_df = input_df.reindex(columns=X.columns, fill_value=0)

prediction = model.predict(input_df)[0]

st.success(f"🏡 Predicted House Value: ₹ {prediction:,.2f}")

# ---------------------------------------------------
# Model Performance
# ---------------------------------------------------
st.markdown("## 📊 Model Performance")

y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

col1, col2 = st.columns(2)
col1.metric("R² Score", f"{r2:.3f}")
col2.metric("Mean Squared Error", f"{mse:,.0f}")

# ---------------------------------------------------
# Dataset Viewer
# ---------------------------------------------------
with st.expander("📂 View Processed Dataset"):
    st.dataframe(df.head(50))
