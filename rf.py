# ==========================================================
# RANDOM FOREST (BAGGING ENSEMBLE) - BUILT-IN DATASETS
# ==========================================================

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ----------------------------------------------------------
st.set_page_config(layout="wide")
st.title("🌲 Random Forest Ensemble Learning Lab")

st.write("""
This app demonstrates Random Forest (Bagging Ensemble Learning).
Multiple decision trees are trained and combined to produce
a stronger and more stable prediction.
""")

# ==========================================================
# 1️⃣ DATASET SELECTION
# ==========================================================

st.sidebar.header("Dataset Selection")

dataset_name = st.sidebar.selectbox(
    "Choose Dataset",
    ["Iris", "Wine", "Breast Cancer"]
)

if dataset_name == "Iris":
    data = load_iris()
elif dataset_name == "Wine":
    data = load_wine()
else:
    data = load_breast_cancer()

# Convert to DataFrame
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target

st.subheader("Dataset Preview")
st.dataframe(df.head())

# ==========================================================
# 2️⃣ FEATURES & TARGET
# ==========================================================

X = df.drop("target", axis=1)
y = df["target"]

# ==========================================================
# 3️⃣ TRAIN TEST SPLIT
# ==========================================================

st.sidebar.header("Train/Test Split")
test_size = st.sidebar.slider("Test Size", 0.1, 0.5, 0.2)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42
)

# ==========================================================
# 4️⃣ RANDOM FOREST PARAMETERS
# ==========================================================

st.header("⚙️ Random Forest Parameters")

col1, col2 = st.columns(2)

with col1:
    n_estimators = st.slider("Number of Trees (n_estimators)", 10, 300, 100)

with col2:
    max_depth = st.slider("Maximum Depth", 1, 30, 10)

criterion = st.selectbox("Split Criterion", ["gini", "entropy"])

# ==========================================================
# 5️⃣ TRAIN MODEL
# ==========================================================

model = RandomForestClassifier(
    n_estimators=n_estimators,
    max_depth=max_depth,
    criterion=criterion,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================================================
# 6️⃣ EVALUATION
# ==========================================================

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

st.success(f"Model Accuracy: {accuracy:.3f}")

# Confusion Matrix
st.subheader("Confusion Matrix")
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)

# Classification Report
st.subheader("Classification Report")
st.text(classification_report(y_test, y_pred))

# ==========================================================
# 7️⃣ FEATURE IMPORTANCE
# ==========================================================

st.subheader("Feature Importance")

importances = pd.Series(model.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=False)

fig2, ax2 = plt.subplots(figsize=(8,5))
importances.plot(kind="bar", ax=ax2)
plt.xticks(rotation=45)
st.pyplot(fig2)

# ==========================================================
# 8️⃣ PREDICT NEW SAMPLE
# ==========================================================

st.header("🔮 Predict a New Sample")

input_data = {}

for col in X.columns:
    val = st.number_input(f"Enter {col}", value=float(X[col].mean()))
    input_data[col] = val

if st.button("Predict"):

    input_df = pd.DataFrame([input_data])
    prediction = model.predict(input_df)[0]

    class_name = data.target_names[prediction]
    st.success(f"Predicted Class: {class_name}")
