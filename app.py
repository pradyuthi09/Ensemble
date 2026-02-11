# ==========================================================
# DECISION TREE LEARNING LAB (FINAL VERSION)
# Includes:
# Pre-Pruning, GridSearchCV, Post-Pruning, Tree Rules
# Automatically handles continuous target error
# ==========================================================

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.datasets import load_iris, load_wine, load_breast_cancer

# ----------------------------------------------------------
# PAGE SETTINGS
# ----------------------------------------------------------
st.set_page_config(layout="wide")
st.title("🌳 Decision Tree Learning Lab")

st.write("""
This app builds a Decision Tree model and improves it using:
• Manual Pre-Pruning
• Automatic Hyperparameter Tuning (GridSearchCV)
• Post-Pruning (Cost Complexity)

It also shows how the AI makes decisions.
""")

# ==========================================================
# 1️⃣ DATASET SELECTION
# ==========================================================
st.sidebar.header("1️⃣ Select Dataset")

dataset_choice = st.sidebar.selectbox(
    "Choose Dataset",
    ["Iris Dataset", "Wine Dataset", "Breast Cancer Dataset", "Upload My CSV"]
)

# ---------- Built-in datasets ----------
if dataset_choice == "Iris Dataset":
    data = load_iris()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target

elif dataset_choice == "Wine Dataset":
    data = load_wine()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target

elif dataset_choice == "Breast Cancer Dataset":
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target

# ---------- CSV upload ----------
else:
    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded is None:
        st.stop()
    df = pd.read_csv(uploaded)

# Show dataset
st.subheader("Dataset Preview")
st.dataframe(df.head())

# ==========================================================
# 2️⃣ FEATURE & TARGET
# ==========================================================
st.sidebar.header("2️⃣ Select Target Column")

target_column = st.sidebar.selectbox("Target (what to predict)", df.columns)

feature_columns = [col for col in df.columns if col != target_column]

X = df[feature_columns].copy()
y = df[target_column].copy()

# Encode feature text columns
encoder = LabelEncoder()
for col in X.columns:
    if X[col].dtype == "object":
        X[col] = encoder.fit_transform(X[col])

# ----------------------------------------------------------
# FIX: continuous target -> convert to categories
# ----------------------------------------------------------
if y.dtype != "object":
    unique_values = len(pd.unique(y))

    # if too many unique numbers, treat as regression target
    if unique_values > 15:
        st.warning("Target is continuous. Converting to categories (Low / Medium / High).")
        y = pd.qcut(y, q=3, labels=["Low", "Medium", "High"])

# Encode target
y = encoder.fit_transform(y)

# ==========================================================
# 3️⃣ TRAIN TEST SPLIT
# ==========================================================
st.sidebar.header("3️⃣ Train/Test Split")

test_size = st.sidebar.slider("Test Size", 0.1, 0.5, 0.2)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42
)

# ==========================================================
# 4️⃣ MANUAL PRE-PRUNING
# ==========================================================
st.header("🔧 Manual Pre-Pruning (User Controlled Tree)")

col1, col2, col3 = st.columns(3)

with col1:
    max_depth = st.slider("Max Depth", 1, 20, 3)

with col2:
    min_split = st.slider("Min Samples Split", 2, 10, 2)

with col3:
    min_leaf = st.slider("Min Samples Leaf", 1, 10, 1)

criterion = st.selectbox("Criterion", ["gini", "entropy"])

manual_tree = DecisionTreeClassifier(
    max_depth=max_depth,
    min_samples_split=min_split,
    min_samples_leaf=min_leaf,
    criterion=criterion,
    random_state=42
)

manual_tree.fit(X_train, y_train)

pred_manual = manual_tree.predict(X_test)
manual_accuracy = accuracy_score(y_test, pred_manual)

st.success(f"Manual Tree Accuracy: {manual_accuracy:.3f}")

# Tree plot
fig1, ax1 = plt.subplots(figsize=(14, 8))
plot_tree(manual_tree, feature_names=feature_columns, filled=True)
st.pyplot(fig1)

# Tree rules
st.subheader("Manual Tree Rules")
rules = export_text(manual_tree, feature_names=list(feature_columns))
st.text(rules)

# ==========================================================
# 5️⃣ GRIDSEARCHCV
# ==========================================================
st.header("🤖 Automatic Optimization using GridSearchCV")

param_grid = {
    "max_depth": [2, 3, 4, 5, 6, 8, 10, None],
    "criterion": ["gini", "entropy"],
    "min_samples_split": [2, 4, 6, 8],
    "min_samples_leaf": [1, 2, 3, 4]
}

grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring="accuracy"
)

grid.fit(X_train, y_train)

best_tree = grid.best_estimator_

st.subheader("Best Parameters Found")
st.write(grid.best_params_)

pred_best = best_tree.predict(X_test)
best_accuracy = accuracy_score(y_test, pred_best)

st.success(f"GridSearchCV Accuracy: {best_accuracy:.3f}")

# Plot best tree
fig2, ax2 = plt.subplots(figsize=(14, 8))
plot_tree(best_tree, feature_names=feature_columns, filled=True)
st.pyplot(fig2)

# Rules
st.subheader("Optimized Tree Rules")
rules_best = export_text(best_tree, feature_names=list(feature_columns))
st.text(rules_best)

# ==========================================================
# 6️⃣ POST PRUNING
# ==========================================================
st.header("✂️ Post-Pruning (Cost Complexity Pruning)")

path = best_tree.cost_complexity_pruning_path(X_train, y_train)
alphas = path.ccp_alphas

alpha_choice = st.select_slider("Choose pruning strength (alpha)", options=alphas)

pruned_tree = DecisionTreeClassifier(ccp_alpha=alpha_choice, random_state=42)
pruned_tree.fit(X_train, y_train)

pred_pruned = pruned_tree.predict(X_test)
pruned_accuracy = accuracy_score(y_test, pred_pruned)

st.success(f"Post-Pruned Accuracy: {pruned_accuracy:.3f}")

# Plot pruned tree
fig3, ax3 = plt.subplots(figsize=(14, 8))
plot_tree(pruned_tree, feature_names=feature_columns, filled=True)
st.pyplot(fig3)

# Rules
st.subheader("Post-Pruned Tree Rules")
rules_pruned = export_text(pruned_tree, feature_names=list(feature_columns))
st.text(rules_pruned)

# ==========================================================
st.info("Compare Manual Tree vs Optimized Tree vs Pruned Tree to understand overfitting and generalization.")
