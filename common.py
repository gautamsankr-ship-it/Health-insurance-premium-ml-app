"""Shared data loading and model training for the Streamlit pages."""
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CATEGORICAL = ["sex", "smoker", "region"]


def make_pipeline(model):
    """One-hot encode the text columns, pass the numbers through, then fit the model."""
    prep = ColumnTransformer([("cat", OneHotEncoder(drop="first"), CATEGORICAL)], remainder="passthrough")
    return Pipeline([("prep", prep), ("model", model)])


@st.cache_data
def load_data():
    return pd.read_csv("insurance.csv").drop_duplicates().reset_index(drop=True)


@st.cache_resource
def train_models():
    """Train both models on 80% of the data; keep the other 20% to measure how well they predict."""
    df = load_data()
    X, y = df.drop(columns="charges"), df["charges"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    models = {"Linear Regression": make_pipeline(LinearRegression()),
              "Random Forest": make_pipeline(RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42))}
    for model in models.values():
        model.fit(X_train, y_train)
    return models, X_test, y_test
