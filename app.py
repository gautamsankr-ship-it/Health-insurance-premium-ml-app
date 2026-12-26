"""Health insurance premium estimator: Linear Regression (baseline) against Random Forest.

Run with:  streamlit run app.py
Data: Kaggle "Medical Cost Personal Datasets" (insurance.csv). 'charges' is the annual medical cost billed
to the insured person, used here as the premium.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="Health insurance premium estimator", layout="wide")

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


df = load_data()
models, X_test, y_test = train_models()
test_preds = {name: m.predict(X_test) for name, m in models.items()}

st.title("Health insurance premium estimator")
st.caption("Kaggle medical-cost data. A simple Linear Regression is compared with a Random Forest, "
           "and both are checked against what customers in the data were actually charged.")

# ------------------------------------------------------------------ calculator
st.header("Premium calculator")
c1, c2, c3 = st.columns(3)
age = c1.number_input("Age", 18, 100, 35)
sex = c1.selectbox("Sex", ["female", "male"])
bmi = c2.number_input("BMI", 10.0, 60.0, 27.0, step=0.1)
children = c2.number_input("Children", 0, 10, 1)
smoker = c3.selectbox("Smoker", ["no", "yes"])
region = c3.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])

customer = pd.DataFrame([{"age": age, "sex": sex, "bmi": bmi, "children": children, "smoker": smoker, "region": region}])
lr = float(models["Linear Regression"].predict(customer)[0])
rf = float(models["Random Forest"].predict(customer)[0])

# what comparable customers in the data actually paid: same smoker status, age within 5 years, BMI within 3
similar = df[(df["smoker"] == smoker) & df["age"].between(age - 5, age + 5) & df["bmi"].between(bmi - 3, bmi + 3)]

m1, m2, m3 = st.columns(3)
m1.metric("Linear Regression estimate", f"${lr:,.0f}")
m2.metric("Random Forest estimate", f"${rf:,.0f}", f"{rf - lr:+,.0f} vs Linear Regression", delta_color="off")
if len(similar) >= 5:
    actual = float(similar["charges"].median())
    m3.metric(f"Actual median, {len(similar)} similar customers", f"${actual:,.0f}")
    st.write(f"Linear Regression is **${lr - actual:+,.0f}** ({(lr / actual - 1) * 100:+.0f}%) from what similar customers "
             f"paid; the Random Forest is **${rf - actual:+,.0f}** ({(rf / actual - 1) * 100:+.0f}%).")
else:
    m3.metric("Actual median, similar customers", "too few")
    st.write("Fewer than five similar customers in the data, so there is no actual figure to compare with.")
if smoker == "yes":
    st.info("Why the two models can disagree so much for smokers: in this data, smokers with a BMI of 30 or more are charged "
            "about twice as much as smokers below 30. The Random Forest learns that jump; Linear Regression can only add a "
            "fixed amount per BMI point, so it lands in between and is far from both groups.")
st.caption("Estimates are statistical predictions from a small public dataset, not real insurance quotes.")

# ------------------------------------------------------------------ comparison
st.divider()
st.header("Model comparison")
rows = []
for name, pred in test_preds.items():
    rows.append({"Model": name, "Mean absolute error ($)": mean_absolute_error(y_test, pred),
                 "RMSE ($)": np.sqrt(mean_squared_error(y_test, pred)), "R²": r2_score(y_test, pred)})
st.subheader("How close is each model to the actual charges? (test set, customers the models did not see)")
st.caption("Lower error is better; a higher R² is better (1.0 would be perfect).")
st.dataframe(pd.DataFrame(rows).set_index("Model").style.format({"Mean absolute error ($)": "{:,.0f}", "RMSE ($)": "{:,.0f}", "R²": "{:.3f}"}))

closer = (np.abs(y_test - test_preds["Random Forest"]) < np.abs(y_test - test_preds["Linear Regression"])).mean()
st.write(f"The Random Forest is closer to the actual charge than Linear Regression for **{closer:.0%}** of test customers.")

fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True, constrained_layout=True)
for ax, (name, pred) in zip(axes, test_preds.items()):
    ax.scatter(y_test, pred, s=12, alpha=0.5)
    lim = [0, max(y_test.max(), pred.max())]
    ax.plot(lim, lim, "r--", lw=1.5)
    ax.set_title(name, fontsize=12)
    ax.set_xlabel("Actual charge ($)")
axes[0].set_ylabel("Predicted charge ($)")
fig.suptitle("Actual against predicted (the dashed line is a perfect prediction)", fontsize=13)
st.pyplot(fig)

# where the errors are: by smoking status and age band
seg = X_test.assign(actual=y_test, **{f"{n}": p for n, p in test_preds.items()})
seg["age band"] = pd.cut(seg["age"], [17, 29, 44, 64], labels=["18-29", "30-44", "45-64"])
out = []
for (smoke, band), g in seg.groupby(["smoker", "age band"], observed=True):
    out.append({"Smoker": smoke, "Age band": band, "Customers": len(g), "Average actual ($)": g["actual"].mean(),
                "Linear Regression error ($)": mean_absolute_error(g["actual"], g["Linear Regression"]),
                "Random Forest error ($)": mean_absolute_error(g["actual"], g["Random Forest"])})
st.subheader("Where the errors are")
st.dataframe(pd.DataFrame(out).set_index(["Smoker", "Age band"]).style.format("{:,.0f}"))
st.caption("Error = average absolute difference between the predicted and the actual charge.")

# customers who were charged LESS than the model figure (the model over-estimated)
st.subheader("Customers charged less than the model figure")
over_rows = []
for name, pred in test_preds.items():
    gap = pd.Series(pred - y_test.to_numpy(), index=y_test.index)   # positive = model above the actual charge
    above = gap[gap > 0]
    over_rows.append({"Model": name, "Customers": len(above), "Share of test customers": len(above) / len(gap),
                      "Average amount above actual ($)": above.mean(), "Largest gap ($)": above.max(),
                      "Above actual by more than $5,000": int((gap > 5000).sum())})
st.dataframe(pd.DataFrame(over_rows).set_index("Model").style.format(
    {"Share of test customers": "{:.0%}", "Average amount above actual ($)": "{:,.0f}", "Largest gap ($)": "{:,.0f}"}))
st.caption("Each row counts test customers whose actual charge was lower than the model's figure, so the model would have over-charged them.")

pick = st.selectbox("Show the ten largest over-estimates for", list(test_preds), key="over_model")
worst = X_test.assign(actual=y_test, model_figure=test_preds[pick])
worst["model above actual ($)"] = worst["model_figure"] - worst["actual"]
worst = worst.sort_values("model above actual ($)", ascending=False).head(10)
st.dataframe(worst.rename(columns={"actual": "actual charge ($)", "model_figure": "model figure ($)"})
             .style.format({"bmi": "{:.1f}", "actual charge ($)": "{:,.0f}", "model figure ($)": "{:,.0f}", "model above actual ($)": "{:,.0f}"}))
