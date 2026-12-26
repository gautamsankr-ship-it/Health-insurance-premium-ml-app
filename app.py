"""Health insurance premium estimator: Linear Regression (baseline) against Random Forest.

Run with:  streamlit run app.py
Data: Kaggle "Medical Cost Personal Datasets" (insurance.csv). 'charges' is the annual medical cost billed
to the insured person, used here as the premium.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from common import load_data, train_models

st.set_page_config(page_title="Health insurance premium estimator", layout="wide")

df = load_data()
models, X_test, y_test = train_models()
test_preds = {name: m.predict(X_test) for name, m in models.items()}

st.title("Health insurance premium estimator")
st.caption("Kaggle medical-cost data. A simple Linear Regression is compared with a Random Forest, "
           "and both are checked against what customers in the data were actually charged.")

# ------------------------------------------------------------------ calculator
st.header("Premium calculator")
mode = st.radio("Customer details", ["Enter details", "Pick a customer from the Kaggle data"], horizontal=True)
record = None
if mode == "Enter details":
    c1, c2, c3 = st.columns(3)
    age = c1.number_input("Age", 18, 100, 35)
    sex = c1.selectbox("Sex", ["female", "male"])
    bmi = c2.number_input("BMI", 10.0, 60.0, 27.0, step=0.1)
    children = c2.number_input("Children", 0, 10, 1)
    smoker = c3.selectbox("Smoker", ["no", "yes"])
    region = c3.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])
else:
    rec_no = st.number_input(f"Record number (0 to {len(df) - 1})", 0, len(df) - 1, 0)
    record = df.loc[rec_no]
    age, sex, bmi, children, smoker, region = (int(record["age"]), record["sex"], float(record["bmi"]),
                                               int(record["children"]), record["smoker"], record["region"])
    st.write(f"Age {age}, {sex}, BMI {bmi:.1f}, {children} children, smoker: {smoker}, region: {region}")
    if rec_no in X_test.index:
        st.caption("This customer is in the test set, so neither model has seen it before.")
    else:
        st.caption("This customer was used to train the models, so the figures look better than they would for a new customer.")

customer = pd.DataFrame([{"age": age, "sex": sex, "bmi": bmi, "children": children, "smoker": smoker, "region": region}])
lr = float(models["Linear Regression"].predict(customer)[0])
rf = float(models["Random Forest"].predict(customer)[0])

# what comparable customers in the data actually paid: same smoker status, age within 5 years, BMI within 3
similar = df[(df["smoker"] == smoker) & df["age"].between(age - 5, age + 5) & df["bmi"].between(bmi - 3, bmi + 3)]

# an exact match in the Kaggle data (same six details) gives the actual charge for this customer
exact = df[(df["age"] == age) & (df["sex"] == sex) & (df["bmi"].round(2) == round(bmi, 2)) & (df["children"] == children)
           & (df["smoker"] == smoker) & (df["region"] == region)]

m1, m2, m3 = st.columns(3)
m1.metric("Linear Regression estimate", f"${lr:,.0f}")
m2.metric("Random Forest estimate", f"${rf:,.0f}", f"{rf - lr:+,.0f} vs Linear Regression", delta_color="off")
if record is not None or len(exact) > 0:
    actual = float(record["charges"]) if record is not None else float(exact["charges"].mean())
    label = "Actual charge (Kaggle data)" if record is not None else f"Actual charge in Kaggle data ({len(exact)} matching record{'s' if len(exact) > 1 else ''})"
    m3.metric(label, f"${actual:,.0f}")
    st.write(f"Linear Regression is **${lr - actual:+,.0f}** ({(lr / actual - 1) * 100:+.0f}%) from the actual charge; "
             f"the Random Forest is **${rf - actual:+,.0f}** ({(rf / actual - 1) * 100:+.0f}%).")
elif len(similar) >= 5:
    actual = float(similar["charges"].median())
    m3.metric(f"Actual median, {len(similar)} similar customers", f"${actual:,.0f}")
    st.write(f"No customer in the Kaggle data has exactly these details, so the actual figure is the median of similar customers. "
             f"Linear Regression is **${lr - actual:+,.0f}** ({(lr / actual - 1) * 100:+.0f}%) from it; "
             f"the Random Forest is **${rf - actual:+,.0f}** ({(rf / actual - 1) * 100:+.0f}%).")
else:
    m3.metric("Actual charge", "no match")
    st.write("No customer in the Kaggle data matches these details, and fewer than five are similar, so there is no actual figure.")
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

# where the errors are: by smoking status, age band and region (filters work on the customers, then the table is rebuilt)
seg = X_test.assign(actual=y_test, **{f"{n}": p for n, p in test_preds.items()})
seg["age band"] = pd.cut(seg["age"], [17, 29, 44, 64], labels=["18-29", "30-44", "45-64"])
st.subheader("Where the errors are")
f1, f2, f3 = st.columns(3)
smoke_pick = f1.multiselect("Smoker", ["no", "yes"], default=["no", "yes"])
band_pick = f2.multiselect("Age band", ["18-29", "30-44", "45-64"], default=["18-29", "30-44", "45-64"])
region_pick = f3.multiselect("Region", sorted(seg["region"].unique()), default=sorted(seg["region"].unique()))
seg = seg[seg["smoker"].isin(smoke_pick) & seg["age band"].isin(band_pick) & seg["region"].isin(region_pick)]

out = []
for (smoke, band), g in seg.groupby(["smoker", "age band"], observed=True):
    row = {"Smoker": smoke, "Age band": band, "Customers": len(g), "Average actual charge ($)": g["actual"].mean()}
    for name in test_preds:
        row[f"{name}: average error ($)"] = mean_absolute_error(g["actual"], g[name])
        row[f"{name}: average over (+) / under (-) ($)"] = (g[name] - g["actual"]).mean()
    out.append(row)
if out:
    st.dataframe(pd.DataFrame(out).set_index(["Smoker", "Age band"]).style.format("{:,.0f}"))
    st.write(f"{len(seg)} test customers are in the selection.")
else:
    st.write("No customers match this selection.")
st.markdown("""
* **Average error** is how far the model figure is from the actual charge, in dollars, whichever direction it is wrong. Smaller is better.
  For each customer the gap is taken without its sign (a $2,000 miss and a $2,000 overshoot both count as 2,000), then averaged.
* **Average over (+) / under (-)** keeps the sign. A positive number means the model figure is usually above what the customer was charged; a negative number means it is usually below.
  A model can have a big average error but a small over/under figure if its misses cancel out.
""")
