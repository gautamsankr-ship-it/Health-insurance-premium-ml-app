"""Page 2: every customer in the Kaggle data with the actual charge next to both model figures."""
import pandas as pd
import streamlit as st

from common import load_data, train_models

st.set_page_config(page_title="All customers: model against actual", layout="wide")
df = load_data()
models, X_test, y_test = train_models()

st.title("All customers: model figures against the actual charge")
st.caption("Actual charge is from the Kaggle data. A positive difference means the model figure is above the actual charge "
           "(the customer was charged less than the model says); a negative difference means the model is below it.")

scope = st.radio("Customers to show",
                 ["Test set only (268 customers the models did not see)", "All customers in the data"], horizontal=True)
rows = df if scope.startswith("All") else df.loc[X_test.index]
if scope.startswith("All"):
    st.warning("The models were trained on about 80% of these customers, so their figures look better on those rows than "
               "they would for a new customer. Use the test set for an honest comparison.")

table = rows.drop(columns="charges").copy()
table["Actual charge ($)"] = rows["charges"]
for name, model in models.items():
    table[f"{name} ($)"] = model.predict(rows.drop(columns="charges"))
    table[f"{name} minus actual ($)"] = table[f"{name} ($)"] - table["Actual charge ($)"]
table.index.name = "Record"

# summary: how many above and below the actual charge
summary = []
for name in models:
    d = table[f"{name} minus actual ($)"]
    summary.append({"Model": name, "Customers": len(d),
                    "Model above actual": int((d > 0).sum()), "Average amount above ($)": d[d > 0].mean(),
                    "Model below actual": int((d < 0).sum()), "Average amount below ($)": -d[d < 0].mean()})
st.subheader("Summary")
st.dataframe(pd.DataFrame(summary).set_index("Model").style.format(
    {"Average amount above ($)": "{:,.0f}", "Average amount below ($)": "{:,.0f}"}))

st.subheader("Customer by customer")
f1, f2 = st.columns(2)
smoke_pick = f1.multiselect("Smoker", ["no", "yes"], default=["no", "yes"])
region_pick = f2.multiselect("Region", sorted(df["region"].unique()), default=sorted(df["region"].unique()))
table = table[table["smoker"].isin(smoke_pick) & table["region"].isin(region_pick)]
c1, c2, c3 = st.columns(3)
model_pick = c1.selectbox("Filter by model", list(models))
direction = c2.selectbox("Show", ["All customers", "Model above actual (charged less than the model figure)",
                                  "Model below actual (charged more than the model figure)"])
sort_by = c3.selectbox("Sort by", ["Record", "Largest difference first", "Actual charge, highest first"])

diff = table[f"{model_pick} minus actual ($)"]
shown = table[diff > 0] if direction.startswith("Model above") else table[diff < 0] if direction.startswith("Model below") else table
if sort_by.startswith("Largest"):
    shown = shown.reindex(shown[f"{model_pick} minus actual ($)"].abs().sort_values(ascending=False).index)
elif sort_by.startswith("Actual"):
    shown = shown.sort_values("Actual charge ($)", ascending=False)

st.write(f"{len(shown):,} customers shown.")
money = [c for c in table.columns if "($)" in c]
st.dataframe(shown.style.format({"bmi": "{:.1f}", **{c: "{:,.0f}" for c in money}}), height=600)
st.download_button("Download this table (CSV)", shown.round(0).to_csv().encode("utf-8"), "customers_model_vs_actual.csv", "text/csv")
