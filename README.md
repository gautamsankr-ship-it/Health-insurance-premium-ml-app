# Health insurance premium prediction

A machine learning project that predicts a customer's annual health insurance charge from age, sex, BMI, number of children, smoking status and region, then checks how far the predictions are from what customers were actually charged.

Two models are compared on the same data:

* **Linear Regression:** a simple pricing rule that adds up a fixed amount per feature. It is the "before machine learning" baseline.
* **Random Forest:** an ensemble of decision trees that can learn combinations of features, such as smoker plus high BMI.

**Data:** [Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance) on Kaggle (`insurance.csv`, 1,338 customers). `charges` is the annual medical cost billed to each person and is used here as the premium. The dataset belongs to its original author; see the Kaggle page for its licence and terms of use.

## Results (20% of customers held back as a test set)

| Model | Mean absolute error | RMSE | R² |
|---|---|---|---|
| Linear Regression | $4,177 | $5,956 | 0.81 |
| Random Forest | $2,460 | $4,399 | 0.90 |

* The Random Forest is closer to the actual charge for 67% of test customers.
* The gap is concentrated among smokers: the linear model's average error is $8,300 to $10,400 for smokers against $1,100 to $2,900 for the Random Forest, and it under-charges smokers aged 30 and over by $3,700 to $5,100 on average.
* For non-smokers the two models are close, and the linear model is slightly better for those aged 18 to 29. Some segments are small, so segment figures are indicative.

![Actual against predicted charges](images/actual_vs_predicted.png)

## The app

`app.py` is a Streamlit app with two pages (the second is in the sidebar):

1. **Premium calculator and model comparison (main page):** enter a customer's details, or pick a customer from the Kaggle data, to see the Linear Regression estimate, the Random Forest estimate and the actual charge from the Kaggle data. Below it: error metrics, actual against predicted charts, and errors by smoking status and age band.
2. **All customers (second page):** every customer with the actual charge next to both model figures, with filters for customers charged less or more than the model figure, a summary of how many fall each way, and a CSV download.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## The notebook

`insurance_premium_prediction.ipynb` walks through the same analysis step by step: loading and checking the data, the train/test split, both models, the comparison with actual charges, and where the errors are. The outputs are saved, so it can be read on GitHub.

## Limitations

* Small dataset (1,338 customers) and a single train/test split; cross-validation would show how stable the results are.
* `charges` is the amount billed, not a real quoted premium, and there is no claims history or medical detail.
* The estimates are not insurance quotes. Using sex or region in a real premium is restricted in many places.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit app, main page |
| `pages/2_All_customers.py` | Streamlit app, second page |
| `common.py` | Data loading and model training shared by both pages |
| `insurance_premium_prediction.ipynb` | Analysis notebook |
| `insurance.csv` | Kaggle data |
| `requirements.txt` | Python packages |

## Author

**Shankar Gautam** · [LinkedIn](https://www.linkedin.com/in/shankar-gautam-39b270170/)
