# FraudGuard | Transaction review demo

I built FraudGuard to explore which transactions a reviewer should look at first. A LightGBM model scores transactions, a Streamlit interface supports single and batch review, and a SHAP chart shows how each feature affects an individual model score.

## Run the demo

Use a clean directory and Python 3.12. Activate a virtual environment and run

    python -m pip install -r requirements.txt
    python demo.py
    python train.py
    python check.py
    python -m streamlit run fraudguard_app.py

The generator creates 4,000 synthetic rows and refuses to overwrite an existing CSV. The model bundle and plots are generated locally. Only load trusted, locally trained bundles. Restart Streamlit after retraining. For batch scoring, download the example CSV in Batch Prediction and use fictitious values only. Never upload real payment details or personal information.

## How I test the model

- Split rows into 70% training, 15% validation and 15% testing, stratified by label.
- Fit category mappings on training rows only. A previously unseen value becomes a missing category for that row. The app and trainer use the same function.
- Use class weights to address imbalance and let LightGBM handle categorical features. This avoids interpolating between category IDs.
- Choose the stopping iteration and F1 threshold on validation data. Report average precision, ROC-AUC, precision, recall and F1 on held-out rows in local_metrics.json.
- Treat the score as a ranking signal. It is not a calibrated probability or proof of fraud.

## Data and limits

To evaluate an authorised dataset, skip demo.py and provide creditcard_fraud.csv with merchant, category, amt, distance (km), hour (0–23), day (1–31), month (1–12), gender and binary is_fraud. The anonymised V1–V28 dataset is incompatible. Card IDs are excluded. Use a consistent currency. The batch form calculates distance from coordinates.

The synthetic labels depend on amount, distance and random noise. Demo results only check the pipeline. Earlier repository scores used test data during model selection and should not be quoted as independent results. A fresh, untouched dataset is needed for that claim. A random row split can still share customers across partitions. Before any realistic deployment, evaluate future transactions, customer overlap, group disparities and a version excluding gender. Keep the demo offline.

## Files

- demo.py creates example data locally.
- features.py defines the shared input schema and category handling.
- train.py trains, evaluates and generates the charts.
- fraudguard_app.py serves the Streamlit interface.
- check.py tests preprocessing, single prediction and page navigation.
