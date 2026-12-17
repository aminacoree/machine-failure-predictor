# Machine Failure Predictor

Streamlit app that predicts milling machine failure from working conditions.
The model is a Decision Tree trained on the AI4I 2020 Predictive Maintenance dataset (10,000 records).

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files

- `app.py` — Streamlit web app
- `model.joblib` — trained model
- `save_model.py` — trains the model and writes `model.joblib`
- `ai4i2020.csv` — dataset
- `Team29_Week2_EDA_Preprocessing.*` — EDA and preprocessing notebook (ipynb / html / pdf)
