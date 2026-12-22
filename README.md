# Water Quality Prediction

Educational machine-learning project using the Kaggle Water Potability dataset.

## Folder setup

Place the downloaded `water_potability.csv` file at:

`dataset/water_potability.csv`

## Install dependencies

Windows PowerShell:

```powershell
python -m pip install -r requirements.txt
```

## Train the model

```powershell
python train.py
```

This creates:
- `model/water_quality_model.joblib`
- `model/metrics.json`

## Run the web app

```powershell
python -m streamlit run app.py
```

Open the local URL shown in the terminal (usually http://localhost:8501).

## Notes and limitations

The model is for learning and demonstration only. A predicted potable class does not establish that water is safe to drink. Real-world water safety requires appropriate laboratory testing against applicable standards. Dataset labels and model performance may not generalize to local water sources.
