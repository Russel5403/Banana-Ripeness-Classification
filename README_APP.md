# Banana Ripeness Web App

This project adds a simple deployment app for **Lab Activity 5 - Part 3**.

## Files added

- `feature_extractor.py` - handcrafted feature extraction for one uploaded image
- `train_best_model.py` - trains the best model setup (SVM + preprocessing + feature selection) and saves artifacts
- `app.py` - Streamlit app for upload and prediction
- `requirements.txt` - dependencies

## 1) Install dependencies

```bash
pip install -r requirements.txt
```

## 2) Generate consolidated feature CSVs from notebook

In `BananaImageClassification.ipynb`, run the path setup + feature extraction + consolidation cells.

The notebook is now configured to save outputs locally into:

- `OUTPUT/train_all_features.csv`
- `OUTPUT/validation_all_features.csv`
- `OUTPUT/test_all_features.csv`

## 3) Train and export model bundle

```bash
python train_best_model.py
```

This creates:

- `model_artifacts/best_model_bundle.joblib`

## 4) Run the web app

```bash
streamlit run app.py
```

In the app:
1. Keep the default model path or change it.
2. Click **Load Model**.
3. Upload a banana image.
4. View predicted class and confidence table.

## Optional: One-command pipeline

You can run notebook export + model training + app launch with:

```bash
python run_pipeline.py --run-app
```

Useful variants:

```bash
# If CSV outputs already exist in OUTPUT/
python run_pipeline.py --skip-notebook --run-app

# If model bundle already exists and you only want the app
python run_pipeline.py --skip-notebook --skip-train --run-app
```
