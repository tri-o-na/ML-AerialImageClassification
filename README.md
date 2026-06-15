# CSC3109 ML Group Project — Team 27

Aerial scene classification, 4 confusable categories:
`oil_gas_field`, `oil_well`, `solar_panel`, `storage_tank`

## Data
- `set 27/` — 700 training images per class. Used for training + internal val split.
- `val 27/` — 100 held-out images per class. **Do not use until final evaluation.**

## Structure
- `src/` — shared code (dataset loading, transforms, models, training/eval utils)
- `notebooks/` — EDA and experiment notebooks
- `models/` — saved model checkpoints
- `reports/` — figures, metrics, write-up assets
- `docker/` — containerized inference service

## Setup
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Plan
1. EDA (`notebooks/01_eda.ipynb`)
2. Train/internal-val split of `set 27` (held-out `val 27` untouched)
3. Implement >= 5 distinct approaches (one per team member)
4. Evaluate each on `val 27` (accuracy, precision, recall, F1, confusion matrix)
5. Deploy the best-performing model via Streamlit + Docker (see `deployment/`)

## Deployment (Streamlit + Docker)

The `deployment/` folder contains everything needed to serve the best model:

- `app.py` — Streamlit app: upload an image, get predicted class + confidence scores
- `cnn_model_def.py` — model class definition (must match the architecture used to
  produce the saved weights, same layers/names as in `src/model.py`)
- `model/classes.json` — class name list (already filled in: oil_gas_field, oil_well,
  solar_panel, storage_tank)
- `model/cnn_model.pt` — **place the best model's saved weights here** (not yet present;
  generate via `torch.save(model.state_dict(), "deployment/model/cnn_model.pt")`)
- `requirements.txt`, `Dockerfile`

### Run locally
```
cd deployment
pip install -r requirements.txt
python -m streamlit run app.py
```
Open http://localhost:8501

### Run with Docker
```
cd deployment
docker build -t cnn-classifier:1.0 .
docker run -p 8501:8501 cnn-classifier:1.0
```
Open http://localhost:8501

### If the best model isn't `SimpleCNN`
If transfer learning (ResNet/EfficientNet/ViT etc.) wins, replace `cnn_model_def.py`
with that architecture's definition and update the import + `load_model()` in
`app.py` accordingly (e.g. build the torchvision model and `load_state_dict()`).
