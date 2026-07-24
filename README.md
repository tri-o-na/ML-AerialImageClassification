# CSC3109 Machine Learning Group Project - Team 27

## Aerial Image Classification

This project classifies aerial images into one of four infrastructure categories:

- `oil_gas_field`
- `oil_well`
- `solar_panel`
- `storage_tank`

The project compares multiple deep learning models and deploys the best-performing model through a Streamlit web application using Docker.

---

## Dataset

The dataset consists of four aerial image classes.

- `set 27/` — 700 training images per class (used for training and internal validation)
- `val 27/` — 100 held-out images per class (used only for final evaluation)

---

## Project Structure

```
.
├── src/                 # Model training and evaluation code
├── notebooks/           # EDA and experiments
├── models/              # Saved checkpoints
├── reports/             # Figures and evaluation outputs
├── deployment/          # Streamlit application and Docker deployment
└── README.md
```

---

## Model Comparison

Multiple image classification models were implemented and evaluated.

The best-performing model was selected based on evaluation metrics and deployed for inference.

Evaluation included:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

---

## Deployment

The deployment folder contains everything required to run the application.

```
deployment/
├── app.py
├── model_def.py
├── Dockerfile
├── requirements.txt
├── style.css
└── model/
    └── efficientnet_best.pt
```

### Features

- Upload aerial images
- Predict image class
- Display prediction confidence scores
- Adjustable confidence threshold
- Grad-CAM visualisation
- Prediction probability chart
- Responsive Streamlit interface

---

## Running Locally (Without Docker)

```bash
cd deployment

python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt

streamlit run app.py
```

Open:

```
http://localhost:8501
```

---

## Running with Docker

From the deployment folder:

```bash
docker build -t team27-aerial-classifier .

docker run --rm -p 8501:8501 team27-aerial-classifier
```

Open:

```
http://localhost:8501
```

---

## Technologies Used

- Python
- PyTorch
- TorchVision
- Streamlit
- Docker
- Matplotlib
- Pandas

---

## Team Workflow

1. Perform exploratory data analysis (EDA).
2. Train and validate multiple deep learning models.
3. Compare model performance.
4. Select the best-performing model.
5. Deploy the model using Streamlit and Docker.