# SmartShop

SmartShop predicts whether an online shopper will make a purchase based on their browsing session.

It is a university MLOps project built with Python, scikit-learn, MLflow, FastAPI and Docker.

## Project Overview

The objective of SmartShop is to predict whether a website visitor will make a purchase (`Revenue`) using browsing session data.

The project includes:
- Data preparation and preprocessing.
- Machine learning model training and evaluation.
- Experiment tracking and model registration with MLflow.
- A REST API developed with FastAPI.
- Docker containerization of the API and the champion model.
- Automated testing with pytest.

## Installation

You need Python 3.11 or newer. The commands below are for Windows PowerShell.

```powershell
git clone https://github.com/MohamedHouij03/smartshop.git
cd smartshop

python -m venv venv
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Run all commands from the project root directory.

## Data Preparation

The project uses the Online Shoppers Purchasing Intention dataset.

Run the following command to prepare the data:

```powershell
python data_preparation.py
```

This script cleans the dataset and generates:
- `data/train.csv`
- `data/test.csv`

These datasets are used for model training and final evaluation.

## Model Training and MLflow

The MLflow tracking files (`mlflow.db` and `mlruns/`) are not included in the repository. Each person creates their own local MLflow experiments and model registry.

Run:

```powershell
python training/train_mlflow.py
python training/register_champion.py
```

1. `train_mlflow.py` trains Logistic Regression and Random Forest models and logs their results and artifacts in MLflow.
2. `register_champion.py` registers the best-performing model in the MLflow Model Registry under the name `smartshop-purchase-prediction` with the `champion` alias.

Run both scripts again after any change to the training code.

The saved model is a scikit-learn Pipeline containing preprocessing, encoding, scaling and classification steps. It accepts raw session data directly.

### Model Selection

The champion model is selected using 5-fold cross-validation F1-score on the training set. The test set is used only for final evaluation.

### Results

| Model | Cross-validation F1 | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression | 0.616 | 0.623 | 0.911 |
| **Random Forest (Champion)** | **0.682** | **0.685** | **0.930** |

### MLflow Interface

To visualize experiments and compare model runs, start the MLflow UI:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open:

http://127.0.0.1:5000

## Model Export

The FastAPI application uses a local copy of the champion model rather than loading it directly from the MLflow Model Registry.

The exported model is stored in:

```text
models/champion/
├── MLmodel
├── model.pkl
├── conda.yaml
├── python_env.yaml
└── requirements.txt
```

The `model.pkl` file contains the trained scikit-learn Pipeline.

The model artifacts must be available in `models/champion/` before starting the API or building the Docker image.

If a new champion model is registered, export its artifacts to this directory to update the model used by the API.

## API

The project provides a REST API developed with FastAPI.

### Start the API locally

```powershell
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

The API loads the model from:

```text
models/champion/model.pkl
```

### Available Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Checks whether the API is running |
| `/predict` | POST | Predicts whether a visitor will make a purchase |

### Swagger Documentation

Open:

http://127.0.0.1:8000/docs

The easiest way to test the API is to:
1. Open `POST /predict`.
2. Click **Try it out**.
3. Enter the session data.
4. Click **Execute**.

### Example Request

```json
{
  "Administrative": 3,
  "Administrative_Duration": 87.8,
  "Informational": 0,
  "Informational_Duration": 0.0,
  "ProductRelated": 27,
  "ProductRelated_Duration": 798.3,
  "BounceRates": 0.0,
  "ExitRates": 0.0127,
  "PageValues": 22.9,
  "SpecialDay": 0.0,
  "Month": "Nov",
  "OperatingSystems": 2,
  "Browser": 2,
  "Region": 1,
  "TrafficType": 2,
  "VisitorType": "Returning_Visitor",
  "Weekend": false
}
```

### Example Response

```json
{
  "prediction": 1,
  "purchase_probability": 0.94,
  "message": "Customer is likely to purchase"
}
```

- `prediction = 1`: the visitor is likely to make a purchase.
- `prediction = 0`: the visitor is unlikely to make a purchase.
- `purchase_probability`: estimated probability of purchase.

Invalid input data returns a `422 Unprocessable Entity` response with details about the validation error.

**Note:** `Month` must be one of the following values: `Feb`, `Mar`, `May`, `June`, `Jul`, `Aug`, `Sep`, `Oct`, `Nov` or `Dec`. The original dataset contains no records for January and April.

## Docker

The SmartShop API is containerized using Docker.

The Docker image includes:
- The FastAPI application.
- Python dependencies.
- The exported champion model.

Docker allows the API to run in an isolated and reproducible environment without requiring a local Python environment.

### Build the Docker Image

Run this command from the project root directory:

```powershell
docker build -t smartshop-api:1.0 .
```

### Run the Docker Container

```powershell
docker run -d `
    --name smartshop-container `
    -p 8000:8000 `
    smartshop-api:1.0
```

### Verify the Container

Check that the container is running:

```powershell
docker ps
```

View the container logs:

```powershell
docker logs smartshop-container
```

### Test the API in Docker

Health check:

http://localhost:8000/health

Swagger documentation:

http://localhost:8000/docs

The API is available on port `8000`.

The `/predict` endpoint can be tested directly through Swagger, using the example request provided in the API section.

### Stop and Remove the Container

```powershell
docker stop smartshop-container
docker rm smartshop-container
```

### Important Note

The `models/champion/` directory must be present before building the Docker image because the Dockerfile copies the exported model into the image.

The Docker image uses the model available at build time. If the champion model changes, rebuild the image to include the updated model.

## Tests

Run the test suite with:

```powershell
pytest
```

The tests cover:
- API health check.
- Valid prediction requests.
- Input validation.
- Prediction response format.
- Real model prediction when a locally registered MLflow champion is available.

The real model test is skipped if the required MLflow model is not registered on the local machine.

## Project Structure

```text
smartshop/
│
├── api/
│   └── app.py                  FastAPI application
│
├── data/
│   ├── train.csv               Training dataset
│   └── test.csv                Test dataset
│
├── models/
│   └── champion/               Exported champion model
│       ├── MLmodel
│       ├── model.pkl
│       ├── conda.yaml
│       ├── python_env.yaml
│       └── requirements.txt
│
├── notebooks/                  Data exploration and model comparison
│
├── training/
│   ├── train_mlflow.py         Model training and MLflow tracking
│   ├── register_champion.py    Champion model registration
│   ├── load_model.py           Loads the champion model
│   ├── lire_runs.py            Compares MLflow runs
│   ├── charger_modele.py       Loads the best run
│   └── train_autolog.py        MLflow autolog example
│
├── tests/
│   └── test_api.py             API tests
│
├── data_preparation.py         Data cleaning and splitting
├── online_shoppers_intention.csv
├── requirements.txt
├── Dockerfile                  Docker image configuration
└── README.md
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and preparation |
| Scikit-learn | Machine learning and preprocessing |
| MLflow | Experiment tracking and model registry |
| FastAPI | REST API development |
| Pydantic | Input validation |
| Joblib | Loading the exported model |
| Docker | API containerization |
| Pytest | Automated testing |

## Future Work

The project can be extended with:
- Continuous Integration and Continuous Deployment (CI/CD).
- Automated Docker image building and publishing.
- Automated API deployment.
- Model monitoring and performance tracking.