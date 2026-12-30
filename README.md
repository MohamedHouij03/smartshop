# SmartShop

SmartShop predicts whether an online shopper will make a purchase, based on their browsing session.
It is a university MLOps project built with scikit-learn, MLflow and FastAPI.

## Installation

You need Python 3.11 or newer. The commands below are for Windows PowerShell.

```powershell
git clone https://github.com/MohamedHouij03/smartshop.git
cd smartshop
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run all the commands below from the project folder.

## Training

The MLflow files (`mlflow.db` and `mlruns/`) are not in the repository, so each person trains and registers the model on their own computer:

```powershell
python training/train_mlflow.py
python training/register_champion.py
```

1. `train_mlflow.py` trains a Logistic Regression and a Random Forest, and saves both in MLflow.
2. `register_champion.py` registers the best one as `models:/smartshop-purchase-prediction@champion`.

Run both again after any change to the training code.

The saved model is a scikit-learn `Pipeline` that contains the encoding, the scaling and the classifier, so it accepts raw data directly.

### Results

| Model | Cross-validation F1 | Test F1 | Test ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.616 | 0.623 | 0.911 |
| **Random Forest (champion)** | **0.682** | **0.685** | **0.930** |

The champion is chosen with 5-fold cross-validation on the training set. The test set is only used for the final evaluation.

To see all the runs in the MLflow interface, use this command and open http://127.0.0.1:5000:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## API

Start the API (it takes a few seconds to load the model):

```powershell
uvicorn api.app:app
```

| Endpoint | Description |
|---|---|
| `GET /health` | Checks that the API is running |
| `POST /predict` | Predicts whether the visitor will make a purchase |

The easiest way to try it is http://127.0.0.1:8000/docs: open `POST /predict`, click **Try it out**, then **Execute**. An example is already filled in.

Example request:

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

Response:

```json
{
  "prediction": 1,
  "purchase_probability": 0.94,
  "message": "Customer is likely to purchase"
}
```

Invalid data returns a 422 error that names the wrong field. `Month` must be `Feb`, `Mar`, `May`, `June`, `Jul`, `Aug`, `Sep`, `Oct`, `Nov` or `Dec`: the dataset has no data for January and April.

## Tests

```powershell
pytest
```

One test uses the real champion model. It is skipped if the model is not registered on your computer.

## Project structure

```text
data_preparation.py       Cleans the dataset and creates data/train.csv and data/test.csv
data/                     Training and test data
notebooks/                Data exploration and first model comparison
training/
  train_mlflow.py         Trains the models and saves them in MLflow
  register_champion.py    Registers the best model as champion
  load_model.py           Loads the champion and shows its parameters
  lire_runs.py            Compares the MLflow runs
  charger_modele.py       Loads the best run
  train_autolog.py        MLflow autolog example, not used to choose the champion
api/app.py                FastAPI application
tests/test_api.py         API tests
```
