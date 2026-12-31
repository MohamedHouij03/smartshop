# Run from the project folder: pytest

from unittest.mock import Mock, patch

import joblib
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from mlflow.exceptions import MlflowException

# Fake model, so these tests also work on a computer without the MLflow files
fake_model = Mock()
fake_model.predict.return_value = np.array([1])
fake_model.predict_proba.return_value = np.array([[0.13, 0.87]])

with patch("joblib.load", return_value=fake_model):
    import api.app as api
    
client = TestClient(api.app)

valid_session = api.ShoppingSession.model_config["json_schema_extra"]["example"]


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "SmartShop"}


def test_valid_prediction():
    response = client.post("/predict", json=valid_session)
    assert response.status_code == 200
    assert response.json() == {
        "prediction": 1,
        "purchase_probability": 0.87,
        "message": "Customer is likely to purchase",
    }


@pytest.mark.parametrize("field, wrong_value", [
    ("Administrative", -1),
    ("ProductRelated_Duration", -10.5),
    ("ProductRelated", "five"),
    ("BounceRates", 1.5),
    ("Month", "Jan"),
    ("VisitorType", "Robot"),
    ("Weekend", "yes"),
])
def test_invalid_value(field, wrong_value):
    session = {**valid_session, field: wrong_value}
    response = client.post("/predict", json=session)
    assert response.status_code == 422
    # The error must be about the field we changed
    assert response.json()["detail"][0]["loc"] == ["body", field]


def test_missing_field():
    session = valid_session.copy()
    del session["PageValues"]
    response = client.post("/predict", json=session)
    assert response.status_code == 422


def test_real_model(monkeypatch):
    # Use the real champion model, or skip if it is not on this computer
    try:
        model = mlflow.sklearn.load_model("models:/smartshop-purchase-prediction@champion")
    except MlflowException:
        pytest.skip("Champion model not found in the local MLflow registry")
    monkeypatch.setattr(api, "model", model)

    # Send real sessions from the test set to the API
    sessions = pd.read_csv("data/test.csv").drop("Revenue", axis=1).head(20)
    expected = model.predict_proba(sessions)[:, 1]

    for i, session in enumerate(sessions.to_dict("records")):
        result = client.post("/predict", json=session).json()
        assert result["prediction"] in [0, 1]
        assert 0 <= result["purchase_probability"] <= 1
        # Same probability as when we use the model directly
        assert result["purchase_probability"] == pytest.approx(expected[i], abs=0.0001)
