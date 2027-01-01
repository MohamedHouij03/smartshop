# Tests of the real exported model (models/champion/model.pkl), without a fake model.
# They do not need a local MLflow registry, so they also run on GitHub Actions.

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import f1_score

import api.app as api


@pytest.fixture(scope="module")
def champion():
    return joblib.load("models/champion/model.pkl")


def test_champion_quality(champion):
    # The champion has a test F1-score of 0.685: fail if the exported model is much worse
    test = pd.read_csv("data/test.csv")
    predictions = champion.predict(test.drop("Revenue", axis=1))
    assert f1_score(test["Revenue"], predictions) > 0.65


def test_api_with_champion(champion, monkeypatch):
    monkeypatch.setattr(api, "model", champion)
    session = api.ShoppingSession.model_config["json_schema_extra"]["example"]
    response = TestClient(api.app).post("/predict", json=session)
    assert response.status_code == 200
    assert response.json()["prediction"] == 1
    assert 0.5 < response.json()["purchase_probability"] <= 1
