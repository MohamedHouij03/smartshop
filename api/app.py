# SmartShop API
# Run from the project folder: uvicorn api.app:app

from typing import Literal

import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

# Load the champion once, when the API starts.
# It is a Pipeline: encoding + scaling + classifier.
model = mlflow.sklearn.load_model("models:/smartshop-purchase-prediction@champion")

app = FastAPI(title="SmartShop API")


# Data expected by /predict
class ShoppingSession(BaseModel):
    # Number of pages visited and time spent on them (in seconds)
    Administrative: int = Field(ge=0, le=10000)
    Administrative_Duration: float = Field(ge=0, le=1000000)
    Informational: int = Field(ge=0, le=10000)
    Informational_Duration: float = Field(ge=0, le=1000000)
    ProductRelated: int = Field(ge=0, le=10000)
    ProductRelated_Duration: float = Field(ge=0, le=1000000)

    # Rates are between 0 and 1
    BounceRates: float = Field(ge=0, le=1)
    ExitRates: float = Field(ge=0, le=1)
    PageValues: float = Field(ge=0, le=1000000)
    SpecialDay: float = Field(ge=0, le=1)

    # Only the categories found in the dataset (it has no Jan and no Apr)
    Month: Literal["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    OperatingSystems: int = Field(ge=1, le=8)
    Browser: int = Field(ge=1, le=13)
    Region: int = Field(ge=1, le=9)
    TrafficType: int = Field(ge=1, le=20)
    VisitorType: Literal["New_Visitor", "Returning_Visitor", "Other"]
    Weekend: bool

    # strict=True: no automatic conversion (the text "5" is not accepted as a number)
    # The example is shown in Swagger UI
    model_config = ConfigDict(
        strict=True,
        json_schema_extra={
            "example": {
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
                "Weekend": False,
            }
        },
    )


@app.get("/health")
def health():
    return {"status": "ok", "service": "SmartShop"}


@app.post("/predict")
def predict(session: ShoppingSession):
    # The pipeline applies the same preprocessing as during training
    data = pd.DataFrame([session.model_dump()])
    prediction = int(model.predict(data)[0])
    probability = float(model.predict_proba(data)[0][1])

    if prediction == 1:
        message = "Customer is likely to purchase"
    else:
        message = "Customer is unlikely to purchase"

    return {
        "prediction": prediction,
        "purchase_probability": round(probability, 4),
        "message": message,
    }
