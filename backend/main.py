from fastapi import FastAPI
from pydantic import BaseModel, Field

from pathlib import Path
import joblib
import pandas as pd



# locate and load our model
model = joblib.load("./models/titanic_pipeline.pkl")

# create the fast api
app = FastAPI(
    title = "Titanic Survival prediction API",
    description = "An API that predicts Titanic passenger survival",
    version = "1.0"
)



# define the expected passenger information

class Passenger(BaseModel):
    Pclass: int = Field(ge=1, le=3)
    Sex: str
    Age: float | None = Field(default=None, ge=0, le=100)
    SibSp: int =  Field(ge=0)
    Parch: int = Field(ge=0)
    Fare: float = Field(ge=0)
    Cabin: str | None  = None
    Embarked: str | None = None


# Api for home page / Health check
@app.get("/")
def home():
    return{
        "message": "Titanic survival prediction is running."
    }




# prediction endpoint
@app.post("/predict")
def predict_survival(passenger: Passenger):

    # converting incoming passenger data into a dataframe
    passenger_data = pd.DataFrame([passenger.model_dump()])

    # generate a prediction
    prediction = int(model.predict(passenger_data)[0])


    #convert prediction into a readable result
    result = "survived" if prediction == 1 else "Did not survive"


    return{
        "prediction": prediction,
        "result": result
    }
