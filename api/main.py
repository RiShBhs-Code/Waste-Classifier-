from fastapi import FastAPI, File, UploadFile
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from utils.preprocess import preprocess_image

app = FastAPI()

model = load_model("../model/waste_classifier.h5")

@app.get("/")
def home():
    return {"message": "Waste Classifier API running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    processed = preprocess_image(image)

    prediction = model.predict(processed)[0][0]

    label = "Wet Waste" if prediction > 0.5 else "Dry Waste"

    return {
        "prediction": label,
        "confidence": float(prediction)
    }