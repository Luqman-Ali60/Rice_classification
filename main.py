from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import JSONResponse
from fastapi.templating import Jinja2Templates
import uvicorn
import tensorflow as tf
import numpy as np
import cv2

app = FastAPI()

# Load your trained model
model = tf.keras.models.load_model("Rice_classification.h5")

# Setup templates
templates = Jinja2Templates(directory="templates")

@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()

    # Convert to OpenCV image
    file_bytes = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    # --- YOUR EXACT PREPROCESSING ---
    gray_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray_image = cv2.resize(gray_image, (128, 128))
    gray_image = gray_image.astype("float32") / 255.0
    gray_image = gray_image.reshape(1, 128, 128, 1)

    # Predict
    pred = model.predict(gray_image)
    classes = np.argmax(pred)

    class_names = ['Arborio', 'Basmati', 'Ipsala', 'Jasmine', 'Karacadag']
    return JSONResponse({"prediction": class_names[classes]})

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
