from fastapi import FastAPI, File, UploadFile
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from PIL import Image
import io


from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained model
model = tf.keras.models.load_model("crop_model.h5")

# Class names
class_names = [
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Tomato_Early_blight',
    'Tomato_Late_blight',
    'Tomato_healthy'
]

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Read uploaded image
    contents = await file.read()

    # Open image
    img = Image.open(io.BytesIO(contents))

    # Resize image
    img = img.resize((224,224))

    # Convert image to array
    img_array = image.img_to_array(img)

    # Expand dimensions
    img_array = np.expand_dims(img_array, axis=0)

    # Normalize
    img_array = img_array / 255.0

    # Predict
    prediction = model.predict(img_array)

    # Get probabilities
    probabilities = prediction[0]

    # Get final prediction
    predicted_class = class_names[np.argmax(probabilities)]

    # Get confidence
    confidence = np.max(probabilities) * 100

    # Return response
    return {
        "prediction": str(predicted_class),
        "confidence": float(confidence)
    }