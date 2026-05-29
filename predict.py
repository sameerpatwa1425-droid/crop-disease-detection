import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load trained model
model = tf.keras.models.load_model("crop_model.h5")

# Class names
class_names = ['blight', 'healthy', 'rust']

# Load test image
img = image.load_img("test.jpg", target_size=(128,128))

# Convert image to array
img_array = image.img_to_array(img)

# Add extra dimension
img_array = np.expand_dims(img_array, axis=0)

# Normalize
img_array = img_array / 255.0

# Predict
prediction = model.predict(img_array)

# Get probabilities
probabilities = prediction[0]

# Print all probabilities
for i, prob in enumerate(probabilities):
    print(f"{class_names[i]}: {prob*100:.2f}%")

# Highest probability class
predicted_class = class_names[np.argmax(probabilities)]

print("\n🌱 Final Prediction:", predicted_class)