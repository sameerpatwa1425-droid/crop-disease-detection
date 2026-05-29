import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix
from tensorflow.keras.preprocessing import image_dataset_from_directory

# -----------------------------------
# Load Validation Dataset
# -----------------------------------

val_data = image_dataset_from_directory(
    "dataset/train",
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(224,224),
    batch_size=32,
    shuffle=False
)

# -----------------------------------
# Get Class Names
# -----------------------------------

class_names = val_data.class_names

print("Classes:", class_names)

# -----------------------------------
# Normalize Images
# -----------------------------------

normalization_layer = tf.keras.layers.Rescaling(1./255)

val_data = val_data.map(
    lambda x, y: (normalization_layer(x), y)
)

# -----------------------------------
# Load Trained Model
# -----------------------------------

model = tf.keras.models.load_model("crop_model.h5")

# -----------------------------------
# Get True Labels Safely
# -----------------------------------

y_true = []

for images, labels in val_data:

    y_true.extend(labels.numpy())

y_true = np.array(y_true)

# -----------------------------------
# Predict Safely
# -----------------------------------

y_pred_probs = []

for images, labels in val_data:

    preds = model.predict(images)

    y_pred_probs.extend(preds)

y_pred_probs = np.array(y_pred_probs)

# -----------------------------------
# Convert Predictions
# -----------------------------------

y_pred = np.argmax(y_pred_probs, axis=1)

# -----------------------------------
# Debug Information
# -----------------------------------

print("True labels shape:", y_true.shape)
print("Predicted labels shape:", y_pred.shape)

print("Unique true labels:", np.unique(y_true))
print("Unique predicted labels:", np.unique(y_pred))

# -----------------------------------
# Create Confusion Matrix
# -----------------------------------

cm = confusion_matrix(y_true, y_pred)

# -----------------------------------
# Plot Confusion Matrix
# -----------------------------------

plt.figure(figsize=(12,10))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted Labels")

plt.ylabel("Actual Labels")

plt.title("Confusion Matrix")

plt.xticks(rotation=45)

plt.yticks(rotation=45)

plt.tight_layout()

plt.show()