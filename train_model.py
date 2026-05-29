import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing import image_dataset_from_directory
import matplotlib.pyplot as plt

# -----------------------------------
# Load Training Dataset
# -----------------------------------

train_data = image_dataset_from_directory(
    "dataset/train",
    image_size=(224,224),
    batch_size=32
)

# -----------------------------------
# Load Validation Dataset
# -----------------------------------

val_data = image_dataset_from_directory(
    "dataset/validation",
    image_size=(224,224),
    batch_size=32
)

# -----------------------------------
# Save Class Names
# -----------------------------------

class_names = train_data.class_names

print("Classes:", class_names)

# -----------------------------------
# Data Augmentation
# -----------------------------------

data_augmentation = tf.keras.Sequential([

    layers.RandomFlip("horizontal"),

    layers.RandomRotation(0.2),

    layers.RandomZoom(0.2),

    layers.RandomContrast(0.2),

])

# -----------------------------------
# Normalize Images
# -----------------------------------

normalization_layer = layers.Rescaling(1./255)

train_data = train_data.map(
    lambda x, y: (normalization_layer(x), y)
)

val_data = val_data.map(
    lambda x, y: (normalization_layer(x), y)
)

# -----------------------------------
# Load Pretrained MobileNetV2
# -----------------------------------

base_model = MobileNetV2(

    input_shape=(224,224,3),

    include_top=False,

    weights='imagenet'

)

# Freeze pretrained layers

base_model.trainable = False

# -----------------------------------
# Build Model
# -----------------------------------

model = models.Sequential([

    data_augmentation,

    base_model,

    layers.GlobalAveragePooling2D(),

    layers.Dense(128, activation='relu'),

    layers.Dropout(0.3),

    layers.Dense(len(class_names), activation='softmax')

])

# -----------------------------------
# Compile Model
# -----------------------------------

model.compile(

    optimizer='adam',

    loss='sparse_categorical_crossentropy',

    metrics=['accuracy']

)

# -----------------------------------
# Early Stopping
# -----------------------------------

early_stop = tf.keras.callbacks.EarlyStopping(

    monitor='val_loss',

    patience=3,

    restore_best_weights=True

)

# -----------------------------------
# Train Model
# -----------------------------------

history = model.fit(

    train_data,

    validation_data=val_data,

    epochs=10,

    callbacks=[early_stop]

)

# -----------------------------------
# Save Model
# -----------------------------------

model.save("crop_model.h5")

print("✅ Model trained successfully!")

# -----------------------------------
# Accuracy Graph
# -----------------------------------

plt.figure(figsize=(8,6))

plt.plot(history.history['accuracy'])

plt.plot(history.history['val_accuracy'])

plt.title('Model Accuracy')

plt.ylabel('Accuracy')

plt.xlabel('Epoch')

plt.legend(['Train', 'Validation'])

plt.grid(True)

plt.show()

# -----------------------------------
# Loss Graph
# -----------------------------------

plt.figure(figsize=(8,6))

plt.plot(history.history['loss'])

plt.plot(history.history['val_loss'])

plt.title('Model Loss')

plt.ylabel('Loss')

plt.xlabel('Epoch')

plt.legend(['Train', 'Validation'])

plt.grid(True)

plt.show()